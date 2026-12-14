"""Replay the reconstructed baseline_v4 pipeline against the saved outputs.

    python tools/replay/replay_v4.py                 # all 60 saved files, full NLI
    python tools/replay/replay_v4.py --no-nli        # stages 1-2 only (fast)
    python tools/replay/replay_v4.py --only Q01 Q36

Writes tools/replay/results/replay_summary.json and per-file mismatch details.
The pipeline is run end to end with ReplayGenerator (saved raw generations), so
retrieval, units, prompts, format/number/NLI checks, statuses and answers are all
produced by phase2_rag/rag_v4.py and compared field by field with the saved file.
"""
import argparse
import csv
import glob
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from phase2_rag import rag_v4  # noqa: E402

FILES = sorted(glob.glob(str(ROOT / 'frozen/baseline_3b/Q*.json'))) + \
    sorted(glob.glob(str(ROOT / 'frozen/model_selection/Qwen__*/Q*.json')))
UNIT_KEYS = ['paper_id', 'title', 'chunk_id', 'section', 'page', 'text', 'start_char', 'end_char',
             'source_chunk_sha256', 'evidence_id']


def label(path):
    p = Path(path)
    return f'{p.parent.name}/{p.stem}'


class CachedVerifier:
    """Wraps the NLI verifier with a cache so repeated premises are scored once."""
    def __init__(self, inner):
        self.inner, self.cache = inner, {}

    def scores(self, premise, hypothesis):
        key = (premise, hypothesis)
        if key not in self.cache:
            self.cache[key] = self.inner.scores(premise, hypothesis)
        return self.cache[key]


class NoNLI:
    def scores(self, premise, hypothesis):
        raise RuntimeError('NLI disabled')


def compare_retrieval(saved, mine):
    res = dict(entries_match=len(saved) == len(mine), query_match=True, ids_order=True, ranks=True,
               adjusted=True, max_cos_diff=0.0, max_adj_diff=0.0)
    for s, m in zip(saved, mine):
        res['query_match'] &= s['retrieval_query'] == m['retrieval_query'] and s['paper_id'] == m['paper_id']
        sc, mc = s['candidates'], m['candidates']
        res['ids_order'] &= [c['chunk_id'] for c in sc] == [c['chunk_id'] for c in mc]
        for a, b in zip(sc, mc):
            if a['chunk_id'] != b['chunk_id']:
                continue
            res['ranks'] &= (a['rank'], a['bm25_rank'], a['dense_rank']) == (b['rank'], b['bm25_rank'], b['dense_rank'])
            d = abs(a['adjusted_rank_score'] - b['adjusted_rank_score'])
            res['max_adj_diff'] = max(res['max_adj_diff'], d)
            res['adjusted'] &= d < 1e-12 and (abs(a['adjusted_rank_score'] / a['score'] - 1) < 1e-9) == \
                (abs(b['adjusted_rank_score'] / b['score'] - 1) < 1e-9)
            res['max_cos_diff'] = max(res['max_cos_diff'], abs((a['cosine_similarity'] or 0) - (b['cosine_similarity'] or 0)))
    res['exact'] = all(res[k] for k in ['entries_match', 'query_match', 'ids_order', 'ranks', 'adjusted'])
    return res


def compare_units(saved, mine):
    s = [tuple(u[k] for k in UNIT_KEYS) for u in saved]
    m = [tuple(u[k] for k in UNIT_KEYS) for u in mine]
    return dict(exact=s == m, saved=len(s), mine=len(m), common=len(set(s) & set(m)))


def compare_checks(saved_attempts, mine_attempts):
    """Check-level comparison for attempts present in both (matched by paper_id, attempt)."""
    mine_by = {(a['paper_id'], a['attempt']): a for a in mine_attempts}
    stats = dict(keys_match=0, checks_saved=0, checks_compared=0, decision_match=0, reason_match=0, ids_match=0,
                 scored=0, max_score_diff=0.0, attempt_status_match=0, attempts=0, attempt1_prompt_match=0,
                 attempt1=0, attempt2_prompt_match=0, attempt2=0)
    for a in saved_attempts:
        stats['attempts'] += 1
        b = mine_by.get((a['paper_id'], a['attempt']))
        key = 'attempt1' if a['attempt'] == 1 else 'attempt2'
        stats[key] += 1
        stats['checks_saved'] += len(a['checks'])
        if b is None:
            continue
        stats[key + '_prompt_match'] += a['prompt_sha256'] == b['prompt_sha256']
        stats['attempt_status_match'] += a['status'] == b['status']
        for x, y in zip(a['checks'], b['checks']):
            stats['checks_compared'] += 1
            stats['ids_match'] += x['evidence_ids'] == y['evidence_ids']
            stats['decision_match'] += x['accepted'] == y['accepted'] and x['evidence_ids'] == y['evidence_ids']
            stats['reason_match'] += x['reason'] == y['reason']
            stats['keys_match'] += list(x) == list(y)
            if x.get('scores') and y.get('scores'):
                stats['scored'] += 1
                d = max(abs(x['scores'][k] - y['scores'][k]) for k in x['scores'])
                stats['max_score_diff'] = max(stats['max_score_diff'], d)
    return stats


def gated_from_review():
    out = {}
    p = ROOT / 'frozen/baseline_3b/review.csv'
    for r in csv.DictReader(p.open(encoding='utf-8')):
        out[r['id']] = [x for x in r['gated_top6'].split(';') if x]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-nli', action='store_true')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--out', default=str(ROOT / 'tools/replay/results'))
    args = ap.parse_args()
    engine = rag_v4.get_engine()
    verifier = NoNLI() if args.no_nli else CachedVerifier(rag_v4.get_verifier())
    review_gated = gated_from_review()
    rows = []
    for f in FILES:
        saved = json.loads(Path(f).read_text(encoding='utf-8'))
        qid = saved.get('question_id')
        if args.only and qid not in args.only:
            continue
        gen = rag_v4.ReplayGenerator(saved)
        if args.no_nli:
            entries = rag_v4.build_retrieval(engine, saved['question'], saved['paper_ids'])
            paper_chunks = rag_v4.gate(entries)
            units = rag_v4.select_units(paper_chunks, {c['chunk_id']: c['text'] for c in engine.chunks}) if paper_chunks else []
            mine = dict(retrieval=entries, candidate_units=units, selected_units=units)
        else:
            mine = rag_v4.run_question(saved['question'], gen, saved['paper_ids'], qid, engine=engine, verifier=verifier)
        row = dict(file=label(f), question_id=qid,
                   retrieval=compare_retrieval(saved['retrieval'], mine['retrieval']),
                   candidate_units=compare_units(saved['candidate_units'], mine['candidate_units']),
                   selected_units=compare_units(saved['selected_units'], mine['selected_units']))
        if 'baseline_3b' in f:
            paper_chunks = rag_v4.gate(mine['retrieval'])
            mine_gated = [c['chunk_id'] for e in mine['retrieval'] for c in e['candidates']
                          if c['cosine_similarity'] >= rag_v4.MIN_COSINE][:rag_v4.GATED_TOP_K]
            row['gated_top6_match'] = mine_gated == review_gated.get(qid)
        if not args.no_nli:
            row['checks'] = compare_checks(saved['attempts'], mine['attempts'])
            row['attempt_sequence_match'] = [(a['paper_id'], a['attempt'], a['status']) for a in saved['attempts']] == \
                [(a['paper_id'], a['attempt'], a['status']) for a in mine['attempts']]
            row['status_match'] = (saved['status'], saved['reason']) == (mine['status'], mine['reason'])
            row['claims_match'] = saved['claims'] == mine['claims']
            row['answer_match'] = saved['answer'] == mine['answer']
            if not row['answer_match']:
                row['answer_saved'], row['answer_mine'] = saved['answer'], mine['answer']
            row['replay_prompt_matches'] = gen.prompt_matches
        rows.append(row)
        print(qid, label(f), 'retrieval', row['retrieval']['exact'], 'units', row['selected_units']['exact'],
              *(['status', row['status_match'], 'answer', row['answer_match'], 'attempts', row['attempt_sequence_match']]
                if not args.no_nli else []), flush=True)
    summary = summarize(rows, not args.no_nli)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    name = 'replay_summary_no_nli.json' if args.no_nli else 'replay_summary.json'
    Path(args.out, name).write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def summarize(rows, nli):
    n = len(rows)
    s = dict(files=n,
             retrieval_exact=sum(r['retrieval']['exact'] for r in rows),
             retrieval_max_cosine_diff=max(r['retrieval']['max_cos_diff'] for r in rows),
             gated_top6_match=f"{sum(r.get('gated_top6_match', False) for r in rows)}/{sum('gated_top6_match' in r for r in rows)}",
             candidate_units_exact=sum(r['candidate_units']['exact'] for r in rows),
             selected_units_exact=sum(r['selected_units']['exact'] for r in rows),
             units_saved=sum(r['selected_units']['saved'] for r in rows),
             units_reproduced=sum(r['selected_units']['common'] for r in rows))
    if nli:
        c = [r['checks'] for r in rows]
        tot = lambda k: sum(x[k] for x in c)
        s.update(attempts=tot('attempts'), attempt_status_match=tot('attempt_status_match'),
                 attempt1_prompt_sha_match=f"{tot('attempt1_prompt_match')}/{tot('attempt1')}",
                 attempt2_prompt_sha_match=f"{tot('attempt2_prompt_match')}/{tot('attempt2')}",
                 checks_saved=tot('checks_saved'), checks_compared=tot('checks_compared'),
                 check_evidence_ids_match=tot('ids_match'), check_decision_match=tot('decision_match'),
                 check_reason_match=tot('reason_match'), check_keys_match=tot('keys_match'), nli_scored_pairs=tot('scored'),
                 nli_max_abs_score_diff=max(x['max_score_diff'] for x in c),
                 attempt_sequence_match=sum(r['attempt_sequence_match'] for r in rows),
                 status_match=sum(r['status_match'] for r in rows),
                 claims_match=sum(r['claims_match'] for r in rows),
                 answer_match=sum(r['answer_match'] for r in rows))
    return s


if __name__ == '__main__':
    main()
