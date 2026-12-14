"""Automated part of the v1 audit: structure, offsets, boundaries, duplicates, leakage candidates.

Usage: python tools/data/audit_v1.py datasets/v1 <out_dir>
Writes <out_dir>/v1_auto_audit.json and <out_dir>/leakage_top_pairs.json.
The semantic step embeds text with BAAI/bge-small-en-v1.5 (pinned revision).
Manual decisions are recorded separately (tools/data/v2_decisions.py).
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMBED_MODEL, EMBED_REVISION, REFUSAL, boundary_flags, build_user, content_words,
                    load_chunks, load_eval, load_jsonl, norm, numbers, sha)


def load_v1(d):
    d = Path(d)
    prov = load_jsonl(d / 'provenance.jsonl')
    rows = {}
    for sp in ('train', 'validation'):
        for i, r in enumerate(load_jsonl(d / f'{sp}.jsonl'), 1):
            rows[(sp, i)] = r
    out = []
    for p in prov:
        r = rows[(p['split'], p['line'])]
        u = json.loads(r['messages'][1]['content'])
        out.append({'id': p['id'], 'gid': p['id'].split('-')[0], 'split': p['split'], 'variant': p['variant'],
                    'question': u['question'], 'paper': u['paper'], 'passages': u['passages'],
                    'answer': r['messages'][2]['content'], 'sources': p['sources'], 'raw': r})
    return out


def longest_common_substring_len(a, b, min_len=40):
    """Return True-ish length if a and b share a substring of >= min_len chars (cheap shingle test)."""
    if len(a) < min_len or len(b) < min_len:
        return 0
    sh = {a[i:i + min_len] for i in range(0, len(a) - min_len + 1)}
    best = 0
    for j in range(0, len(b) - min_len + 1):
        if b[j:j + min_len] in sh:
            best = min_len
            break
    return best


def main(v1_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    rows = load_v1(v1_dir)
    ev = load_eval()
    res = {'offset_errors': [], 'hash_errors': [], 'user_rebuild_errors': [], 'boundary_flags': [],
           'duplicate_rows': [], 'near_duplicate_questions': [], 'passage_count_by_class': {},
           'distractor_reuse': {}, 'gold_text_overlap': [], 'gold_chunk_overlap': []}
    # offsets / hashes / boundaries
    for r in rows:
        for s in r['sources']:
            c = chunks[s['chunk_id']]
            if c['text'][s['start_char']:s['end_char']] != s['text']:
                res['offset_errors'].append(r['id'])
            if sha(s['text']) != s['excerpt_sha256'] or sha(c['text']) != s['chunk_text_sha256']:
                res['hash_errors'].append(r['id'])
            fl = boundary_flags(c['text'], s['start_char'], s['end_char'])
            if fl:
                res['boundary_flags'].append({'id': r['id'], 'chunk_id': s['chunk_id'], 'flags': fl,
                                              'excerpt_head': s['text'][:80], 'excerpt_tail': s['text'][-60:]})
        if build_user(r['question'], r['paper'], r['passages']) != r['raw']['messages'][1]['content']:
            res['user_rebuild_errors'].append(r['id'])
    # class balance
    cnt = collections.Counter((r['answer'] == REFUSAL, len(r['passages'])) for r in rows)
    res['passage_count_by_class'] = {f"{'refusal' if k[0] else 'answerable'}_{k[1]}": v for k, v in sorted(cnt.items())}
    # distractor reuse
    dis = collections.Counter()
    for r in rows:
        if r['variant'] != 'direct':
            for p in r['passages']:
                dis[p] += 1
    res['distractor_reuse'] = {'distinct_non_direct_passages': len(dis),
                               'top': [[p[:90], n] for p, n in dis.most_common(10)]}
    # duplicates
    seen = collections.defaultdict(list)
    for r in rows:
        seen[json.dumps(r['raw'], ensure_ascii=False)].append(r['id'])
    res['duplicate_rows'] = [v for v in seen.values() if len(v) > 1]
    groups = {}
    for r in rows:
        groups.setdefault(r['gid'], r)
    gl = list(groups.values())
    for i in range(len(gl)):
        for j in range(i + 1, len(gl)):
            a, b = content_words(gl[i]['question']), content_words(gl[j]['question'])
            jac = len(a & b) / max(1, len(a | b))
            if jac >= 0.6:
                res['near_duplicate_questions'].append([gl[i]['gid'], gl[j]['gid'], round(jac, 2),
                                                        gl[i]['question'], gl[j]['question']])
    # gold evidence overlap (chunk id and text level, because neighbouring chunks overlap)
    gold = []
    for q in ev:
        for e in q.get('evidence', []):
            gold.append((q['id'], e['chunk_id'], e['text']))
    gold_ids = {g[1] for g in gold}
    for r in rows:
        for s in r['sources']:
            if s['chunk_id'] in gold_ids:
                res['gold_chunk_overlap'].append([r['id'], s['chunk_id']])
            for qid, cid, txt in gold:
                if s['text'] in txt or longest_common_substring_len(s['text'], txt):
                    res['gold_text_overlap'].append([r['id'], qid, cid, s['text'][:100]])
    # semantic similarity
    from sentence_transformers import SentenceTransformer
    import numpy as np
    m = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION)
    by_gid = {}
    for r in rows:
        g = by_gid.setdefault(r['gid'], {'gid': r['gid'], 'split': r['split'], 'question': r['question'],
                                         'answer': None, 'passages': set()})
        if r['answer'] != REFUSAL:
            g['answer'] = r['answer']
        if r['variant'] == 'direct':
            g['passages'].update(r['passages'])
    G = list(by_gid.values())
    tq = [g['question'] + ' ' + (g['answer'] or '') for g in G]
    tp = [' '.join(sorted(g['passages'])) for g in G]
    eq = [q['question'] + ' ' + q['reference_answer'] for q in ev]
    eg = [' '.join(e['text'] for e in q.get('evidence', [])) or q['question'] for q in ev]
    enc = lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    TQ, TP, EQ, EG = enc(tq), enc(tp), enc(eq), enc(eg)
    s_qa = TQ @ EQ.T
    s_pg = TP @ EG.T
    s_qg = TQ @ EG.T
    combo = np.maximum(np.maximum(s_qa, s_pg), s_qg)
    pairs = []
    for i in range(len(G)):
        for j in range(len(ev)):
            a = content_words(tq[i]); b = content_words(eq[j])
            pairs.append({'gid': G[i]['gid'], 'split': G[i]['split'], 'eval_id': ev[j]['id'],
                          'eval_split': ev[j]['split'], 'score': round(float(combo[i, j]), 4),
                          'qa_vs_qa': round(float(s_qa[i, j]), 4), 'passage_vs_gold': round(float(s_pg[i, j]), 4),
                          'qa_vs_gold': round(float(s_qg[i, j]), 4),
                          'word_jaccard': round(len(a & b) / max(1, len(a | b)), 3),
                          'shared_numbers': sorted(numbers(tq[i]) & numbers(eq[j]) - {'1', '2', '3'}),
                          'train_q': G[i]['question'], 'train_a': G[i]['answer'],
                          'eval_q': ev[j]['question'], 'eval_ref': ev[j]['reference_answer'][:300]})
    pairs.sort(key=lambda p: -p['score'])
    res['semantic'] = {'model': EMBED_MODEL, 'revision': EMBED_REVISION, 'pairs_scored': len(pairs),
                       'max_qa_vs_qa': float(s_qa.max()), 'max_passage_vs_gold': float(s_pg.max()),
                       'n_pairs_ge_0_80': int((combo >= 0.80).sum()), 'n_pairs_ge_0_85': int((combo >= 0.85).sum())}
    (out_dir / 'leakage_top_pairs_v1.json').write_text(json.dumps(pairs[:150], ensure_ascii=False, indent=1), encoding='utf-8')
    (out_dir / 'v1_auto_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
