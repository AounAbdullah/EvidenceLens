"""Validate an EvidenceLens SFT dataset release (v2 layout).

Usage:
    python tools/data/check_dataset.py datasets/v2 [--no-semantic] [--no-write]

Checks: format, system-prompt hash, user-message rebuild, assistant format and length,
refusal-token exactness, provenance offsets/hashes against the current corpus, split integrity
(group and paper level, hold-out papers P005/P012/P020), duplicates, length limits,
answer consistency across variants, passage-count balance per class, and exact / near leakage
against evaluation/reviewed_questions_final.json (question text, Jaccard, gold chunk ids,
40-character shingles of gold evidence and reference answers, optional bge-small cosine).

Writes <dataset>/checks.json (unless --no-write) and exits 1 if any check fails.
Results are machine checks only; they say nothing about human verification.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CHUNKS, EVAL, EMBED_MODEL, EMBED_REVISION, HOLDOUT_PAPERS, REFUSAL,  # noqa: E402
                    SYSTEM_SHA256, build_user, file_sha, load_chunks, load_eval, load_jsonl, norm, sha)

MAX_ANSWER_WORDS = 60
MAX_PASSAGE_CHARS = 1200
MIN_PASSAGE_CHARS = 20
MAX_PASSAGES = 8
MAX_USER_CHARS = 8000
SHINGLE = 40
JACCARD_FAIL = 0.6
SEMANTIC_FAIL = 0.92        # bge-small cosine, question+answer vs eval question+reference
BALANCE_MEAN_GAP = 0.5      # max |mean(n_passages answerable) - mean(n_passages refusal)| per split
BALANCE_KS = 0.15           # max CDF gap between the two classes' passage-count distributions
REVIEW = {"type": "AI-assisted (Claude)", "human_verified": False}
CITATION = re.compile(r'\[\d+\]|\bP0\d\d\b|_V2_C\d+|\bpassage\s*\d|\bchunk\b|\(\d+\)|^\s*[-*•]|\n', re.I)
ABBR = re.compile(r'(e\.g|i\.e|et al|vs|Fig|Eq|No|approx)\.$', re.I)


class Report:
    def __init__(self):
        self.results = collections.OrderedDict()

    def add(self, name, errors, info=None):
        self.results[name] = {"pass": not errors, "n_errors": len(errors), "examples": errors[:5]}
        if info is not None:
            self.results[name]["info"] = info

    @property
    def ok(self):
        return all(r["pass"] for r in self.results.values())


def shingles(text, k=SHINGLE):
    t = ' '.join(text.split())
    return {t[i:i + k] for i in range(0, max(0, len(t) - k + 1))}


def jaccard(a, b):
    a, b = set(norm(a).split()), set(norm(b).split())
    return len(a & b) / max(1, len(a | b))


def sentence_count(ans):
    parts = re.split(r'(?<=[.?!])\s+(?=[A-Z])', ans.strip())
    n = 0
    for i, p in enumerate(parts):
        if i < len(parts) - 1 and ABBR.search(p):
            continue
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--no-semantic', action='store_true')
    ap.add_argument('--no-write', action='store_true')
    args = ap.parse_args()
    d = Path(args.dataset)
    rep = Report()
    chunks = load_chunks()
    ev = load_eval()

    # ---- load -------------------------------------------------------------------------------
    rows, errs = {}, []
    for sp in ('train', 'validation'):
        for i, line in enumerate((d / f'{sp}.jsonl').read_text(encoding='utf-8').splitlines(), 1):
            try:
                rows[(sp, i)] = json.loads(line)
            except Exception as e:  # noqa: BLE001
                errs.append(f'{sp}:{i} invalid JSON ({e})')
    prov = load_jsonl(d / 'provenance.jsonl')
    rep.add('json_parse', errs)

    # ---- format ------------------------------------------------------------------------------
    fmt, sysh, rebuild, users = [], [], [], {}
    for k, r in rows.items():
        m = r.get('messages')
        if set(r) != {'messages'} or not isinstance(m, list) or [x.get('role') for x in m] != ['system', 'user', 'assistant']:
            fmt.append(f'{k}: bad message structure')
            continue
        if any(set(x) != {'role', 'content'} or not isinstance(x['content'], str) for x in m):
            fmt.append(f'{k}: message keys/content type')
        if sha(m[0]['content']) != SYSTEM_SHA256:
            sysh.append(f'{k}: system prompt hash {sha(m[0]["content"])[:12]}')
        try:
            u = json.loads(m[1]['content'])
            if list(u) != ['question', 'paper', 'passages'] or not isinstance(u['passages'], list) \
                    or not u['passages'] or not all(isinstance(p, str) and p for p in u['passages']):
                fmt.append(f'{k}: user JSON keys/passages')
            elif build_user(u['question'], u['paper'], u['passages']) != m[1]['content']:
                rebuild.append(f'{k}: user message is not json.dumps(..., ensure_ascii=False)')
            users[k] = u
        except Exception:  # noqa: BLE001
            fmt.append(f'{k}: user content is not JSON')
    rep.add('format', fmt)
    rep.add('system_prompt_sha256', sysh, {"expected": SYSTEM_SHA256})
    rep.add('user_message_rebuild', rebuild)

    # ---- provenance alignment -----------------------------------------------------------------
    pal, pmap = [], {}
    ids = collections.Counter(p['id'] for p in prov)
    pal += [f'duplicate provenance id {i}' for i, c in ids.items() if c > 1]
    for p in prov:
        k = (p['split'], p['line'])
        if k in pmap:
            pal.append(f'two provenance rows for {k}')
        pmap[k] = p
    pal += [f'{k}: no provenance row' for k in rows if k not in pmap]
    pal += [f'{k}: provenance points to missing row' for k in pmap if k not in rows]
    for k, p in pmap.items():
        if k not in users:
            continue
        if p['id'] != f"{p['group_id']}-{p['variant']}":
            pal.append(f'{p["id"]}: id != group_id-variant')
        if [s['text'] for s in p['sources']] != users[k]['passages'] or p['n_passages'] != len(p['sources']):
            pal.append(f'{p["id"]}: sources do not match passages')
        if p.get('review') != REVIEW or p.get('human_verified') is not False:
            pal.append(f'{p["id"]}: review block must be AI-assisted and human_verified false')
        if not p.get('history'):
            pal.append(f'{p["id"]}: empty history')
    rep.add('provenance_alignment', pal)

    # ---- offsets / hashes ---------------------------------------------------------------------
    off = []
    nsrc = 0
    for p in prov:
        for s in p['sources']:
            nsrc += 1
            c = chunks.get(s['chunk_id'])
            if c is None:
                off.append(f'{p["id"]}: unknown chunk {s["chunk_id"]}')
                continue
            if c['text'][s['start_char']:s['end_char']] != s['text']:
                off.append(f'{p["id"]}: offsets do not reproduce text in {s["chunk_id"]}')
            if sha(s['text']) != s['excerpt_sha256']:
                off.append(f'{p["id"]}: excerpt hash mismatch')
            if sha(c['text']) != s['chunk_text_sha256']:
                off.append(f'{p["id"]}: chunk hash mismatch ({s["chunk_id"]})')
            if c['paper_id'] != s['paper_id'] or s['paper_id'] != p['paper_id']:
                off.append(f'{p["id"]}: paper id mismatch in {s["chunk_id"]}')
    rep.add('offsets_and_hashes', off, {"sources_checked": nsrc})

    # ---- assistant format / refusal token ------------------------------------------------------
    afmt, rtok, lens = [], [], []
    for k, r in rows.items():
        if k not in pmap or k not in users:
            continue
        a, p = r['messages'][2]['content'], pmap[k]
        if p['label'] == 'refusal':
            if a != REFUSAL:
                rtok.append(f'{p["id"]}: refusal row target is {a!r}')
            if any(s.get('role') == 'answer' or s.get('selection') == 'answer_source' for s in p['sources']):
                rtok.append(f'{p["id"]}: refusal row contains its answer source')
            continue
        if p['label'] != 'answerable':
            afmt.append(f'{p["id"]}: unknown label {p["label"]}')
        if REFUSAL.lower() in a.lower() or 'insufficient' in a.lower():
            rtok.append(f'{p["id"]}: answerable target mentions the refusal token')
        if not any(s.get('selection') == 'answer_source' for s in p['sources']):
            afmt.append(f'{p["id"]}: answerable row lacks an answer_source passage')
        w = len(a.split())
        lens.append(w)
        if w > MAX_ANSWER_WORDS:
            afmt.append(f'{p["id"]}: answer has {w} words')
        if a != a.strip() or not a.endswith('.') or sentence_count(a) != 1:
            afmt.append(f'{p["id"]}: answer is not exactly one sentence: {a!r}')
        if CITATION.search(a):
            afmt.append(f'{p["id"]}: answer contains citation/ID/list markup: {a!r}')
    rep.add('assistant_format', afmt, {"answer_words_max": max(lens or [0]), "answer_words_mean": round(sum(lens) / max(1, len(lens)), 1)})
    rep.add('refusal_token_exactness', rtok, {"token": REFUSAL})

    # ---- length limits -------------------------------------------------------------------------
    ll = []
    for k, u in users.items():
        n = len(u['passages'])
        if not 1 <= n <= MAX_PASSAGES:
            ll.append(f'{k}: {n} passages')
        for t in u['passages']:
            if not MIN_PASSAGE_CHARS <= len(t) <= MAX_PASSAGE_CHARS:
                ll.append(f'{k}: passage length {len(t)}')
        if len(rows[k]['messages'][1]['content']) > MAX_USER_CHARS:
            ll.append(f'{k}: user message {len(rows[k]["messages"][1]["content"])} chars')
    rep.add('length_limits', ll, {"max_passages": MAX_PASSAGES, "passage_chars": [MIN_PASSAGE_CHARS, MAX_PASSAGE_CHARS],
                                  "max_user_chars": MAX_USER_CHARS, "max_answer_words": MAX_ANSWER_WORDS})

    # ---- split integrity -----------------------------------------------------------------------
    si = []
    gsplit = collections.defaultdict(set)
    papers = collections.defaultdict(set)
    for p in prov:
        gsplit[p['group_id']].add(p['split'])
        papers[p['split']].add(p['paper_id'])
        src_papers = {s['paper_id'] for s in p['sources']}
        if p['split'] == 'train' and src_papers & set(HOLDOUT_PAPERS):
            si.append(f'{p["id"]}: train row uses hold-out paper passages {sorted(src_papers & set(HOLDOUT_PAPERS))}')
        if p['split'] == 'validation' and not src_papers <= set(HOLDOUT_PAPERS):
            si.append(f'{p["id"]}: validation row uses non-hold-out passages')
    si += [f'group {g} in splits {sorted(s)}' for g, s in gsplit.items() if len(s) > 1]
    if papers['train'] & papers['validation']:
        si.append(f'papers in both splits: {sorted(papers["train"] & papers["validation"])}')
    if papers['validation'] != set(HOLDOUT_PAPERS):
        si.append(f'validation papers {sorted(papers["validation"])} != hold-out {HOLDOUT_PAPERS}')
    rep.add('split_integrity', si, {"holdout_papers": list(HOLDOUT_PAPERS), "train_papers": len(papers['train']),
                                    "validation_papers": sorted(papers['validation'])})

    # ---- duplicates / consistency ----------------------------------------------------------------
    du = []
    conv = collections.Counter(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows.values())
    du += [f'{c} identical conversations' for c in conv.values() if c > 1]
    inp = collections.Counter((norm(u['question']), tuple(sorted(u['passages']))) for u in users.values())
    du += [f'{c} rows share question and passage set' for c in inp.values() if c > 1]
    gq = collections.defaultdict(set)
    for k, p in pmap.items():
        if k in users:
            gq[norm(users[k]['question'])].add(p['group_id'])
    du += [f'question shared by groups {sorted(g)}' for g in gq.values() if len(g) > 1]
    for k, u in users.items():
        if len(set(u['passages'])) != len(u['passages']):
            du.append(f'{k}: repeated passage inside one row')
    rep.add('duplicates', du)

    cons = []
    by_group = collections.defaultdict(list)
    for k, p in pmap.items():
        if k in rows:
            by_group[p['group_id']].append((p, rows[k], users.get(k)))
    for g, items in by_group.items():
        qs = {it[2]['question'] for it in items if it[2]}
        ans = {it[1]['messages'][2]['content'] for it in items if it[0]['label'] == 'answerable'}
        if len(qs) > 1:
            cons.append(f'{g}: question text differs across variants')
        if len(ans) > 1:
            cons.append(f'{g}: answer differs across variants')
        if not any(it[0]['variant'] == 'direct' for it in items):
            cons.append(f'{g}: no direct variant')
        if len({it[0]['variant'] for it in items}) != len(items):
            cons.append(f'{g}: repeated variant')
    rep.add('variant_consistency', cons, {"groups": len(by_group)})

    # ---- refusal rows must not contain the group's evidence ---------------------------------------
    # error: a refusal passage shares a 30-char span with the group's answer source.
    # warning only: a refusal passage contains a multi-digit number that also occurs in the answer.
    ra, warn = [], []
    for g, items in by_group.items():
        srcs = [s['text'] for it in items for s in it[0]['sources'] if s.get('selection') == 'answer_source']
        ans = next((it[1]['messages'][2]['content'] for it in items if it[0]['label'] == 'answerable'), '')
        nums = {n for n in re.findall(r'\d[\d.,]*\d|\d{2,}', ans)}
        src_sh = set().union(*[shingles(t, 30) for t in srcs]) if srcs else set()
        for it in items:
            if it[0]['label'] != 'refusal':
                continue
            for t in it[2]['passages'] if it[2] else []:
                if shingles(t, 30) & src_sh:
                    ra.append(f'{it[0]["id"]}: refusal passage overlaps the answer source')
                hit = sorted(n for n in nums if re.search(r'(?<![\d.])' + re.escape(n) + r'(?![\d])', t.replace(',', '')))
                if hit:
                    warn.append(f'{it[0]["id"]}: answer number(s) {hit} appear in a refusal passage: {t[:90]!r}')
    rep.add("refusal_evidence_absent", ra, {"number_warnings": warn})
    for w in warn: print("WARN", w)

    # ---- passage-count balance --------------------------------------------------------------------
    bal, binfo = [], {}
    for sp in ('train', 'validation'):
        dist = {lab: collections.Counter(p['n_passages'] for p in prov if p['split'] == sp and p['label'] == lab)
                for lab in ('answerable', 'refusal')}
        if not all(dist.values()):
            bal.append(f'{sp}: a class is empty')
            continue
        tot = {lab: sum(c.values()) for lab, c in dist.items()}
        mean = {lab: sum(k * v for k, v in c.items()) / tot[lab] for lab, c in dist.items()}
        ks, ca, cr = 0.0, 0, 0
        for n in range(1, MAX_PASSAGES + 1):
            ca += dist['answerable'][n]
            cr += dist['refusal'][n]
            ks = max(ks, abs(ca / tot['answerable'] - cr / tot['refusal']))
        binfo[sp] = {"answerable": dict(sorted(dist['answerable'].items())), "refusal": dict(sorted(dist['refusal'].items())),
                     "mean_answerable": round(mean['answerable'], 2), "mean_refusal": round(mean['refusal'], 2),
                     "max_cdf_gap": round(ks, 3), "refusal_share": round(tot['refusal'] / (tot['refusal'] + tot['answerable']), 3)}
        if abs(mean['answerable'] - mean['refusal']) > BALANCE_MEAN_GAP:
            bal.append(f'{sp}: mean passages {mean}')
        if ks > BALANCE_KS:
            bal.append(f'{sp}: passage-count CDF gap {ks:.3f}')
        if set(dist['answerable']) != set(dist['refusal']):
            bal.append(f'{sp}: passage-count support differs {sorted(dist["answerable"])} vs {sorted(dist["refusal"])}')
    rep.add('passage_count_balance', bal, binfo)

    # ---- leakage vs evaluation set ----------------------------------------------------------------
    lk, linfo = [], {}
    eq = {norm(e['question']): e['id'] for e in ev}
    gold_ids = set()
    gold_sh = {}
    for e in ev:
        g = e.get('gold_chunk_ids') or []
        g = [x.strip() for x in re.split(r'[,;\s]+', g)] if isinstance(g, str) else list(g)
        gold_ids |= {x for x in g if x}
        for x in e.get('evidence') or []:
            gold_ids.add(x['chunk_id'])
            for s in shingles(x['text']):
                gold_sh.setdefault(s, e['id'])
        for s in shingles(e.get('reference_answer') or ''):
            gold_sh.setdefault(s, e['id'])
    jmax = (0, None)
    for k, u in users.items():
        p = pmap.get(k)
        if p is None:
            continue
        nq = norm(u['question'])
        if nq in eq:
            lk.append(f'{p["id"]}: question identical to {eq[nq]}')
        for e in ev:
            j = jaccard(u['question'], e['question'])
            if j > jmax[0]:
                jmax = (round(j, 3), f'{p["group_id"]}~{e["id"]}')
            if j >= JACCARD_FAIL:
                lk.append(f'{p["id"]}: question Jaccard {j:.2f} with {e["id"]}')
        for s in p['sources']:
            if s['chunk_id'] in gold_ids:
                lk.append(f'{p["id"]}: uses eval gold chunk {s["chunk_id"]}')
            hit = next((gold_sh[x] for x in shingles(s['text']) if x in gold_sh), None)
            if hit:
                lk.append(f'{p["id"]}: passage shares a {SHINGLE}-char span with {hit} gold evidence/reference')
        a = rows[k]['messages'][2]['content']
        hit = next((gold_sh[x] for x in shingles(a) if x in gold_sh), None)
        if hit:
            lk.append(f'{p["id"]}: answer shares a {SHINGLE}-char span with {hit}')
    lk = sorted(set(lk))
    linfo.update({"eval_questions": len(ev), "gold_chunks": len(gold_ids), "shingle_chars": SHINGLE,
                  "max_question_jaccard": jmax[0], "max_question_jaccard_pair": jmax[1], "jaccard_fail": JACCARD_FAIL})

    if not args.no_semantic:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device='cpu')
            groups = {}
            for k, p in pmap.items():
                if k in users and p['label'] == 'answerable':
                    groups[p['group_id']] = u_text = users[k]['question'] + ' ' + rows[k]['messages'][2]['content']
                elif k in users:
                    groups.setdefault(p['group_id'], users[k]['question'])
            gids = sorted(groups)
            ev_txt = [e['question'] + ' ' + (e.get('reference_answer') or '') for e in ev]
            A = model.encode([groups[g] for g in gids], normalize_embeddings=True, batch_size=64)
            B = model.encode(ev_txt, normalize_embeddings=True, batch_size=64)
            S = A @ B.T
            pairs = sorted(((float(S[i, j]), gids[i], ev[j]['id']) for i in range(len(gids)) for j in range(len(ev))), reverse=True)
            linfo["semantic"] = {"model": EMBED_MODEL, "revision": EMBED_REVISION, "fail_at": SEMANTIC_FAIL,
                                 "max_cosine": round(pairs[0][0], 3),
                                 "pairs_ge_0.80": sum(1 for x in pairs if x[0] >= 0.80),
                                 "top10": [[g, q, round(s, 3)] for s, g, q in pairs[:10]]}
            lk += [f'{g}: cosine {s:.3f} with {q} (question+answer)' for s, g, q in pairs if s >= SEMANTIC_FAIL]
        except Exception as e:  # noqa: BLE001
            linfo["semantic"] = f'skipped: {type(e).__name__}: {e}'
    else:
        linfo["semantic"] = "skipped (--no-semantic)"
    rep.add('eval_leakage', lk, linfo)

    # ---- human verification honesty --------------------------------------------------------------
    hv = [p['id'] for p in prov if p.get('human_verified') is not False or p.get('review', {}).get('human_verified') is not False]
    rep.add('no_human_verified_claims', hv)

    # ---- summary ---------------------------------------------------------------------------------
    counts = collections.Counter((p['split'], p['variant']) for p in prov)
    summary = {
        "dataset": d.as_posix(),
        "rows": len(rows),
        "groups": len(by_group),
        "by_split": {sp: {v: counts[(sp, v)] for v in sorted({v for s, v in counts if s == sp})} | {"total": sum(c for (s, _), c in counts.items() if s == sp)}
                     for sp in ('train', 'validation')},
        "by_label": dict(collections.Counter(p['label'] for p in prov)),
        "human_verified_rows": 0 if not hv else len(hv),
        "system_prompt_sha256": SYSTEM_SHA256,
        "corpus_sha256": file_sha(CHUNKS),
        "eval_file_sha256": file_sha(EVAL),
        "files_sha256": {f: file_sha(d / f) for f in ('train.jsonl', 'validation.jsonl', 'provenance.jsonl')},
        "checker": "tools/data/check_dataset.py",
        "all_passed": rep.ok,
        "checks": rep.results,
    }
    for name, r in rep.results.items():
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {name:28s} errors={r['n_errors']}" + (f"  e.g. {r['examples'][0]}" if r['examples'] else ''))
    print(json.dumps({"rows": summary["rows"], "by_split": summary["by_split"], "by_label": summary["by_label"]}, ensure_ascii=False))
    print(json.dumps({"passage_count_balance": binfo}, ensure_ascii=False))
    print(json.dumps({"eval_leakage": linfo}, ensure_ascii=False))
    print('ALL CHECKS PASSED' if rep.ok else 'CHECKS FAILED')
    if not args.no_write:
        (d / 'checks.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    sys.exit(0 if rep.ok else 1)


if __name__ == '__main__':
    main()
