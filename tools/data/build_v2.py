"""Build EvidenceLens instruction dataset v2 from v1 plus audit decisions.

Usage: python tools/data/build_v2.py datasets/v1 datasets/v2 [--manual tools/data/v2_manual_rejects.json]

Deterministic (seed 20261214). Distractors are exact same-paper corpus sentences, outside eval gold
chunks and without text overlap with any eval gold evidence. Automatic safety filters reject
candidate distractors that share answer numbers, the question's attribute (learning rate, batch,
GPUs, ...), two or more answer key words, or are near-paraphrases of the answer passage.
The selected distractors were then read by the AI reviewer; rejected spans are listed in the
manual-rejects file and excluded on rebuild.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMBED_MODEL, EMBED_REVISION, HOLDOUT_PAPERS, REFUSAL, build_user, content_words, load_chunks,
                    load_eval, numbers, sentence_spans, sha, write_jsonl)
from audit_v1 import load_v1
import v2_decisions as D

SEED = 20261214
EVAL_SIM_MAX = 0.75  # bge-small cosine to any same-paper eval question+reference answer
REVIEW = {'type': 'AI-assisted (Claude)', 'human_verified': False}

ATTR = {
    'lr': r'learning[- ]rate|\blr\b', 'batch': r'batch', 'epoch': r'epoch',
    'optimizer': r'optimi[sz]er|\badam|adafactor|\bsgd\b', 'hardware': r'\bgpus?\b|v100|a100|p100|a40|\btpu|1080|nvidia',
    'warmup': r'warm', 'weight_decay': r'weight decay', 'params': r'parameter', 'arch': r'\blayers?\b|hidden size|\bheads\b',
    'resolution': r'resolution|\d+\s*[x×]\s*\d+', 'seqlen': r'sequence length|\bmax(imum)? (sequence )?length',
    'steps': r'\bsteps\b|iterations', 'tokenizer': r'tokeni[sz]|vocabular', 'temperature': r'temperature',
    'loss': r'\bloss\b', 'metric': r'metric|\bf1\b|anls|accuracy|\bap50?\b|\bmap\b|ndcg|bleu|recall|score',
    'init': r'initiali[sz]|pre-?trained (weights|model)', 'ocr': r'\bocr\b|tesseract|textract|read api',
    'schedule': r'schedul|decay', 'mask': r'mask', 'backbone': r'backbone|resnet|resnext|\bvit\b',
    'precision': r'bfloat16|fp16|precision', 'storage': r'storage|cpfs|\boss\b', 'parallel': r'parallel',
    'split': r'\bsplits?\b|train(ing)? set|validation set|test set', 'seed': r'\bseeds?\b',
    'curriculum': r'curriculum|stage', 'decoding': r'decod', 'lora': r'lora|adapter', 'crop': r'crop',
}

DIRECT_DIST = {1: .40, 2: .30, 3: .20, 4: .10}
LONG_DIST = {3: .20, 4: .20, 5: .20, 6: .15, 7: .12, 8: .13}


def attrs(text):
    t = text.lower()
    return {k for k, rx in ATTR.items() if re.search(rx, t)}


def sig_numbers(text):
    return {n.replace(',', '') for n in numbers(text)} - {'1', '2', '3', '0'}


def overlap30(a, b, k=30):
    if len(a) < k or len(b) < k:
        return a in b or b in a
    sh = {a[i:i + k] for i in range(len(a) - k + 1)}
    return any(b[j:j + k] in sh for j in range(len(b) - k + 1))


def quota(n, dist, rng):
    keys = list(dist)
    raw = [dist[k] * n for k in keys]
    base = [int(x) for x in raw]
    rem = n - sum(base)
    order = sorted(range(len(keys)), key=lambda i: -(raw[i] - base[i]))
    for i in order[:rem]:
        base[i] += 1
    out = [k for k, c in zip(keys, base) for _ in range(c)]
    rng.shuffle(out)
    return out


def qtype(q):
    ql = q.lower()
    if ql.startswith('why') or 'reason' in ql or ' why ' in ql:
        return 'motivation'
    if re.search(r'learning rate|batch|optimizer|epoch|gpu|warm|weight decay|iterations|steps|hardware|initializ|parameters|'
                 r'sequence length|resolution|tokenizer|temperature|precision|lora|backbone|implementation|library|framework|'
                 r'ocr (engine|service)|package|computing service|storage|parallelism|checkpoint|layers|hidden size|heads|'
                 r'duration|how long|vocabulary', ql):
        return 'experimental_setting'
    if re.search(r'metric|evaluat|accuracy|f1|anls|score', ql):
        return 'evaluation'
    if re.search(r'how many|count|size|proportion|fraction|scale|limit|total', ql):
        return 'dataset_statistic'
    return 'method_mechanism'


def main(v1_dir, out_dir, manual_path=None):
    rng = random.Random(SEED)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    ev = load_eval()
    manual = json.loads(Path(manual_path).read_text(encoding='utf-8')) if manual_path and Path(manual_path).exists() else {}
    manual_rejects = [(r['group'], r['text']) for r in manual.get('rejects', [])]
    manual_global = [r['text'] for r in manual.get('global_reject_substrings', [])]
    gold_ids = {e['chunk_id'] for q in ev for e in q.get('evidence', [])}
    gold_texts = [e['text'] for q in ev for e in q.get('evidence', [])]
    v1 = load_v1(v1_dir)
    system = v1[0]['raw']['messages'][0]['content']

    def src(cid, start, end):
        c = chunks[cid]
        t = c['text'][start:end]
        return {'chunk_id': cid, 'paper_id': c['paper_id'], 'page': c['page'], 'section_label': c['section'],
                'section_label_verified': False, 'source_url': c.get('source_url'), 'start_char': start, 'end_char': end,
                'text': t, 'excerpt_sha256': sha(t), 'chunk_text_sha256': sha(c['text'])}

    def locate(cid, text):
        t = chunks[cid]['text']
        i = t.find(text)
        assert i >= 0 and t.find(text, i + 1) < 0, (cid, text[:60])
        return src(cid, i, i + len(text))

    # ---------------- groups ----------------
    groups = collections.OrderedDict()
    for r in v1:
        g = groups.setdefault(r['gid'], {'gid': r['gid'], 'split': r['split'], 'v1_rows': {}, 'origin': 'v1'})
        g['v1_rows'][r['variant']] = r
    for gid, g in list(groups.items()):
        if gid in D.REMOVE:
            del groups[gid]
            continue
        d = g['v1_rows']['direct']
        s0 = d['sources'][0]
        g['question'] = d['question']
        g['paper'] = d['paper']
        g['paper_id'] = s0['paper_id']
        g['answer'] = d['answer']
        g['answer_src'] = src(s0['chunk_id'], s0['start_char'], s0['end_char'])
        g['v1_extra'] = {}
        for var, r in g['v1_rows'].items():
            if var == 'direct':
                continue
            for s in r['sources']:
                if s['text'] != s0['text'] or var == 'missing_evidence':
                    g['v1_extra'][var] = src(s['chunk_id'], s['start_char'], s['end_char'])
        g['history'] = [{'version': 'v1', 'ids': sorted(r['id'] for r in g['v1_rows'].values())}]
        e = D.EDITS.get(gid)
        if e:
            changes = []
            if 'question' in e:
                g['question'] = e['question']; changes.append('question edited')
            if 'answer' in e:
                g['answer'] = e['answer']; changes.append('answer edited')
            if 'source' in e:
                g['answer_src'] = locate(*e['source']); changes.append('answer source replaced')
            f = next(x for x in D.FINDINGS if x['group'] == gid)
            g['history'].append({'version': 'v2', 'change': '; '.join(changes), 'reason': f['evidence'], 'category': f['category']})
        g['qtype'] = qtype(g['question'])
    for n in D.NEW_GROUPS:
        a = locate(n['chunk'], n['excerpt'])
        groups[n['gid']] = {'gid': n['gid'], 'split': 'validation' if n['paper'] in HOLDOUT_PAPERS else 'train',
                            'origin': 'new_v2', 'question': n['question'], 'paper': chunks[n['chunk']]['title'],
                            'paper_id': n['paper'], 'answer': n['answer'], 'answer_src': a, 'v1_extra': {}, 'v1_rows': {},
                            'qtype': n['type'], 'history': [{'version': 'v2', 'change': 'new question',
                                                             'reason': 'Diversify question types (motivation/mechanism/results) from non-eval chunks'}]}
        assert chunks[n['chunk']]['paper_id'] == n['paper']
        assert n['chunk'] not in gold_ids

    # ---------------- distractor pool ----------------
    gold_shingles = {gt[i:i + 40] for gt in gold_texts for i in range(len(gt) - 39)}
    pool = collections.defaultdict(list)
    seen = set()
    for cid, c in chunks.items():
        if cid in gold_ids:
            continue
        t = c['text']
        for s, e in sentence_spans(t):
            sent = t[s:e]
            if not (50 <= len(sent) <= 420) or not (sent[0].isupper() or sent[0].isdigit()):
                continue
            if sent[-1] not in '.?!' or 'http' in sent or '@' in sent:
                continue
            alpha = sum(ch.isalpha() for ch in sent) / len(sent)
            digits = sum(ch.isdigit() for ch in sent) / len(sent)
            if alpha < 0.65 or digits > 0.15 or len(sent.split()) < 8:
                continue
            key = (c['paper_id'], sent)
            if key in seen or any(m in sent for m in manual_global):
                continue
            if any(sent[i:i + 40] in gold_shingles for i in range(0, max(1, len(sent) - 39))):
                continue
            seen.add(key)
            pool[c['paper_id']].append({'cid': cid, 's': s, 'e': e, 'text': sent})

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION)
    enc = lambda xs: model.encode(xs, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    pool_emb = {pid: enc([p['text'] for p in items]) for pid, items in pool.items()}
    # drop same-paper sentences that are semantically close to an eval question + reference answer
    ev_emb = enc([q['question'] + ' ' + q['reference_answer'] for q in ev])
    removed_eval_sim = 0
    for pid in list(pool):
        idx = [j for j, q in enumerate(ev) if pid in (q.get('paper_ids') or [])]
        if not idx:
            continue
        sims = (pool_emb[pid] @ ev_emb[idx].T).max(1)
        keep = [k for k in range(len(pool[pid])) if sims[k] < EVAL_SIM_MAX]
        removed_eval_sim += len(pool[pid]) - len(keep)
        pool[pid] = [pool[pid][k] for k in keep]
        pool_emb[pid] = pool_emb[pid][keep]
    stats = {'pool_sentences': sum(len(v) for v in pool.values()), 'removed_eval_similar': removed_eval_sim,
             'eval_sim_max': EVAL_SIM_MAX}
    print('pool', stats)
    gl = list(groups.values())
    q_emb = enc(['Represent this sentence for searching relevant passages: ' + g['question'] for g in gl])
    a_emb = enc([g['answer_src']['text'] for g in gl])
    used_answer_texts = {g['answer_src']['text'] for g in gl}

    def candidates(gi, g, label):
        pid = g['paper_id']
        items, E = pool[pid], pool_emb[pid]
        qs, as_ = E @ q_emb[gi], E @ a_emb[gi]
        qattr = attrs(g['question'])
        ans_nums = sig_numbers(g['answer_src']['text']) | sig_numbers(g['answer'])
        key = content_words(g['answer']) - content_words(g['question']) - content_words(g['paper'])
        out = []
        for k, p in enumerate(items):
            t = p['text']
            if any(gid_ == g['gid'] and m in t for gid_, m in manual_rejects):
                continue
            if overlap30(t, g['answer_src']['text']):
                continue
            if sig_numbers(t) & ans_nums:
                continue
            if attrs(t) & qattr:
                continue
            if len(key & content_words(t)) >= 2:
                continue
            if as_[k] > 0.85:
                continue
            out.append((float(qs[k]), k))
        out.sort(reverse=True)
        return out

    # ---------------- variants and passage counts ----------------
    extra_refusal = set()
    for split in ('train', 'validation'):
        wd = [g['gid'] for g in gl if g['origin'] == 'v1' and g['split'] == split and 'with_distractor' in g['v1_rows']]
        rng.shuffle(wd)
        extra_refusal.update(wd[: len(wd) // 2])
    rows = []
    for gi, g in enumerate(gl):
        vs = ['direct']
        if g['origin'] == 'new_v2':
            vs += ['with_distractors', 'missing_evidence']
        else:
            if 'with_distractor' in g['v1_rows']:
                vs.append('with_distractors')
            if 'missing_evidence' in g['v1_rows'] or g['gid'] in extra_refusal:
                vs.append('missing_evidence')
        for v in vs:
            rows.append({'gi': gi, 'g': g, 'variant': v})
    for split in ('train', 'validation'):
        R = [r for r in rows if r['g']['split'] == split]
        dr = [r for r in R if r['variant'] == 'direct']
        lr = [r for r in R if r['variant'] == 'with_distractors']
        for r, n in zip(dr, quota(len(dr), DIRECT_DIST, rng)):
            r['n'] = n
        for r, n in zip(lr, quota(len(lr), LONG_DIST, rng)):
            r['n'] = n
        ans_counts = sorted(r['n'] for r in dr + lr)
        rf = [r for r in R if r['variant'] == 'missing_evidence']
        m = len(rf)
        target = [ans_counts[min(len(ans_counts) - 1, int((i + 0.5) * len(ans_counts) / m))] for i in range(m)]
        rng.shuffle(target)
        for r, n in zip(rf, target):
            r['n'] = n

    # ---------------- fill passages ----------------
    import hashlib

    def h(*parts):
        return hashlib.sha256('|'.join(map(str, parts)).encode('utf-8')).hexdigest()

    for r in rows:
        g, gi, n = r['g'], r['gi'], r['n']
        rrng = random.Random(h(SEED, g['gid'], r['variant']))
        label = 'refusal' if r['variant'] == 'missing_evidence' else 'answerable'
        cands = candidates(gi, g, label)
        items = pool[g['paper_id']]
        chosen = []
        if label == 'answerable':
            chosen.append(dict(g['answer_src'], role='answer', selection='answer_source'))
            if r['variant'] == 'with_distractors' and 'with_distractor' in g['v1_extra']:
                chosen.append(dict(g['v1_extra']['with_distractor'], role='distractor', selection='v1_distractor'))
        else:
            if 'missing_evidence' in g['v1_extra']:
                chosen.append(dict(g['v1_extra']['missing_evidence'], role='distractor', selection='v1_missing_evidence'))
        need = n - len(chosen)
        if need > 0:
            texts = {c['text'] for c in chosen}
            near = sorted((k for _, k in cands[:12]), key=lambda k: h(g['gid'], r['variant'], items[k]['text']))
            rest = sorted((k for _, k in cands[12:]), key=lambda k: h(g['gid'], r['variant'], items[k]['text']))
            n_near = 0 if need <= 0 else (1 if need <= 2 else max(1, need // 2))
            if label == 'refusal' and n <= 2 and rrng.random() < 0.5:
                n_near = need  # harder short refusals: all near-topic
            picks = [(k, 'near_topic') for k in near[:n_near]] + [(k, 'same_paper') for k in rest]
            for k, how in picks:
                if need == 0:
                    break
                p = items[k]
                if p['text'] in texts:
                    continue
                texts.add(p['text'])
                chosen.append(dict(src(p['cid'], p['s'], p['e']), role='distractor', selection=how))
                need -= 1
            assert need == 0, (g['gid'], r['variant'])
        rrng.shuffle(chosen)
        r['sources'] = chosen
        r['label'] = label

    # ---------------- write ----------------
    out = {'train': [], 'validation': []}
    prov = []
    rows.sort(key=lambda r: (r['g']['split'], r['g']['gid'], r['variant']))
    per_split = collections.defaultdict(list)
    for r in rows:
        per_split[r['g']['split']].append(r)
    for split in ('train', 'validation'):
        R = per_split[split]
        rng.shuffle(R)
        for i, r in enumerate(R, 1):
            g = r['g']
            passages = [s['text'] for s in r['sources']]
            answer = REFUSAL if r['label'] == 'refusal' else g['answer']
            out[split].append({'messages': [{'role': 'system', 'content': system},
                                            {'role': 'user', 'content': build_user(g['question'], g['paper'], passages)},
                                            {'role': 'assistant', 'content': answer}]})
            hist = list(g['history'])
            v1id = None
            if g['origin'] == 'v1':
                v1var = {'direct': 'direct', 'with_distractors': 'with_distractor', 'missing_evidence': 'missing_evidence'}[r['variant']]
                if v1var in g['v1_rows']:
                    v1id = f"{g['gid']}-{v1var}"
                    hist.append({'version': 'v2', 'change': f"carried from {v1id}; passages now {len(passages)} "
                                 f"({sum(1 for s in r['sources'] if s['selection'] in ('near_topic', 'same_paper'))} new same-paper distractor spans)"})
                else:
                    hist.append({'version': 'v2', 'change': 'new refusal variant for existing question',
                                 'reason': 'Break the passage-count shortcut and add refusal rows with same-paper context'})
            prov.append({'id': f"{g['gid']}-{r['variant']}", 'group_id': g['gid'], 'split': split, 'line': i,
                         'variant': r['variant'], 'label': r['label'], 'paper_id': g['paper_id'],
                         'question_type': g['qtype'], 'n_passages': len(passages), 'v1_id': v1id,
                         'sources': r['sources'], 'review': dict(REVIEW), 'human_verified': False, 'history': hist})
    write_jsonl(out_dir / 'train.jsonl', out['train'])
    write_jsonl(out_dir / 'validation.jsonl', out['validation'])
    write_jsonl(out_dir / 'provenance.jsonl', prov)
    (out_dir / 'audit').mkdir(exist_ok=True)
    (out_dir / 'audit' / 'build_stats.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print(json.dumps({s: len(v) for s, v in out.items()}),
          collections.Counter((p['split'], p['variant']) for p in prov))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    manual = None
    if '--manual' in sys.argv:
        manual = sys.argv[sys.argv.index('--manual') + 1]
        args = [a for a in args if a != manual]
    main(args[0], args[1], manual)
