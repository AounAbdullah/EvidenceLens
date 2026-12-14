"""Handbook Track-1 metrics computed from the saved test runs (no model calls).

  python analysis/final_comparison/extra_metrics.py  -> prints and writes extra_metrics.json

Definitions (answerable test questions, n = 27, unless stated):
- ROUGE-1 / ROUGE-L F1 of the released answer against the reference answer.
  - Tokens: lower-cased \\w+ words.
  - "answered" averages over answered questions only.
  - "all27" scores withheld answers as 0.
  - Lexical overlap only, not correctness.
- Section-level Recall@6: fraction of gold (paper, section) pairs that appear among the top-6 retrieved chunks.
  - The gold section of a gold chunk is its heuristic section label, which is unverified.
- Paper-level Recall@6: fraction of gold papers represented in the top-6 chunks.
- [PaperID] citation precision: released claims whose cited spans all come from a gold paper of the question, divided by released claims.
- [PaperID, Sec] citation precision: released claims whose cited spans all fall in a gold (paper, section), divided by released claims.
  - Gold labels may be incomplete, so both values are lower bounds.
- Cross-paper conflation: answered questions whose released answer contains at least one claim citing a paper that is not a gold paper of the question.
  - The claim may still be true of that paper. The error is that it is presented as part of the answer to the question.
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"frozen": ROOT / "frozen/baseline_3b", "base": ROOT / "results/rag_runs/test_base_float16",
        "adapter": ROOT / "results/rag_runs/test_adapter_float16"}

chunks = {}
for line in open(ROOT / "data/processed_v2/chunks.jsonl", encoding="utf-8"):
    c = json.loads(line); chunks[c["chunk_id"]] = c
d = json.load(open(ROOT / "evaluation/test_reviewed.json", encoding="utf-8"))
QS = [q for q in (d if isinstance(d, list) else d["questions"])]
ANS = [q for q in QS if q["answerable"] == "yes"]

tok = lambda s: re.findall(r"\w+", (s or "").lower())


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def rouge(pred, ref):
    a, b = tok(pred), tok(ref)
    if not a or not b:
        return 0.0, 0.0
    from collections import Counter
    ov = sum((Counter(a) & Counter(b)).values())
    l = lcs(a, b)
    return f1(ov / len(a), ov / len(b)), f1(l / len(a), l / len(b))


def strip_citations(ans):
    return re.sub(r"\[[^\]]*\]", " ", ans or "")


def gold_of(q):
    g = [x for x in q["gold_chunk_ids"].split(",") if x]
    return set(q["paper_ids"] or []) | {chunks[x]["paper_id"] for x in g}, {(chunks[x]["paper_id"], chunks[x]["section"]) for x in g}


def load(run_dir):
    return {q["id"]: json.load(open(run_dir / f"{q['id']}.json", encoding="utf-8")) for q in QS}


out = {}
for name, rd in RUNS.items():
    run = load(rd)
    r1a, rla, r1all, rlall, sec_rec, pap_rec = [], [], [], [], [], []
    claims = cp_ok = cs_ok = 0; conflated = []
    for q in ANS:
        r = run[q["id"]]; gp, gs = gold_of(q)
        top6 = [c["chunk_id"] for c in r["retrieval"][0]["candidates"][:6]]
        sec_rec.append(len(gs & {(chunks[c]["paper_id"], chunks[c]["section"]) for c in top6}) / len(gs))
        pap_rec.append(len(gp & {chunks[c]["paper_id"] for c in top6}) / len(gp))
        if r["status"] == "answered":
            s1, sl = rouge(strip_citations(r["answer"]), q["reference_answer"])
            r1a.append(s1); rla.append(sl); r1all.append(s1); rlall.append(sl)
            units = {u["evidence_id"]: u for u in r["candidate_units"] + r["selected_units"]}
            off = False
            for c in r["claims"]:
                us = [units[e] for e in c["evidence_ids"] if e in units]
                claims += 1
                pok = all(u["paper_id"] in gp for u in us)
                cp_ok += pok; cs_ok += all((u["paper_id"], u["section"]) in gs for u in us)
                off |= not pok
            if off:
                conflated.append(q["id"])
        else:
            r1all.append(0.0); rlall.append(0.0)
    mean = lambda x: round(sum(x) / len(x), 4) if x else None
    out[name] = {"n_answerable": len(ANS), "n_answered": len(rla),
                 "rouge1_f_answered": mean(r1a), "rougeL_f_answered": mean(rla),
                 "rouge1_f_all27": mean(r1all), "rougeL_f_all27": mean(rlall),
                 "section_recall_at6": mean(sec_rec), "paper_recall_at6": mean(pap_rec),
                 "released_claims": claims,
                 "paper_citation_precision": round(cp_ok / claims, 4) if claims else None,
                 "paper_section_citation_precision": round(cs_ok / claims, 4) if claims else None,
                 "cross_paper_conflation": {"count": len(conflated), "of_answered": len(rla), "questions": conflated}}
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).with_name("extra_metrics.json"), "w"), indent=1)
