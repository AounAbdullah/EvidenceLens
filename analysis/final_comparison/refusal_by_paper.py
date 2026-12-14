"""Attempt-1 refusals per (question, paper) slot, split by whether the paper is a labelled gold paper.
Gold-paper labels (evaluation/test_reviewed.json paper_ids) may be incomplete, so 'nongold' is approximate.
  python analysis/final_comparison/refusal_by_paper.py  -> prints and writes refusal_by_paper.json"""
import json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "evaluation/test_reviewed.json", encoding="utf-8"))
Q = {q["id"]: q for q in (d if isinstance(d, list) else d["questions"])}
out = {}
for s in ["test_base_float16", "test_adapter_float16"]:
    c = Counter()
    for qid, q in Q.items():
        r = json.load(open(ROOT / "results/rag_runs" / s / f"{qid}.json", encoding="utf-8"))
        gold = set(q["paper_ids"] or [])
        for a in r["attempts"]:
            if a["attempt"] != 1:
                continue
            refuse = a["raw_generation"].strip().upper().startswith("INSUFFICIENT")
            kind = "unanswerable_question" if q["answerable"] != "yes" else ("gold_paper" if a["paper_id"] in gold else "nongold_paper")
            c[f"{kind}/{'refuse' if refuse else 'answer'}"] += 1
    out[s] = dict(sorted(c.items()))
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).with_name("refusal_by_paper.json"), "w"), indent=1)
