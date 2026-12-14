"""Score the NLI support verifier against labels.

  python analysis/verifier_eval/score.py human_labels.json [ai_labels.json]

A verifier ACCEPT is counted correct only when the label is "supported" (strict); "partially" counts as not supported.
precision = P(label supported | verifier accepted); recall_in_sample = P(verifier accepted | label supported).
Recall is over this purposely-sampled set (all accepts + hardest rejects + numeric rejects), not over all checks.
If two label files are given, Cohen's kappa between them is reported (for example human vs AI second rater).
"""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
items = {i["item_id"]: i for i in json.load(open(ROOT / "items.json", encoding="utf-8"))}

def load(p):
    d = json.load(open(p, encoding="utf-8"))
    return d, {x["item_id"]: x["label"] for x in d["labels"]}

def kappa(a, b, cats=("supported", "partially", "not_supported")):
    ids = [i for i in a if i in b]
    po = sum(a[i] == b[i] for i in ids) / len(ids)
    pa, pb = Counter(a[i] for i in ids), Counter(b[i] for i in ids)
    pe = sum(pa[c] * pb[c] for c in cats) / len(ids) ** 2
    return {"n": len(ids), "observed_agreement": round(po, 3), "cohen_kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None}

def score(lab):
    ids = [i for i in lab if i in items]
    acc = [i for i in ids if items[i]["verifier"]["accepted"]]
    sup = [i for i in ids if lab[i] == "supported"]
    tp = sum(lab[i] == "supported" for i in acc)
    out = {"labelled": len(ids), "of_items": len(items), "label_counts": dict(Counter(lab[i] for i in ids)),
           "verifier_accepts": len(acc), "precision_strict": round(tp / len(acc), 3) if acc else None,
           "precision_lenient(partially counts)": round(sum(lab[i] != "not_supported" for i in acc) / len(acc), 3) if acc else None,
           "recall_in_sample": round(tp / len(sup), 3) if sup else None, "by_stratum": {}}
    for st in ["accepted", "rejected_hardest", "rejected_numeric"]:
        part = [i for i in ids if items[i]["verifier"]["stratum"] == st]
        out["by_stratum"][st] = {"n": len(part), **Counter(lab[i] for i in part)}
    return out

h_meta, h = load(sys.argv[1])
res = {"labeller": h_meta.get("labeller"), "labeller_type": h_meta.get("labeller_type"), **score(h)}
if len(sys.argv) > 2:
    a_meta, a = load(sys.argv[2])
    res["second_rater"] = {"labeller": a_meta.get("labeller"), "labeller_type": a_meta.get("labeller_type"), **score(a)}
    res["agreement"] = kappa(h, a)
print(json.dumps(res, indent=1))
(ROOT / "verifier_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
