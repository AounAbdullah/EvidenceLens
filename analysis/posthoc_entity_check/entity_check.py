"""POST-HOC guardrail analysis, designed AFTER seeing test failure Q39. Not part of the evaluated system.

Idea ("out-of-corpus name check"): if the question names a specific thing (a benchmark, dataset or model
name) that occurs nowhere in the indexed corpus, the system cannot have evidence about it and should
answer INSUFFICIENT_EVIDENCE before generation.

Name extraction (deliberately simple, no model):
- tokens (letters/digits, joined by - _ .) that contain a digit, an inner capital letter (CamelCase,
  e.g. DocFormer), or are all-caps with length >= 2 (e.g. FUNSD).
- Plain capitalised words (e.g. "Dessurt") are not extracted, so the check can miss names; it never
  blocks on them.
Matching: lower-case, drop non-alphanumerics, substring search in the whole normalised corpus
(data/processed_v2/chunks.jsonl, 1,072 eligible + other chunks).

Applied to the saved outputs only (no model calls):
  python analysis/posthoc_entity_check/entity_check.py  -> prints and writes results.json
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
corpus = norm(" ".join(json.loads(l)["text"] for l in open(ROOT / "data/processed_v2/chunks.jsonl", encoding="utf-8")))
TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")


def names(q):
    out = []
    for t in TOKEN.findall(q):
        if any(c.isdigit() for c in t) or any(c.isupper() for c in t[1:]) or (t.isupper() and len(t) >= 2):
            out.append(t)
    return out


def check(question):
    ns = names(question)
    missing = [n for n in ns if norm(n) not in corpus]
    return {"names": ns, "missing_from_corpus": missing, "block": bool(missing)}


qs = json.load(open(ROOT / "evaluation/reviewed_questions_final.json", encoding="utf-8"))
runs = {"frozen": ROOT / "frozen/baseline_3b", "base": ROOT / "results/rag_runs/test_base_float16",
        "adapter": ROOT / "results/rag_runs/test_adapter_float16"}
rows, effect = [], {k: {"blocked_wrong_release": [], "blocked_correct_answer_or_release": [], "unchanged": 0} for k in runs}
for q in qs:
    c = check(q["question"])
    rows.append({"id": q["id"], "split": q["split"], "answerable": q["answerable"], **c})
    if q["split"] != "test":
        continue
    for name, d in runs.items():
        st = json.load(open(d / f"{q['id']}.json", encoding="utf-8"))["status"]
        if c["block"] and st == "answered":
            (effect[name]["blocked_wrong_release"] if q["answerable"] != "yes" else effect[name]["blocked_correct_answer_or_release"]).append(q["id"])
        else:
            effect[name]["unchanged"] += 1
summary = {
    "questions": len(rows),
    "unanswerable_blocked": [r["id"] for r in rows if r["answerable"] != "yes" and r["block"]],
    "unanswerable_not_blocked": [r["id"] for r in rows if r["answerable"] != "yes" and not r["block"]],
    "answerable_false_blocks": [r["id"] for r in rows if r["answerable"] == "yes" and r["block"]],
    "answerable_n": sum(r["answerable"] == "yes" for r in rows),
    "effect_on_saved_test_runs": effect,
}
print(json.dumps(summary, indent=1))
for r in rows:
    if r["answerable"] != "yes" or r["block"]:
        print(r["id"], r["answerable"], r["names"], "missing:", r["missing_from_corpus"])
json.dump({"summary": summary, "rows": rows}, open(Path(__file__).with_name("results.json"), "w", encoding="utf-8"), indent=1)
