"""Compare a new pipeline run with frozen outputs: are attempt-1 generations identical (greedy, same prompt)?

  python tools/eval/repro_check.py NEW_RUN_DIR frozen/model_selection/Qwen__Qwen2.5-3B-Instruct
Attempt-1 prompts are verified byte-identical, so a mismatch means a numeric difference (dtype, kernels, library version).
Attempt-2 prompts are reconstructed, so later attempts and final statuses may legitimately differ.
"""
import json, sys
from pathlib import Path

new, old = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(old.glob("Q*.json")):
    g = new / f.name
    if not g.exists():
        continue
    a, b = json.load(open(f, encoding="utf-8")), json.load(open(g, encoding="utf-8"))
    a1 = {x["paper_id"]: x for x in a["attempts"] if x["attempt"] == 1}
    b1 = {x["paper_id"]: x for x in b["attempts"] if x["attempt"] == 1}
    for pid in a1:
        rows.append({"q": f.stem, "paper": pid, "prompt_same": a1[pid]["prompt_sha256"] == b1.get(pid, {}).get("prompt_sha256"),
                     "gen_same": a1[pid]["raw_generation"].strip() == b1.get(pid, {}).get("raw_generation", "").strip(),
                     "frozen": a1[pid]["raw_generation"][:100], "new": b1.get(pid, {}).get("raw_generation", "")[:100]})
    rows.append({"q": f.stem, "status_frozen": a["status"], "status_new": b["status"]})
att = [r for r in rows if "gen_same" in r]; st = [r for r in rows if "status_new" in r]
summary = {"attempt1_compared": len(att), "attempt1_prompt_identical": sum(r["prompt_same"] for r in att),
           "attempt1_generation_identical": sum(r["gen_same"] for r in att),
           "final_status_identical": sum(r["status_frozen"] == r["status_new"] for r in st), "questions": len(st)}
print(json.dumps(summary, indent=1))
for r in att:
    if not r["gen_same"]:
        print(f"DIFF {r['q']} {r['paper']}\n  frozen: {r['frozen']}\n  new:    {r['new']}")
if "frozen" not in new.resolve().parts:  # never write into frozen outputs
    (new / "repro_check.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
