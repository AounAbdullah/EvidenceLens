"""Pre-recording check for the live demo (Colab GPU).

Loads exactly what the live tab uses (app.LiveModels: base fp16 + unmerged LoRA adapter, CPU retrieval, GPU NLI).
It then answers a few test questions with both systems and compares each live result with the saved final test
run for the same system.
- If the status and answer match, the live demo is the same system that was evaluated.
- Base answers come from the adapter-loaded model with the adapter disabled, so a match also confirms that
  disabling the adapter gives the base model.

    python tools/demo/live_selfcheck.py --adapter PATH [--questions Q16 Q39 Q40]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
import app as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--questions", nargs="*", default=["Q16", "Q39", "Q40"])
args = ap.parse_args()

models = A.LiveModels(args.adapter, "float16")
t0 = time.time(); models.load(); print(f"models loaded in {time.time() - t0:.0f} s")
saved = {"base": ROOT / "results/rag_runs/test_base_float16", "adapter": ROOT / "results/rag_runs/test_adapter_float16"}
ok_all = True
for qid in args.questions:
    q = A.QUESTIONS[qid]["question"]
    for system in ["base", "adapter"]:
        t = time.time()
        live = models.run(q, None, system)
        ref = json.load(open(saved[system] / f"{qid}.json", encoding="utf-8"))
        same = live["status"] == ref["status"] and (live.get("answer") or "") == (ref.get("answer") or "")
        ok_all &= same
        print(f"{qid} {system:7s} {'MATCH' if same else 'DIFFERENT'} ({time.time() - t:.1f} s) | live: {live['status']} | "
              f"{(live.get('answer') or '')[:90]}")
        if not same:
            print(f"   saved: {ref['status']} | {(ref.get('answer') or '')[:90]}")
print("ALL MATCH: the live demo reproduces the evaluated runs." if ok_all else
      "Some answers differ from the saved runs: tell Claude before recording (the demo still works).")
