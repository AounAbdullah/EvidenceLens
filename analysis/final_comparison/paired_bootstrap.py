"""Paired bootstrap of adapter - base partial-credit correctness over the 27 answerable test questions.
  python analysis/final_comparison/paired_bootstrap.py [judgments_unblinded.json]"""
import json, random, sys
from pathlib import Path
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("judgments_unblinded_ai.json")
U = json.load(open(p, encoding="utf-8"))
qs = sorted(q for q in U["base"] if U["base"][q]["correctness"] is not None)
diff = [U["adapter"][q]["correctness"] - U["base"][q]["correctness"] for q in qs]
rng = random.Random(2026)
bs = sorted(sum(rng.choice(diff) for _ in diff) / len(diff) for _ in range(10000))
res = {"n": len(diff), "mean_diff": sum(diff) / len(diff), "ci95": [bs[250], bs[9750]], "resamples": 10000, "seed": 2026,
       "source": str(p.name), "judge_type": U.get("_meta", {}).get("judge_type")}
print(json.dumps(res, indent=1))
json.dump(res, open(Path(__file__).with_name("paired_bootstrap.json"), "w"), indent=1)
