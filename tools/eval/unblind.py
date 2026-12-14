"""Map blind X/Y judgments to system names: python tools/eval/unblind.py judgments_blind.json BLIND_KEY.json OUT.json"""
import json, sys
j, key = json.load(open(sys.argv[1], encoding="utf-8")), json.load(open(sys.argv[2], encoding="utf-8"))
out = {"_meta": j.get("_meta", {})}
for qid, xy in j["judgments"].items():
    for slot, v in xy.items():
        sysname = key[qid][slot]
        cs = [c for c in (v.get("claim_support") or []) if c is not None]
        out.setdefault(sysname, {})[qid] = {"correctness": v.get("correctness"), "refusal_ok": v.get("refusal_ok"), "claim_support": cs}
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
print("systems:", [k for k in out if k != "_meta"], "questions:", len(j["judgments"]))
