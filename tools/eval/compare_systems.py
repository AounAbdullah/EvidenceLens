"""Paired comparison of two pipeline runs on the same questions (e.g. base vs adapter on the 30 test questions).

  python tools/eval/compare_systems.py --a RUNS/test_base_float16 --b RUNS/test_adapter_float16 --split test \
         --names base adapter --out analysis/final_comparison [--judgments analysis/final_comparison/judgments_unblinded.json]

Mechanical metrics (computed here, deterministic):
  status counts; answered rate on answerable questions; false withholding (answerable but withheld);
  correct withholding on unanswerable questions; attempt-1 format compliance (mechanical rules of the system prompt);
  automatic support acceptance; attempts used; citation integrity (every cited span is an exact substring of its
  corpus chunk at the stored offsets); retrieval Recall@6 / MRR@6 over answerable questions with gold chunks
  (identical for both systems by design: a sanity check); generation time and output tokens.
Judged metrics (need a judgments file; see make_blind_review.py), per answerable question / per released claim:
  correctness 1 / 0.5 / 0 (withholding an answerable question = 0); strict citation-set precision = released claims
  whose cited spans fully support them / released claims; partial-credit faithfulness (1 / 0.5 / 0 per claim).
"""
from __future__ import annotations

import argparse, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase3_peft"))
from eval_validation import format_ok  # noqa: E402

REFUSAL_STRINGS = ("INSUFFICIENT_EVIDENCE",)


def load_run(d: Path, ids):
    out = {}
    for q in ids:
        f = d / f"{q}.json"
        if not f.exists():
            raise SystemExit(f"missing {f}: run incomplete")
        out[q] = json.load(open(f, encoding="utf-8"))
    return out


def corpus():
    m = {}
    for line in open(ROOT / "data/processed_v2/chunks.jsonl", encoding="utf-8"):
        c = json.loads(line); m[c["chunk_id"]] = c["text"]
    return m


def mechanical(run, qs, chunks):
    st = Counter(r["status"] for r in run.values())
    ans = [q for q in qs if q["answerable"] == "yes"]; un = [q for q in qs if q["answerable"] != "yes"]
    a1 = [a for r in run.values() for a in r["attempts"] if a["attempt"] == 1]
    fmt = [format_ok(a["raw_generation"]) for a in a1]
    integrity_fail, n_cited = [], 0
    for qid, r in run.items():
        units = {u["evidence_id"]: u for u in r["candidate_units"] + r["selected_units"]}
        for c in r.get("claims", []):
            for e in c["evidence_ids"]:
                n_cited += 1; u = units.get(e)
                if not u or chunks.get(u["chunk_id"], "")[u["start_char"]:u["end_char"]] != u["text"]:
                    integrity_fail.append((qid, e))
    rec, mrr = [], []
    for q in ans:
        gold = set(g for g in q["gold_chunk_ids"].split(",") if g)
        top = []
        for ent in run[q["id"]]["retrieval"]:
            for c in ent["candidates"]:
                if c["chunk_id"] not in top:
                    top.append(c["chunk_id"])
        # frozen definition: first 6 candidates of the (single) retrieval list
        top6 = [c["chunk_id"] for c in run[q["id"]]["retrieval"][0]["candidates"][:6]]
        rec.append(len(set(top6) & gold) / len(gold))
        mrr.append(next((1 / i for i, x in enumerate(top6, 1) if x in gold), 0.0))
    gens = [a["generation_seconds"] for r in run.values() for a in r["attempts"]]
    toks = [a["output_tokens"] for r in run.values() for a in r["attempts"]]
    return {
        "status_counts": dict(st),
        "answerable_n": len(ans), "unanswerable_n": len(un),
        "answered_on_answerable": sum(run[q["id"]]["status"] == "answered" for q in ans),
        "false_withholding": sum(run[q["id"]]["status"] != "answered" for q in ans),
        "correct_withholding_on_unanswerable": sum(run[q["id"]]["status"] != "answered" for q in un),
        "attempt1_n": len(a1), "attempt1_format_ok": sum(f["ok"] for f in fmt),
        "attempt1_refusal_token": sum(f["kind"] == "refusal" for f in fmt),
        "attempt1_format_problems": dict(Counter(p for f in fmt for p in f.get("problems", []))),
        "questions_needing_retry": sum(any(a["attempt"] == 2 for a in r["attempts"]) for r in run.values()),
        "released_claims": sum(len(r.get("claims", [])) for r in run.values() if r["status"] == "answered"),
        "cited_spans": n_cited, "citation_integrity_failures": integrity_fail,
        "recall_at6": sum(rec) / len(rec) if rec else None, "mrr_at6": sum(mrr) / len(mrr) if mrr else None,
        "mean_generation_seconds_per_attempt": sum(gens) / len(gens) if gens else None,
        "mean_output_tokens_per_attempt": sum(toks) / len(toks) if toks else None,
    }


def judged(judg, name, qs):
    """judg[name][qid] = {"correctness": 1|0.5|0|null, "claim_support": [1,0.5,0...], "refusal_ok": bool|null}"""
    j = judg.get(name, {})
    ans = [q["id"] for q in qs if q["answerable"] == "yes"]
    corr = [j[q]["correctness"] for q in ans if q in j and j[q].get("correctness") is not None]
    sup = [s for q in j for s in (j[q].get("claim_support") or [])]
    return {"judged_answerable": len(corr), "strict_correct": sum(c == 1 for c in corr),
            "partial_credit_mean": sum(corr) / len(corr) if corr else None,
            "released_claims_judged": len(sup), "strict_citation_set_precision": sum(s == 1 for s in sup) / len(sup) if sup else None,
            "partial_credit_faithfulness": sum(sup) / len(sup) if sup else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["base", "adapter"])
    ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True)
    ap.add_argument("--judgments")
    a = ap.parse_args()
    qs = [q for q in json.load(open(ROOT / "evaluation/reviewed_questions_final.json", encoding="utf-8")) if q["split"] == a.split]
    ids = [q["id"] for q in qs]
    runs = {a.names[0]: load_run(Path(a.a), ids), a.names[1]: load_run(Path(a.b), ids)}
    ch = corpus()
    res = {"split": a.split, "n_questions": len(ids), "systems": {n: {"dir": d, "mechanical": mechanical(runs[n], qs, ch)}
                                                                 for n, d in zip(a.names, [a.a, a.b])}}
    na, nb = a.names
    per_q = []
    for q in qs:
        ra, rb = runs[na][q["id"]], runs[nb][q["id"]]
        same_ret = [c["chunk_id"] for e in ra["retrieval"] for c in e["candidates"]] == [c["chunk_id"] for e in rb["retrieval"] for c in e["candidates"]]
        per_q.append({"id": q["id"], "kind": q["kind"], "answerable": q["answerable"], "retrieval_identical": same_ret,
                      f"{na}_status": ra["status"], f"{nb}_status": rb["status"], f"{na}_answer": ra["answer"], f"{nb}_answer": rb["answer"]})
    res["retrieval_identical_all"] = all(r["retrieval_identical"] for r in per_q)
    trans = Counter((r[f"{na}_status"], r[f"{nb}_status"]) for r in per_q)
    res["status_transitions"] = {f"{x} -> {y}": n for (x, y), n in trans.items()}
    if a.judgments:
        judg = json.load(open(a.judgments, encoding="utf-8"))
        res["judgment_source"] = judg.get("_meta", {})
        for n in a.names:
            res["systems"][n]["judged"] = judged(judg, n, qs)
        diffs = []
        for q in qs:
            if q["answerable"] != "yes":
                continue
            x, y = judg[na].get(q["id"], {}).get("correctness"), judg[nb].get(q["id"], {}).get("correctness")
            if x is not None and y is not None:
                diffs.append((q["id"], x, y))
        res["paired_correctness"] = {"improved": [d[0] for d in diffs if d[2] > d[1]], "regressed": [d[0] for d in diffs if d[2] < d[1]],
                                     "unchanged": sum(d[2] == d[1] for d in diffs)}
    res["per_question"] = per_q
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
