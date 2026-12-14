"""Controlled retrieval experiment: BM25-only vs dense-only (BGE-small + FAISS) vs hybrid (RRF).

Identical corpus (1,072 chunks), identical queries (question text, no paper filter, as in the frozen pipeline),
identical candidate depth (30 per branch). The hybrid design was fixed before this experiment; nothing here is
tuned on the test split. Dev and test are reported separately.

Metrics per answerable question (gold labels are student-reviewed but NOT exhaustive):
  recall@k      = |gold ∩ top-k| / |gold|                (chunk level)
  hit@k         = 1 if any gold chunk is in top-k
  mrr@k         = 1 / rank of the first gold chunk in top-k (0 if none)
  paper_hit@k   = fraction of the question's papers that have at least one chunk in top-k (robust to incomplete chunk labels)
Note: this is the plain RRF retriever in hybrid.py. The frozen baseline_v4 additionally applied a section boost (1.15)
and per-paper queries for comparisons, so its saved Recall@6 (43.2%) is not expected to equal this table.
"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase2_rag"))
from hybrid import HybridSearch  # noqa: E402

KS = [1, 3, 5, 6, 10, 30]
MODES = ["bm25", "dense", "hybrid"]


def metrics(pred, gold, papers, k):
    top = pred[:k]
    g = set(gold)
    rr = next((1 / r for r, x in enumerate(top, 1) if x in g), 0.0)
    return {"recall": len(set(top) & g) / len(g), "hit": float(bool(set(top) & g)), "mrr": rr,
            "paper_hit": sum(any(x.startswith(p + "_") for x in top) for p in papers) / len(papers)}


def bootstrap_diff(a, b, n=10000, seed=0):
    rnd = random.Random(seed); m = len(a); diffs = []
    for _ in range(n):
        idx = [rnd.randrange(m) for _ in range(m)]
        diffs.append(sum(a[i] - b[i] for i in idx) / m)
    diffs.sort()
    return {"mean_diff": sum(x - y for x, y in zip(a, b)) / m, "ci95": [diffs[int(0.025 * n)], diffs[int(0.975 * n)]],
            "wins": sum(x > y for x, y in zip(a, b)), "losses": sum(x < y for x, y in zip(a, b)), "ties": sum(x == y for x, y in zip(a, b))}


def main():
    eng = HybridSearch(str(ROOT)); eng.load()
    qs = [q for q in json.load(open(ROOT / "evaluation/reviewed_questions_final.json", encoding="utf-8")) if q["answerable"] == "yes"]
    rows = []
    for q in qs:
        gold = [g for g in q["gold_chunk_ids"].split(",") if g]
        for mode in MODES:
            pred = [h["chunk_id"] for h in eng.search(q["question"], mode=mode, k=30, candidate_k=30)]
            for k in KS:
                rows.append({"id": q["id"], "split": q["split"], "kind": q["kind"], "mode": mode, "k": k,
                             **metrics(pred, gold, q["paper_ids"], k)})
    out = {"corpus_sha256": eng.fingerprint, "n_answerable": {s: sum(q["split"] == s for q in qs) for s in ["dev", "test"]},
           "summary": {}, "paired_test_recall@6": {}, "per_question": rows}
    for split in ["dev", "test"]:
        for mode in MODES:
            for k in KS:
                part = [r for r in rows if r["split"] == split and r["mode"] == mode and r["k"] == k]
                out["summary"].setdefault(split, {}).setdefault(mode, {})[f"@{k}"] = {
                    m: round(sum(r[m] for r in part) / len(part), 4) for m in ["recall", "hit", "mrr", "paper_hit"]}
    get = lambda mode, split="test", k=6, m="recall": [r[m] for r in rows if r["mode"] == mode and r["split"] == split and r["k"] == k]
    out["paired_test_recall@6"] = {"hybrid_minus_dense": bootstrap_diff(get("hybrid"), get("dense")),
                                   "hybrid_minus_bm25": bootstrap_diff(get("hybrid"), get("bm25"))}
    out["paired_test_mrr@6"] = {"hybrid_minus_dense": bootstrap_diff(get("hybrid", m="mrr"), get("dense", m="mrr")),
                                "hybrid_minus_bm25": bootstrap_diff(get("hybrid", m="mrr"), get("bm25", m="mrr"))}
    Path(ROOT / "analysis/retrieval_ablation/results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for split in ["dev", "test"]:
        print(f"\n== {split} (n={out['n_answerable'][split]} answerable)")
        print("mode    " + "  ".join(f"R@{k:<2} MRR@{k:<2} Hit@{k:<2}" for k in [1, 5, 6, 10]))
        for mode in MODES:
            s = out["summary"][split][mode]
            print(f"{mode:7} " + "  ".join(f"{s[f'@{k}']['recall']:.3f} {s[f'@{k}']['mrr']:.3f}  {s[f'@{k}']['hit']:.3f}  " for k in [1, 5, 6, 10]))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("paired")}, indent=1))


if __name__ == "__main__":
    main()
