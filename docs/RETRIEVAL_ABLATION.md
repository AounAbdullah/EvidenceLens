# Controlled retrieval experiment: BM25 vs dense vs hybrid

Script: `analysis/retrieval_ablation/run_ablation.py`. Results: `analysis/retrieval_ablation/results.json` (per question, per mode, per k). Run on CPU, 2026-12-14.

## Setup
The corpus (1,072 chunks, sha256 900621c2…), the queries (question text with no paper filter, as in the frozen pipeline) and the candidate depth (30 per branch) are the same in every condition. The only change is the ranking:
- **BM25**: k1 1.5, b 0.75.
- **Dense**: BGE-small-en-v1.5 with exact FAISS inner product.
- **Hybrid**: reciprocal rank fusion of both rankings, k = 60.

The hybrid design was fixed before this experiment. Nothing was tuned on the test split. The 35 answerable questions are scored (8 dev, 27 test). The 5 unanswerable questions are evaluated later, end to end.

## Metrics and denominators
Each metric is averaged over answerable questions:
- **Recall@k**: gold chunks in the top k, divided by all gold chunks.
- **Hit@k**: whether any gold chunk is in the top k.
- **MRR@k**: one divided by the rank of the first gold chunk.

The gold lists are student-reviewed but **not exhaustive**. Another chunk that also supports the answer counts as a miss, so these numbers are lower bounds on useful retrieval.

## Results (test, n = 27)
| Retriever | R@1 | R@5 | R@6 | R@10 | MRR@6 | Hit@6 |
|---|---|---|---|---|---|---|
| BM25 | 0.185 | 0.420 | **0.457** | 0.580 | **0.339** | 0.593 |
| Dense | 0.012 | 0.247 | 0.364 | 0.451 | 0.168 | 0.518 |
| Hybrid | 0.130 | 0.358 | 0.432 | **0.617** | 0.318 | 0.593 |

Hybrid R@6 = 0.432 and MRR@6 = 0.318 equal the frozen baseline's saved values (0.4321 / 0.3179). This confirms that the experiment reproduces the retriever used in the frozen run.

Paired bootstrap on test (10,000 resamples, 95% CI):
- Hybrid minus dense, MRR@6: **+0.150 [+0.028, +0.280]** (11 wins, 4 losses, 12 ties).
- Hybrid minus dense, R@6: +0.068 [−0.093, +0.228].
- Hybrid minus BM25, MRR@6: −0.021 [−0.138, +0.080].
- Hybrid minus BM25, R@6: −0.025 [−0.179, +0.123].

Dev (n = 8): dense has the best MRR@6 (0.567). Hybrid scores 0.521 and BM25 0.348.

## Interpretation
- Hybrid is clearly better than dense-only on the test questions, where many use exact model and dataset names that BM25 matches well.
- Hybrid is **not** measurably better than BM25-only on test. On dev, dense beats both. With 8 and 27 questions, neither ordering is reliable.
- The defensible claim is robustness: across both splits, hybrid is never the worst retriever, while each single retriever fails badly on one split. It also has the best R@10 on test. This experiment does not support the claim that "hybrid always improves retrieval".
- Limitations: small n, incomplete gold labels, a single embedding model, and the corpus extraction noise documented in `HYBRID_GUIDE.md`.
