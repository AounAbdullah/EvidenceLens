# Final test comparison: base Qwen2.5-3B vs QLoRA adapter inside the RAG pipeline

**Setup**
- Systems: base Qwen2.5-3B vs the same model with the QLoRA adapter, both running inside the full RAG pipeline (baseline_v4 reconstruction).
- Runs: one run per system on the 30 reserved test questions, on a Colab T4 in fp16 with greedy decoding.
- Adapter: `qlora_v2_r16/adapter_best`, sha256 `e2c77769…`.
- Controls: retrieval, evidence spans, prompts and the NLI support checker are identical; only the generator differs. `retrieval_identical_all` is true.
- Raw outputs: `results/rag_runs/`.
- Comparison files: `compare_base_vs_adapter.json` (mechanical), `compare_base_vs_adapter_judged.json` (with judgments) and `compare_frozen_vs_base_repro.json`.
- No setting was chosen using these results.

## Reproduction of the frozen baseline
- First attempts: the base run reproduces the saved frozen baseline's prompts and generations exactly, 47/47 on test and 12/12 on dev.
- Final statuses: 28/30 on test match. Q16 and Q33 were answered in the frozen run but withheld here. Both differences come from the second (retry) attempt, whose prompt wording had to be reconstructed because the original code is unavailable. Base and adapter use the same reconstructed retry, so the comparison between them is controlled.
- Frozen run for reference: 25 answered and 5 withheld, with false withholding 2/27.

## Mechanical metrics (no judgment involved)

| Metric | Base | Adapter |
|---|---|---|
| Answered answerable questions | 23/27 | 22/27 |
| Unanswerable questions correctly withheld | 3/3 | 2/3 (Q39 answered) |
| First-attempt format compliance | 46/47 | 47/47 |
| First-attempt `INSUFFICIENT_EVIDENCE` outputs | 7/47 | 17/47 |
| Released claims / cited spans | 30 / 38 | 25 / 26 |
| Recall@6 / MRR@6 (identical retrieval) | 0.432 / 0.318 | 0.432 / 0.318 |
| Mean generation time per attempt | 1.35 s | 1.94 s |

Status transitions from base to adapter:
- 20 answered in both;
- 4 withheld in both;
- 3 answered by base but withheld by adapter (Q01, Q23, Q27);
- 3 withheld by base but answered by adapter (Q16, Q33, Q39).

First-attempt refusals, split by whether the paper is labelled relevant for the question (`analysis/final_comparison/refusal_by_paper.json`):

| Paper type | Base refusals | Adapter refusals |
|---|---|---|
| Labelled-relevant papers | 3/26 | 5/26 |
| Other papers | 2/15 | 7/15 |

The relevance labels may be incomplete.

## Judged metrics: AI-assisted, blind (not human)
- **Judge:** a separate Claude subagent that saw only `analysis/final_comparison/blind/blind_items.json`. In that file the systems are labelled X/Y in a seeded random order per question.
- **Rubric:** `docs/METRICS.md`.
- **Files:** judgments in `analysis/final_comparison/judgments_blind_ai.json`, unblinded with `tools/eval/unblind.py`.
- **Limitation:** this is one AI judge. There is no human judgment and no inter-rater agreement yet.

| Metric (27 answerable; claims as released) | Base | Adapter |
|---|---|---|
| Strict accuracy (score 1) | 10/27 (0.370) | 7/27 (0.259) |
| Partial-credit mean correctness | 0.556 | 0.481 |
| Score distribution 1 / 0.5 / 0 | 10 / 10 / 7 | 7 / 12 / 8 |
| Strict citation-set precision | 20/30 (0.667) | 22/25 (0.880) |
| Partial-credit faithfulness | 0.833 | 0.940 |

- **Paired correctness:** improved on 3 (Q02, Q13, Q16), regressed on 7 (Q01, Q09, Q10, Q17, Q19, Q23, Q27), unchanged on 17.
- **Mean paired difference (adapter − base):** −0.074, with a 95% paired-bootstrap interval of [−0.185, +0.037] (10,000 resamples, seed 2026). The interval includes 0, so with n = 27 the drop is **not statistically significant**. The adapter certainly did not improve correctness.

## Interpretation
1. **Validation and test disagree.**
   - On the in-distribution validation set, the adapter removed all false refusals (13/43 → 0/43).
   - In the real pipeline it refuses more on first attempts (7 → 17 of 47).
   - Most of the extra refusals fall on papers not labelled relevant, which is desirable. Some fall on relevant papers (Q23, all three papers), which costs answers.
   - The likely cause is a distribution shift. Real retrieved spans are noisier and less direct than the templated training contexts, and the adapter learned a stricter "answer only if directly stated" behaviour.
2. **Precision versus coverage.** The adapter's released claims are better supported (citation precision 0.88 vs 0.67) but there are fewer of them, and answers are terser (15.9 vs 24.5 output tokens per attempt). The judge often scored them 0.5 for missing a central detail.
3. **Q39 is a safety regression.** The question asks about a fictional benchmark.
   - The adapter released DocFormer's real FUNSD score instead.
   - The support checker accepted it because the claim is entailed by its span.
   - The checker tests support, not whether the claim answers the question.
   - The fix belongs in the pipeline: an answer-relevance or entity-match check, for example requiring the named benchmark to appear in the evidence.
4. **Overall:** this run is evidence that fine-tuning on this synthetic dataset did not improve end-to-end answer quality. It traded coverage for precision. The base model remains the better default for the demo, with the adapter shown as a comparison.

## Handbook Track-1 metrics (`analysis/final_comparison/extra_metrics.py` → `extra_metrics.json`)
Metrics are computed over the 27 answerable test questions. Definitions are in the script header.

| Metric | Frozen (reference) | Base | Adapter |
|---|---|---|---|
| ROUGE-L F1, answered questions only | 0.230 (n=25) | 0.233 (n=23) | 0.217 (n=22) |
| ROUGE-L F1, all 27 (withheld = 0) | 0.213 | 0.199 | 0.177 |
| ROUGE-1 F1, all 27 | 0.297 | 0.280 | 0.224 |
| Paper-level Recall@6 | 0.944 | 0.944 | 0.944 |
| Section-level Recall@6 | 0.568 | 0.568 | 0.568 |
| Chunk-level Recall@6 / MRR@6 | 0.432 / 0.318 | 0.432 / 0.318 | 0.432 / 0.318 |
| [PaperID] citation precision | 23/33 (0.697) | 22/30 (0.733) | 18/24 (0.750) |
| [PaperID, Sec] citation precision (lower bound) | 0.242 | 0.267 | 0.292 |
| Cross-paper conflation (answers citing a non-gold paper) | 8/25 | 6/23 | 5/22 |

- **Citation precision:** the [PaperID, Sec] value is a strict lower bound. Gold labels usually mark one or two chunks, and section labels are heuristic, so a correct citation from another section of the right paper counts as a miss.
- **Conflation:** base and adapter differ on Q23 and Q27 (base only) and Q33 (adapter only). Q02, Q13, Q22 and Q25 are shared.
- **Retrieval depth:** recall rises steadily with k, while MRR saturates early (`analysis/retrieval_ablation/results.json`, test, hybrid):

  | k | 1 | 3 | 5 | 6 | 10 | 30 |
  |---|---|---|---|---|---|---|
  | Recall@k | 0.130 | 0.265 | 0.358 | 0.432 | 0.617 | 0.858 |

  At k = 6, BM25 alone reaches 0.457 and dense alone 0.364.
