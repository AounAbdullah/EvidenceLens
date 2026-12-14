# Model selection: Qwen2.5-1.5B vs Qwen2.5-3B vs Qwen3-4B-Instruct-2507

All quality judgments below are **AI-assisted (AI assessor), not human review**. They use the same rubric as `frozen/baseline_assessment/BASELINE_ASSESSMENT.md`. Numbers come from `analysis/model_selection/analyze.py`. That script computes the mechanical metrics from `frozen/model_selection/` and reads the hand-written judgments from `judgments_ai_assisted.json`. Outputs are in `model_selection_judgments.csv` and `summary.json`.

## Setup
- The 10 dev questions are Q05, Q06, Q08, Q12, Q15, Q20, Q31, Q34, Q36 and Q37. Eight are answerable and two are not.
- Pipeline `baseline_v4`, run on a Tesla T4 with greedy decoding and max 180 new tokens. NLI checker `nli-deberta-v3-base` (threshold 0.8), max 2 attempts per paper slot.
- The script checked that all three runs share the same prompt hash, corpus hash, retrieval candidates and selected evidence spans for every question. Only the generator differs.
- Rubric:
  - Correctness is scored 1 / 0.5 / 0. Withholding an answerable question scores 0.
  - Each released claim is scored 1 / 0.5 / 0 for support by its cited exact spans.
  - Refusals on unanswerable questions are scored separately.
  - "Raw" means the attempt-1 generations, read together, whether or not the checker released them.

## Results (8 answerable, 2 unanswerable)

| | Qwen2.5-1.5B | **Qwen2.5-3B** | Qwen3-4B-2507 |
|---|---|---|---|
| Pipeline status (answered / withheld / retrieval refusal) | 7 / 2 / 1 | 7 / 2 / 1 | 7 / 2 / 1 |
| Released correctness, sum /8 (fully correct) | 5.0 (3) | 4.5 (3) | 5.5 (4) |
| Raw attempt-1 correctness, sum /8 | 4.5 | 5.0 | 5.0 |
| Released claims fully supported by cited spans (partial-credit mean) | 6/9 (0.67) | **7/7 (1.00)** | 4/7 (0.71) |
| Released answers with a material error | 3 | 1 | 1 |
| Unanswerable correctly withheld | 2/2 | 2/2 | 2/2 |
| Abstention-token format failures / multi-sentence attempts | 1 / 3 | 2 / 0 | 0 / 0 |
| Generation calls (attempt-2 retries) | 16 (4) | 15 (3) | 14 (2) |
| Mean generation time per question (s) | 2.40* | 1.76 | 2.75 |
| Decode speed, tok/s (excluding first call) | 27.5 | 19.9 | 15.7 |
| Mean released answer length (words) | 28.6 | 21.6 | 24.4 |
| Est. fp16 weights (params × 2 B), **estimate** | ~3.0 GB | ~6.2 GB | ~8.0 GB |
| QLoRA (NF4) on a 16 GB T4 | fits easily | fits with headroom | likely fits, least headroom; untested |

\*The 1.5B figure includes a 5.8 s warm-up on its first call. No run hit the token cap or put citation IDs in its text. **No GPU memory was measured in these runs**, so the memory rows are parameter-count estimates only.

## Examples where the models differ
- **Q05 (LiLT cross-lingual transfer).**
  - 4B released a correct answer: "decoupling layout and text … re-coupling them for fine-tuning … without requiring multilingual pre-training data".
  - 3B's P005 attempt ("decouples the text and layout … re-couples them for fine-tuning") was partly right but was NLI-rejected twice. The pipeline then released a faithful claim about the wrong model: "LayoutXLM captures common layout invariance…" (score 0). This is a checker/assembly failure, not only a generation failure.
  - 1.5B attributed LayoutXLM's FUNSD zero-shot result to LiLT.
- **Q12 (Nougat output).** 1.5B and 3B correctly said "formatted markup text". 4B said "markup language similar to PMC or arXiv files" and cited P012_E03, which describes GROBID's output. Its support score is 0.
- **Q31 (Nougat vs DePlot).** Retrieval returned no Nougat spans, so abstaining was right. 3B and 4B abstained (3B's first token was malformed: `INSUFFICIENT_Evidence`). 1.5B made up an answer: "Nougat's output represents a simple addition operation (indonesia + ireland)". The checker caught it.
- **Q34 (LiLT vs LayoutXLM).** 4B gave the clearest contrast of approaches: monolingual 11M vs multilingual pre-training (score 1, with partial span support). 3B framed it as an F1 result (0.5). 1.5B added an unsupported second claim: "Both … use multimodal pre-training".

## Decision
**The evidence does not show that 3B is the most accurate model.** On released correctness, 4B scores 5.5, 1.5B 5.0 and 3B 4.5. On raw generations, 3B and 4B tie at 5.0. These gaps amount to about one question on n=8 and depend on two judgment calls (Q05, Q34), so they are not meaningful. Qwen2.5-3B is a defensible choice for fine-tuning on other grounds:
1. **Faithfulness.** All 7 of 3B's released claims are fully supported by their cited spans. 4B has 4/7, including one misattribution, and 1.5B has 6/9 with three material errors and one fabrication. For a grounded-QA project this is the property that matters most, and fine-tuning should build on it.
2. **Speed.** 3B decodes about 27% faster than 4B (19.9 vs 15.7 tok/s) and takes about 36% less generation time per question. This matters for QLoRA training and repeated evaluation on a T4.
3. **Fit on the T4.** The estimated 6.2 GB of fp16 weights leaves headroom on 16 GB for the paired FP16 base-model evaluation and for longer evidence-heavy training sequences. 4B (~8 GB) would probably also fit, so memory alone does not exclude it.
4. **What fine-tuning can fix.** 3B's weaknesses are format slips (2 non-exact abstention tokens) and incomplete answers. Fine-tuning can plausibly fix these. 1.5B's fabrication and misattribution are harder to train out.

Qwen3-4B-Instruct-2507 belongs to a newer model family, and its better format compliance and Q05/Q34 answers suggest it may be a stronger base. This study cannot confirm or rule that out. It is the natural alternative if time allows.

## Limitations
- n = 10, with 8 answerable. One question changes any score by 12.5 points. No significance testing is possible.
- The dev questions were also used to make this choice, so these scores are optimistic and must not be reported as test performance.
- "Answered 7/10" is a pipeline status that is identical for all three models. It is not accuracy.
- Judgments are AI-assisted and were made by a single AI assessor without blinding. They are not human-verified. `review.csv` was never filled in.
- Retrieval limits the possible scores. Q06 and Q20 can score at most about 0.5, and Q31 has no usable evidence. Q36 was refused by the retrieval threshold, so no model was tested on it.
- No memory or peak-VRAM measurements were saved. The QLoRA fit estimates assume NF4 weights and need to be checked on the T4.
