# Evaluation metrics: definitions and denominators

All final numbers come from scripts and saved outputs. Code: `tools/eval/compare_systems.py`, `phase3_peft/eval_validation.py`, `analysis/retrieval_ablation/run_ablation.py`, `analysis/verifier_eval/score.py`.

## Test set
There are 30 reserved test questions: 27 answerable (24 single-paper, 3 comparison) and 3 unanswerable. A separate set of 10 dev questions is used for checks and decisions. The test set is run **once per system** (`rag_eval.py --final-test` refuses a second run into the same folder).

## Retrieval (identical for base and adapter by construction)
- **Recall@6**: gold chunks among the first 6 hybrid candidates ÷ all gold chunks. Averaged over 27 answerable questions.
- **MRR@6**: 1 ÷ rank of the first gold chunk within the top 6 (0 if none). Averaged over the same 27.
- Gold lists are student-reviewed but **not exhaustive**. A different chunk that also supports the answer counts as a miss, so these are lower bounds. **Paper-hit@k** is also reported in the ablation because it is robust to incomplete chunk labels.

## Answer behaviour (mechanical, from pipeline status)
- **Answered rate**: answerable questions with status `answered` ÷ 27.
- **False withholding**: answerable questions withheld ÷ 27.
- **Correct withholding**: unanswerable questions not answered ÷ 3. This counts only whether an answer was withheld. With n = 3 it is reported as a count, not a rate.
- **Status transitions**: per-question pairs such as answered → support_check_failed, between base and adapter.

## Format compliance (mechanical)
Each first-attempt raw generation is checked against the system prompt's rules. It passes if it is exactly `INSUFFICIENT_EVIDENCE`, or if it is a single sentence of at most 60 words with no citations, IDs, lists, JSON or line breaks.
- Denominator: first attempts, one per (question, paper) slot.
- The sentence counter is heuristic: abbreviations such as "et al." can trigger it.
- These rules do not judge factual quality.

## Judged quality (rubric from the baseline assessment; blind A/B)
- **Correctness**, per answerable question: 1 = directly and substantially correct with no material false addition; 0.5 = useful but a central detail is missing; 0 = wrong entity or mechanism, material misattribution, or withheld.
  - Reported as **strict accuracy** (score of 1 ÷ 27) and as the **partial-credit mean**.
- **Strict citation-set precision**: released claims whose cited exact spans fully establish the claim ÷ released claims. The unit is one claim with its cited span bundle, not individual citation links.
- **Faithfulness (partial credit)**: mean of 1 / 0.5 / 0 support scores over released claims. This overlaps with citation precision and is not an independent metric.
- **Correctness differs from faithfulness**: a claim can be fully supported by a passage from the wrong paper and still be incorrect (see baseline Q02).
- **Paired change**: lists of questions that improved, regressed or stayed the same, rather than only means.
- Judges are recorded by type. AI-assisted judgments are labelled as such. Human judgments come only from the exported human page.

## Automatic support checks are not proof of correctness
The pipeline accepts a claim when an NLI cross-encoder scores entailment ≥ 0.8 against its cited span(s), and every number in the claim appears in the evidence. Acceptance is therefore an automatic signal. The verifier is evaluated separately against human labels (`analysis/verifier_eval/`), reporting precision of acceptances and recall within that sample.

## Validation set (training decisions only)
65 held-out conversations from papers P005, P012 and P020, each generated with the base model and with the adapter under the same NF4 base:
- **Refusal recall**: gold refusals refused ÷ gold refusals.
- **Refusal precision**: correct refusals ÷ all refusals.
- **False-refusal rate**: answerable rows refused ÷ answerable rows.
- **Token-F1** against the target: lexical overlap only, not correctness.
- **Format compliance**.

## Section labels
Section names are extracted heuristically and are unverified, and some are visibly wrong (for example an affiliation line or a journal header). No section-accuracy metric is claimed, and the demo marks section labels as unverified.
