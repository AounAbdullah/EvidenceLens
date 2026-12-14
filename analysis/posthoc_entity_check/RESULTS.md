# Post-hoc analysis: out-of-corpus name check

**Status: post-hoc.** This check was designed after test question Q39 failed. It is not part of the evaluated system, and the main test results (`results/rag_test/RESULTS.md`) are unchanged. It was applied to saved outputs only; no model was rerun.

## The failure it targets
Q39 asks for DocFormer's score on the fictional benchmark "NebulaForms-2040". The adapter released DocFormer's real FUNSD score (83.34%).

The NLI support checker accepted this because the claim is entailed by its cited span. The checker tests whether the cited evidence supports the claim. It does not test whether the claim answers the question, so a true but irrelevant claim passes.

## The rule
1. Extract the specific names in the question. These are tokens that contain a digit or an inner capital letter (CamelCase), or are all-caps with at least two characters, for example `NebulaForms-2040`, `DocFormer`, `FUNSD`.
2. Normalise each name: lower-case it and drop non-alphanumerics.
3. If any name does not occur anywhere in the indexed corpus, return `INSUFFICIENT_EVIDENCE` before retrieval and generation.

No model is involved. Plain capitalised words such as "Dessurt" are not extracted, so the rule can miss names, but it never blocks on them. Script: `entity_check.py`; output: `results.json`.

## Results

| Set | Result |
|---|---|
| Unanswerable eval questions that name a fictional thing (Q37 dev, Q39 test) | 2/2 blocked |
| Unanswerable eval questions with no specific name (Q36, Q38, Q40) | 0/3 blocked; out of scope for this rule, and already withheld by the pipeline |
| Answerable eval questions (35; 32 contain at least one name) | 0 blocked |
| Answerable instruction-data questions with at least one name (train 374, validation 29) | 0 blocked |

Effect on the saved test runs:
- **Adapter:** Q39 changes from a wrong release to correctly withheld. Nothing else changes, so correct withholding on unanswerable questions would rise from 2/3 to 3/3.
- **Base and frozen baseline:** no change.

## Limits (be explicit in the report and viva)
- The test of false blocks is weak. The instruction questions were generated from the corpus, so their names occur in it by construction. Real user questions with typos, aliases ("LayoutLM v3" vs "LayoutLMv3" is handled by normalisation, but "LLMv3" is not) or names written differently would cause false blocks.
- Only two positive cases exist (Q37, Q39). This is a demonstration, not an evaluation.
- It covers only one failure type: a fictional named entity. It does nothing for a real entity paired with an irrelevant answer.
  - Example: Q02 cites LayoutXLM's description of LayoutLMv2.
  - The general fix is an answer-relevance check, for example question-claim entailment or a judge model. That is left as future work.
