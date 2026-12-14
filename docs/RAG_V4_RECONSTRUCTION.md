# baseline_v4 reconstruction (`phase2_rag/rag_v4.py`)

The original baseline_v4 code was lost. Only its outputs survive: `frozen/baseline_3b` (30 test
questions, Qwen2.5-3B) and `frozen/model_selection` (10 dev questions x 3 models), 60 files in all.
`rag_v4.py` rebuilds the pipeline from those outputs. `tools/replay/replay_v4.py` runs it end to end
with a **replay generator** that returns the saved raw generations, and compares every stage with
the saved files field by field. Results go to `tools/replay/results/replay_summary.json`.

Replay environment: CPU, torch with sentence-transformers 3.4.1, transformers 4.48.3 and faiss-cpu 1.10.0.
The saved runs used transformers 5.6.0 on a T4 GPU; see deviation D1.

## Measured match rates (60 saved files)

| Stage | What is compared | Exact match |
|---|---|---|
| 1 Retrieval | candidate ids and order, rank, bm25_rank, dense_rank, adjusted_rank_score (<1e-12), cosine (max diff 3e-7) | 60/60 |
| 1 Gate | `gated_top6` column of `frozen/baseline_3b/review.csv` | 30/30 |
| 2 Units | candidate_units and selected_units: chunk, start/end_char, text, sha256, evidence_id, order | 60/60 files (644/644 units) |
| Prompt, attempt 1 | prompt_sha256 | 83/83 |
| Prompt, attempt 2 (retry) | prompt_sha256 | 0/20 (input token counts match: +25 / +21) |
| 3 Number check | decision on all saved check records | 1056/1056 |
| 3 Checks | evidence-id sequence / accept decision / reason / dict keys | 1056/1056 each |
| 3 NLI scores | max abs diff over 965 scored checks | 1.9e-5 (all decisions identical) |
| 3 Attempts | (paper, attempt, status) per attempt | 103/103 (sequences 60/60) |
| Final | status+reason / claims / answer string | 60/60 / 60/60 / 60/60 |

Fast tests asserting these rates on a subset of questions are in `tests/test_rag_v4_replay.py`.
The NLI and BGE tests are skipped when those models are not in the local Hugging Face cache.

## What was reconstructed (rules inferred from the outputs)

1. **Retrieval.** `HybridSearch.search(query, k=30, candidate_k=30)` from `phase2_rag/hybrid.py` is used unchanged.
   *Section boost x1.15*: if the question matches `pre-?train`, sections matching `pre-?train|method` are
   boosted; if the question matches `representation`, sections matching `model|method|architecture` are boosted.
   Candidates are re-sorted by `adjusted_rank_score` (ties keep the original rank); the `rank` field keeps the
   original RRF rank. These two rules explain all 1,200 saved adjusted scores, but only 6 of the 40
   questions trigger a boost (see U2).
2. **Gate.** Keep candidates with cosine ≥ 0.55, then the first 6 (`gated_top6`). Papers are taken in order
   of first appearance, at most 3. If nothing passes the gate, the status is `insufficient_evidence` /
   `retrieval_threshold` with the answer "Insufficient relevant evidence."
3. **Units.** Sentences are split with `(?<=[.!?])\s+(?=[A-Z0-9(])`. Unit *i* is sentence *i* plus
   sentence *i+1* when the pair is ≤110 words; otherwise it is sentence *i* alone. Units over 150 words
   or under 2 words are dropped. Units are ranked by the number of distinct `hybrid.tokenize` query
   tokens they share with the query; ties go to the chunk's gated order, then to the start offset. The top 8
   per paper get the ids `Pxxx_E01..E08`; the list is capped at 32. `candidate_units == selected_units`
   in every saved file. `source_chunk_sha256` is the sha256 of the chunk text. The ranges these
   thresholds can take and still reproduce all 60 files: pair limit 110–115 words, maximum unit
   134–159 words, minimum unit 2–5 words.
4. **Prompt.** The system message is the one from `datasets/v1/train.jsonl` (sha 29145892…). The user
   message is `json.dumps({"question","paper","passages"}, ensure_ascii=False)`, rendered with the Qwen
   chat template. One generation is made per selected paper, at most 2 attempts each, with greedy
   decoding and 180 new tokens.
5. **Output parsing.** An exact `INSUFFICIENT_EVIDENCE` gives `model_abstained` (no retry). Case variants
   such as "Insufficient evidence" or "INSUFFICIENT_Evidence" give `format_failed` and trigger a retry.
   Claims are the non-empty lines of the output. No saved claim was ever split; one saved claim is
   two sentences on one line.
6. **Support check.** For each claim, the checker tries every single span in evidence order, then every
   pair (`itertools.combinations`), and stops at the first span or pair it accepts.
   - *Number check first*: every `(?<![A-Za-z0-9])\d+(?:\.\d+)?` in the claim must also occur in the
     span text. On failure the reason is `claim_number_absent_from_evidence`, no NLI runs, and the record
     has **no `scores` key**.
   - *NLI*: the premise is `"Document: {title}\nPassage: {text}"` per span, joined with `\n`. The
     hypothesis is the claim, scored with softmax over (contradiction, entailment, neutral). The check is
     accepted when entailment ≥ 0.8.

   The attempt status is `accepted`, or `support_check_failed`, which triggers a retry.
7. **Final answer.** Each claim is printed as `"{claim} [Pxxx, {section}, p. {page}; {chunk_id}]"`, with one
   bracket per distinct chunk in evidence order. Claims are joined with a blank line. If at least one
   paper is accepted, the status is `answered` / `automatic_support_checks_passed`. Otherwise it is
   `support_check_failed` / `required_answer_not_verified`, with the answer "No complete answer passed
   the support checks. Inspect saved attempts and passages."

## Known deviations and unverified parts

- **D1 NLI tokenizer (fixed, verified).** transformers 4.x normalises ligatures such as "ﬁ" (NFKC charsmap)
  to "fi", but the transformers 5.6.0 DeBERTa tokenizer used by the saved run emits `[UNK]` for them.
  With the 4.x tokenizer, 486/965 encodings differ, and 3 files (baseline Q09, Q28 and 3B Q05) get
  different decisions; the largest score difference was 0.89. `match_saved_tokenizer()` installs the
  5.6.0 normaliser (whitespace replace → NFC → right strip) when transformers < 5. After that, all
  965 encodings are identical token for token. With transformers 5.6.0 (Colab) it does nothing.
  Disable it with `NLIVerifier(saved_tokenizer_behaviour=False)`.
- **U1 Retry prompt (reconstructed, UNVERIFIED).** The saved attempt-2 prompts are exactly +25 tokens
  (after `support_check_failed`) or +21 tokens (after `format_failed`) longer than attempt 1. Because
  the difference is constant, the previous answer is not included in the retry prompt. About 25 wordings were
  tried in up to 26 placements each: an extra system line, extra JSON keys, text before or after the
  user JSON, a modified question, and an extra user turn. None reproduced a saved sha256. `RETRY_NOTES`
  are *designed* sentences appended to the user turn after `\n`. They were tuned so the retry prompts have
  the same Qwen2.5 token counts as the saved ones (all 18 Qwen2.5 retries match), but the wording is
  not the original. Retry generations on Colab will therefore not be byte-identical to the saved runs.
- **U2 Section-boost rule coverage.** Only the "pretrain" and "representation" triggers are attested.
  Other intents (e.g. "dataset", "evaluate", "architecture" in the question) were checked and the saved
  data shows they do *not* boost. Further original triggers may exist but never fired on these 40 questions.
- **U3 Comparison retrieval with `paper_ids` (UNVERIFIED).** Every saved run used `paper_ids=None`, so
  the "per-paper aspect query" path never ran. `build_retrieval` uses one retrieval per paper with the
  query `"{short title} {aspect}"` (the aspect is extracted by regex). This path is a design, not a
  reconstruction.
- **U4 Format rules beyond abstention variants (UNVERIFIED).** The rules for JSON, evidence ids, lists,
  more than 3 claims, more than 60 words per claim, empty output and hitting the token cap follow the
  system prompt. None fired in the saved data; all 103 saved attempt statuses are consistent with them.
- **U5 `max_input_tokens` 4096.** Trailing passages are dropped if the generator exposes
  `count_tokens` and the prompt is too long. This never happened in the saved runs (largest prompt was
  under 1,000 tokens).
- **Config/timing fields.** `elapsed_seconds`, `generation_seconds` and the environment fields in `config`
  are not compared. `config` gains a `reconstruction` key.

## Interface for the Colab notebook

```python
from phase2_rag.rag_v4 import run_question, HFGenerator, ReplayGenerator
gen = HFGenerator('Qwen/Qwen2.5-3B-Instruct', revision='aa8e72537993ba99e69dfaafa59ed015b17504d1')
out = run_question(question, gen, paper_ids=None, question_id='Q01')   # dict, saved-file schema
```

Any generator works if it has `generate(messages, max_new_tokens) -> (text, input_tokens, output_tokens,
seconds)`. `messages` is a list of `{"role", "content"}` dicts; set `wants_text = True` to receive the
rendered chat string instead. Optional extras are `model_name`, `revision` and `count_tokens(text)`.
`ReplayGenerator(saved_json)` replays saved generations on CPU and records whether each prompt
hash matches the saved one.
