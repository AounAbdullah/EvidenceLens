# Dataset audit: EvidenceLens SFT v1 → v2

**Disclosure.** Claude, an AI, did this audit as an independent reviewer. It wrote the scripts, read the rows and made the decisions. No human has verified any row yet: every row keeps `human_verified: false`. For the validation split, the AI decisions are proposals, and human verification is pending until the student exports a decisions file from `datasets/v2/human_review/validation_review_v2.html`.

**Update, 2026-12-20 (after this audit).** Two people reviewed all 65 validation rows on 2026-12-20: 65 approved, 0 edited, 0 rejected (not blind to the AI proposals; see `datasets/v2/human_review/human_review_merged.json`). The 585 training rows are AI-reviewed only.

## Method
1. **Automatic audit of v1** (`tools/data/audit_v1.py`). It checks:
   - that passage offsets and hashes match the current corpus
   - that the user message rebuilds exactly
   - excerpt boundaries
   - duplicates and near-duplicate questions (Jaccard ≥0.6)
   - overlap with evaluation gold chunks and 40-character text shingles
   - bge-small similarity of question+answer and passages against the 40 evaluation questions and their evidence
2. **Manual reading of all 250 v1 groups.** For each group I checked the question, every passage and the target. I then checked 12 numeric answers against the PDF text layer.
3. **Review of the top 100 semantic pairs** from the leakage check, read side by side with the evaluation question and its reference answer.
4. **Rebuild** (`tools/data/build_v2.py`), then an **AI review of the distractors**:
   - I read every near-topic and random distractor in refusal rows, and every near-topic distractor in answerable rows.
   - Across four rebuild iterations that came to about 1,890 span reviews. I also sampled about 50 random distractors in answerable rows.
   - I iterated until a rebuild selected no unreviewed passages.
5. **Final validation** with `tools/data/check_dataset.py` (16 checks; exits non-zero on failure).

## Findings on v1
| Category | Count | Example | Action |
|---|---|---|---|
| Unsupported content in the target | 3 | S086 expands "TED" into a name the passage never gives; S043 says "LiLT BASE" but the passage names no size | fixed |
| Source boundary (excerpt starts mid-sentence) | 2 | S130 "on small images (96 × 384)…" loses its subject; the full sentence is in the previous chunk | fixed (S130 re-sourced; S242 reworded, since the PDF breaks that sentence) |
| Question presupposition / vague wording | 2 | S104 calls the learning rate "conservative"; S135 adds filler | fixed |
| Extraction noise | 1 | S116 mixes text from another column and a footnote | dropped |
| Evaluation leakage (same fact) | 4 | S114, S115, S117 teach that MATH and DROP are MatCha pretraining data, which is the fact tested by Q35/Q14; S209 restates the entity-linking part of Q25/Q32 | dropped |
| Leakage candidates judged topic-only | 2 + top-100 pairs | S108 vs Q13 and S203 vs Q25 share a topic but test different facts | kept |
| Numeric spot checks | 12 groups | S025, S087, S198, … all match the PDF | kept |
| **Structural: passage-count shortcut** | whole set | Every refusal had exactly 1 passage; answerable rows had 1 or 2. Counting passages alone gave 100% accuracy on the 2-passage rows. | rebuilt |
| Structural: short, reused contexts | whole set | The live system sends up to 8 spans, but v1 rows had at most 2. Only 154 distinct distractors existed, and one was reused 8 times. | rebuilt |
| Structural: question-type skew | whole set | 104 of 250 questions were hyper-parameter "setting" questions; 22 were "why" questions | 33 new questions |

Format checks on v1 were clean:
- offsets, hashes and user-message rebuild: 0 errors
- exact duplicates: 0
- gold chunk or text overlap: 0

## Leakage method and results
For each training row the checker compares against the 40 evaluation questions in four ways:
- **Exact.** Normalized question match, and gold chunk ids (57 chunks) among the sources.
- **Near (text).** 40-character shingle overlap of any passage or answer with the gold evidence and reference answers.
- **Near (question wording).** Token Jaccard between questions; a score of 0.6 or more fails.
- **Semantic.** bge-small cosine between question+answer and the evaluation question+reference; a score of 0.92 or more fails. The top pairs are kept for manual reading.

The distractor pool also drops any sentence with cosine ≥0.75 to a same-paper evaluation item. That threshold was calibrated on known leaking sentences, which scored 0.68 to 0.93, and it removed 301 of 5,225 sentences.

The manual list removed sentences that restate an evaluation fact. For example, it removed a line on MatCha plot derendering (Q14/Q35) and a line saying PubLayNet and DocBank come from scientific repositories (Q29).

**v2 result:** 0 exact matches, 0 gold chunk overlaps, 0 shingle overlaps, and a maximum question Jaccard of 0.36. The maximum semantic cosine is 0.85 (N001/S014 vs Q02). All 31 pairs at or above 0.80 are same-paper topic neighbours rather than the same fact. For example, N001 asks why LayoutLM adds 2-D and image embeddings, while Q02 asks about LayoutLMv2's pretraining tasks.

## What changed (v2)
- **Rows:** 650 in total, 585 train and 65 validation.
- **Validation:** whole hold-out papers P005, P012 and P020, kept out of train passages entirely.
- **Groups:** 245 kept and 33 new, mostly "why" and result-number questions.
- **Refusal rows:** 217, up from 125, giving a refusal share of 33%.
- **Passage counts:** 1 to 8 for both classes, with matched distributions. The train means are 3.14 for answerable and 3.15 for refusal, and the maximum CDF gap is 0.003.
- **Contexts** use near-topic sentences from the same paper.
- **Provenance:** every row has offsets, hashes, selection role, AI review block and history.
- **Details:** `datasets/v2/CHANGELOG.md`.

## Checker result
`python tools/data/check_dataset.py datasets/v2` passes 16 of 16 checks:
- format
- system-prompt sha256
- user-message rebuild
- provenance alignment
- offsets and hashes (2,043 sources)
- assistant format (≤60 words, one sentence, no citations)
- refusal-token exactness
- length limits
- split integrity (holdout)
- duplicates
- variant consistency
- refusal evidence absent
- passage-count balance
- eval leakage
- no human-verified claims

A corrupted copy was used as a negative test, and the checker correctly failed with exit code 1.

## Residual limitations
- **No human verification.** One AI wrote v1, and an AI (Claude) audited it, which risks correlated blind spots. The validation review page exists so the student can do this check.
- **Validation is small.** It has 65 rows from 3 papers, so per-paper effects dominate.
- **Distractor safety is partly judgement.**
  - A filtered refusal passage can still hint at an answer in a way neither the filters nor the reviewer caught.
  - Random same-paper fillers in answerable rows were only sampled, not read in full.
- **Extraction noise.** Passages are PDF-extracted sentences, and some contain caption, table or footnote fragments. Some answer sources also contain an out-of-order sentence, as in S041.
- **Question-type balance is improved but not even.** Experimental-setting questions are still 104 of 278.
- **Leakage screening is limited.** It covers the 40 known evaluation questions only, and the semantic thresholds are heuristic.
- **Refusal coverage is narrow.** Refusals are always "the answer is absent from these same-paper passages". The set has no examples of cross-paper or out-of-corpus questions.
