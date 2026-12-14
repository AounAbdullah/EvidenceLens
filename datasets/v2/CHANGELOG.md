# Changelog: EvidenceLens SFT dataset

All review work below was done by an AI reviewer (Claude). No row has been verified by a human.
Every row stays `human_verified: false` until the student exports decisions from
`human_review/validation_review_v2.html`.

## v2 (2026-12-14)

### Summary
| | v1 | v2 |
|---|---|---|
| Rows (train / validation) | 450 / 50 | 585 / 65 |
| Question groups | 250 | 278 (245 kept from v1, 33 new) |
| Answerable / refusal rows | 375 / 125 | 433 / 217 |
| Passages per row | answerable 1-2, refusal always 1 | 1-8 for both classes, same distribution |
| Distinct non-evidence passages | 154 (top one reused 8×) | 1,120 |
| Validation | 25 groups | 28 groups, all from hold-out papers P005, P012 and P020 |

### Removed (5 groups, 10 v1 rows)
- **S114, S115, S117 (eval leakage).** These came from MatCha section 3.2, which says MATH and DROP are pretraining data. Test Q35 and Q14 ask for that fact.
- **S209 (eval leakage).** The answer restated the FUNSD entity-linking part of the Q25 and Q32 reference answers.
- **S116 (extraction noise).** The excerpt mixed in text from another column and a footnote.

### Fixed (7 groups)
| Group | Fix |
|---|---|
| S086 | The answer no longer expands TED into a name the passage does not give |
| S043 | The question and answer no longer say "BASE" |
| S118 | Removed "approximately" |
| S135 | Removed filler wording |
| S104 | Removed the "conservative" presupposition from the question |
| S242 | Reworded to match the excerpt. The excerpt starts mid-sentence because the PDF itself breaks the sentence. |
| S130 | Source moved to the complete sentence in `P016_V2_C00026` |

### Added
- **33 new verified groups (N001-N033).** They cover question types that v1 had few of: 18 motivation ("why") questions, 11 result-number questions, 2 mechanism, 1 dataset statistic and 1 setting. N031, N032 and N033 belong to the hold-out papers and are in validation. Every new question has a direct, a with_distractors and a missing_evidence variant.
- **61 new refusal variants for kept v1 questions.** These come from a seeded half of the v1 with_distractor groups in each split.
- **Long, live-like contexts.** Rows now have 1-8 passages. Answerable and refusal rows use the same count distribution (mean 3.14 vs 3.15 in train). Up to half of the extra passages are near-topic sentences from the same paper, ranked by bge-small similarity to the question. The rest are random sentences from the same paper.

### Distractor safety (applies to every passage that is not evidence)
A passage is excluded if it does any of the following:
- shares a significant number with the answer
- names the same asked-for attribute (learning rate, batch size, GPU and so on)
- shares 2 or more answer keywords
- has a cosine similarity above 0.85 with the answer passage
- has a cosine similarity of 0.75 or more with any same-paper evaluation question plus its reference answer (301 sentences removed)
- overlaps evaluation gold text
- matches the manual reject list (33 global substrings and 14 per-question rejects in `tools/data/v2_manual_rejects.json`)

The AI reviewer read every near-topic and random same-paper passage in refusal rows. It also read every near-topic passage in answerable rows, and a sample of the random ones. The reviewer rejected passages that partly answer the question, and junk text printed inside the papers' own example figures.

### Format and provenance
- The system prompt is byte-identical (sha256 `29145892…7b303`). The user message is `json.dumps({"question","paper","passages"}, ensure_ascii=False)`.
- Each provenance row records: `group_id`, `variant`, `label`, `question_type`, `v1_id`, and a per-passage chunk_id, offsets, excerpt and chunk hashes, `role` and `selection`. It also records `review: {"type": "AI-assisted (Claude)", "human_verified": false}` and `history`.
- Variant renamed: `with_distractor` became `with_distractors`, because these rows can now hold up to 7 extra passages.

### Checks
`python tools/data/check_dataset.py datasets/v2` passes all 16 checks. The results are in `checks.json`.
