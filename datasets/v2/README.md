# EvidenceLens SFT dataset v2

This is chat-format data for QLoRA fine-tuning of Qwen2.5-3B-Instruct. The model learns to answer a question about one Document AI paper from the passages it is given. It writes either **one grounded sentence of at most 60 words**, or exactly **`INSUFFICIENT_EVIDENCE`** when the passages do not contain the answer.

> **Review status:** the dataset was built and audited by an AI (Claude). Two people reviewed all 65 validation rows on 2026-12-20: 65 approved, 0 edited, 0 rejected (not blind to the AI proposals; see `human_review/human_review_merged.json`). The 585 training rows are AI-reviewed only. The `human_verified: false` flags in the data files are kept as they were at training time, so the file hashes still match the training run.

## Files
| File | Content |
|---|---|
| `train.jsonl` | 585 rows: 250 direct, 140 with_distractors, 195 missing_evidence |
| `validation.jsonl` | 65 rows: 28 direct, 15 with_distractors, 22 missing_evidence. All come from hold-out papers P005 (LiLT), P012 (Nougat) and P020 (Qwen-VL). |
| `provenance.jsonl` | One row per example. Linked by `split` + `line`. Holds sources with offsets and hashes, the review block and the history. |
| `checks.json` | Output of `tools/data/check_dataset.py`: counts, file and corpus hashes, all check results |
| `CHANGELOG.md` | Changes from v1 |
| `audit/` | v1 automatic audit, v1 findings and decisions, v1 leakage top pairs, build statistics |
| `human_review/ai_review_validation.json` | AI-proposed decision and flags for each validation row |
| `human_review/validation_review_v2.html` | Offline review page with Approve, Reject and Edit, notes, and a JSON export |

## Row format
```json
{"messages": [
  {"role": "system", "content": "<unchanged v1 system prompt, sha256 29145892…7b303>"},
  {"role": "user", "content": "{\"question\": ..., \"paper\": ..., \"passages\": [...]}"},
  {"role": "assistant", "content": "<one sentence> | INSUFFICIENT_EVIDENCE"}]}
```
The variants are:
- `direct`: the answer source, plus 0-3 same-paper passages.
- `with_distractors`: the answer source, plus 2-7 same-paper passages.
- `missing_evidence`: the answer source removed, with 1-8 same-paper passages that do not answer the question.

All variants of a question are in the same split and share the same answer. Answerable and refusal rows have the same passage-count distribution, so the number of passages does not reveal the label.

## Reproduce
Use `PYTHONIOENCODING=utf-8` and the project venv:
```
python tools/data/audit_v1.py datasets/v1 datasets/v2/audit       # v1 automatic audit
python tools/data/build_v2.py datasets/v1 datasets/v2 --manual tools/data/v2_manual_rejects.json
python tools/data/make_review.py datasets/v2                      # AI proposals + review page + v1_findings.json
python tools/data/check_dataset.py datasets/v2                    # exits 1 on any failure
```
- The build is deterministic: seed 20261214, with passage selection hashed per row.
- The build depends on `data/processed_v2/chunks.jsonl` (sha256 in `checks.json`) and on BAAI/bge-small-en-v1.5 at revision `5c38ec7c…`.
- Audit decisions are in `tools/data/v2_decisions.py` and `tools/data/v2_manual_rejects.json`.

## Known limitations
See `docs/DATASET_AUDIT.md`. In short:
- **AI-authored; training rows AI-reviewed only.** Humans checked the validation split, not the 585 training rows.
- **Small validation set.** It has 65 rows from 3 papers.
- **Random filler passages can be noisy.** Same-paper passages are full PDF-extracted sentences and can include fragments of captions or tables.
- **Leakage screening is not exhaustive.** It checks for topic overlap with the evaluation set using a similarity threshold, not by proof.
