# EvidenceLens — progress and resume file

Last updated: 2026-12-14 (session 1). Deadline ≈ 2026-12-16 evening (44–48 h from session start). Reserve the final 4–6 h for integration, report consistency, recording and packaging.

## Workspace layout
- `c:\Evidence lens\*.zip`, `EvidenceLens_Reviewed_Questions_Final.json`: ORIGINAL archives. Never modify.
- `c:\Evidence lens\_staging\`: one extraction folder per archive (read-only reference).
- `c:\Evidence lens\EvidenceLens\`: assembled working repo (this file).
  - `frozen/`: read-only copies of the frozen 3B baseline, the model-selection outputs and the baseline assessment. Never edit.
  - `datasets/v1/`: instruction dataset v1 as received. `datasets/v2/`: audited version (in progress).
  - `evaluation/`: 40 reviewed questions (10 dev, 30 test). Test answers must never enter training data.
- `c:\Evidence lens\.venv_cpu\`: local CPU env (anaconda torch + sentence-transformers 3.4.1, transformers 4.48.3, faiss-cpu 1.10.0, PyMuPDF).
- Local hardware: Ryzen 5 5600, 16 GB RAM, no usable GPU (GeForce 310). All Qwen inference and training runs on Colab T4.

## Verified facts (checked against files, 2026-12-14)
- Corpus `data/processed_v2/chunks.jsonl`: 1,072 eligible chunks (of 1,313), sha256 900621c2…, same hash in every frozen run and the index manifest.
- Retrieval: BGE-small-en-v1.5 (rev 5c38ec7c), 384-d, FAISS IndexFlatIP, BM25 (k1 1.5, b 0.75) + RRF (k=60, 30 candidates per branch). Code: `phase2_rag/hybrid.py`.
- Frozen baseline: Qwen2.5-3B-Instruct rev aa8e7253, Tesla T4, greedy, max_new_tokens 180, pipeline `baseline_v4`, NLI verifier cross-encoder/nli-deberta-v3-base rev 6c749ce3, threshold 0.8 (uncalibrated), min_cosine 0.55 (uncalibrated), section boost 1.15, 2 attempts. All 30 test outputs exist (25 answered, 5 support_check_failed).
- Baseline assessment (AI-assisted, not human): strict correctness 9/27, partial-credit 50.0%, strict citation-set precision 22/33, refusals 3/3 withheld, Recall@6 43.2%, MRR@6 0.318.
- System prompt sha256 29145892… is identical in the frozen runs and in dataset v1.
- **Attempt-1 prompt reconstructed exactly:** Qwen chat template, then user = `json.dumps({"question","paper": title,"passages": [selected span texts for that paper]}, ensure_ascii=False)`. 83/83 saved attempt-1 prompt hashes match. Attempt-2 (retry) prompts (20) do NOT match; the retry wording is unknown.
- Model selection: 3 models × same 10 dev questions; identical status counts (7 answered / 2 support failed / 1 refused). review.csv judgment columns are EMPTY (no quality review was recorded). No memory measurements saved; per-attempt generation times exist.
- Eval set: 40 questions, all `student_reviewed`, reviewer = student. Test: 24 single, 3 comparison, 3 refusal.

## Missing inputs (asked the user)
1. Instructor handbook: not in the workspace. Requirements below come from `docs/LEARNING_AND_BUILD_PLAN.md`, which paraphrases it, so they are UNVERIFIED.
2. baseline_v4 source code (`requirements_rag_v4.txt` + RAG/checker code or notebook from the Colab run). The frozen manifest says `source_code_in_baseline_archive: false`. Workaround in progress: reconstruct and validate by replay against saved outputs.
3. Groupmates' from-scratch Transformer files: not present.
4. "Executed notebooks / newer result ZIPs": none found besides those listed. `DWBI_M4_Submission (1).zip` is an unrelated data-warehouse project (ignored).

## Requirement checklist (from the build plan; verify against the handbook)
| Item | State |
|---|---|
| Corpus of 30 papers, chunks with page and section | DONE (sections unverified) |
| Dense + hybrid retrieval | DONE (code + index) |
| Base RAG with citations + abstention | DONE as outputs; CODE MISSING (reconstruction in progress) |
| Frozen test benchmark with reference evidence | DONE (30 test + 10 dev, student-reviewed) |
| Phase 1: from-scratch encoder classifier, causal decoder LM, enc-dec summarizer, no nn.Transformer, tests, curves, 3 examples each | MISSING (groupmates) |
| PEFT dataset 300–800 examples, human-verified validation split | v1 exists (500); audit in progress; human verification NOT done |
| Real adapter trained, rank/alpha/modules/param fraction/losses logged | NOT STARTED (notebook being written) |
| Adapter integrated in the same RAG pipeline; matched base vs adapter comparison | NOT STARTED |
| Metrics: correctness, Recall@k/MRR, citation precision, faithfulness, format, refusal | Baseline: AI-assessed; adapter: pending |
| Bonus: hybrid search (+4) | Implemented; controlled dense vs hybrid experiment pending |
| Bonus: Streamlit/Gradio UI (+3) | NOT STARTED |
| Bonus: claim-to-source verifier evaluated on human-labeled claims (+3) | Verifier exists (NLI); evaluation on human labels NOT done |
| 4–6 page IEEE report, two 7–10 min videos, viva notes | NOT STARTED (requirements unverified) |

## Active work
- Agent A: dataset audit, producing v2 (`datasets/v2`, `tools/data/`).
- Agent B: baseline_v4 reconstruction plus replay validation (`phase2_rag/rag_v4.py`, `tools/replay/`).
- Main: QLoRA notebook (`phase3_peft/`), model-selection analysis.

## Next actions
See the bottom of this file. It is updated at the end of each work block.
