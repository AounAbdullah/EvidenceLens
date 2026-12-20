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
| Dense + hybrid retrieval | DONE; controlled ablation DONE (`docs/RETRIEVAL_ABLATION.md`) |
| Base RAG with citations + abstention | DONE: `phase2_rag/rag_v4.py`, replay-verified 60/60 files at every stage; retry prompt unverified |
| Frozen test benchmark | DONE (30 test + 10 dev, student-reviewed) |
| Three-model selection analysis | DONE (`docs/MODEL_SELECTION.md`, AI-assisted judgments) |
| Phase 1 from-scratch Transformers (3 variants) | MISSING: groupmates |
| PEFT dataset | v2 DONE (650 rows, AI-audited, `docs/DATASET_AUDIT.md`); HUMAN validation review DONE 2026-12-20 (two reviewers, 65/65 approved, not blind) |
| QLoRA training | DONE 2026-12-14 on Colab T4: `results/qlora_v2_r16/RESULTS.md`. Best = step 37 (end of epoch 1, val loss 0.391); val false refusals 13/43 -> 0/43, token-F1 0.403 -> 0.695. Adapter (120 MB, not in Git) at `colab_results/extracted/qlora_v2_r16/adapter_best/`, sha256 e2c77769… |
| Matched base vs adapter RAG eval | Runner + notebook + comparison/blind-judging tools ready. GPU run PENDING |
| Metrics definitions | DONE (`docs/METRICS.md`) |
| Bonus: hybrid (+4) | DONE with honest ablation |
| Bonus: UI (+3) | DONE: `app/app.py` saved-results mode verified locally (HTTP + render tests); live GPU mode untested |
| Bonus: verifier on human labels (+3) | Package ready (`analysis/verifier_eval/human_labeling.html`); human labels PENDING |
| Report, videos, viva notes | Report drafted (placeholders remain); talking points and viva questions in `docs/VIDEO_GUIDE.md`; videos NOT RECORDED |

## GPU runbook (user, Colab T4)
1. Upload `C:\Evidence lens\EvidenceLens_colab_bundle.zip` to `MyDrive/EvidenceLens/` (latest sha256 prefix in the last `make_colab_bundle.py` output).
2. DONE. `phase3_peft/QLoRA_Train_Colab.ipynb`: cells 1–9. Outputs in `MyDrive/EvidenceLens/runs/qlora_v2_r16/` (adapter_best, log.jsonl, loss_curve.png, train_summary.json, val_generation.json).
3. Dev gate PASSED 2026-12-14 (user-pasted output; raw files arrive with rag_runs.zip):
   - Cell 6, base fp16: 12/12 attempt-1 prompts and generations identical to the frozen run, 10/10 final statuses identical. Precision fp16 is fixed for all runs.
   - Cell 7, adapter (sha e2c77769…): same status counts as base (7 answered, 2 support_check_failed, 1 insufficient).
   - Q05 (LiLT transfer): base answered about LayoutXLM (off-target); adapter gives a LiLT result, not the mechanism (partial). Q34 adapter answer is also result-focused.
   - Nothing was tuned on dev.
4. FINAL TEST DONE 2026-12-14 (run once): see `results/rag_test/RESULTS.md`.
   - Base strict accuracy 10/27 (partial 0.556); adapter 7/27 (0.481). Paired diff -0.074, CI [-0.185, 0.037], not significant.
   - Adapter citation precision 0.88 vs 0.67. Adapter answered unanswerable Q39 (fictional benchmark) with a real FUNSD score.
   - Judge: blind AI subagent, labelled ai_assisted. A human blind review page is at analysis/final_comparison/blind/blind_review.html (optional; do not open BLIND_KEY.json first).
   - Colab work is COMPLETE.
   `phase3_peft/RAG_Eval_Colab.ipynb`: cell 6 (dev reproduction check; choose dtype), cell 7 (dev adapter), then cell 8 (FINAL test, once). Download `MyDrive/EvidenceLens/rag_runs.zip` into `c:\Evidence lens\`.

## After GPU results arrive
- `python tools/eval/compare_systems.py --a rag_runs/test_base_float16 --b rag_runs/test_adapter_float16 --out analysis/final_comparison`
- `python tools/eval/make_blind_review.py --a ... --b ... --out analysis/final_comparison/blind`; AI judge fills the judgments JSON (labelled AI); the user can judge via blind_review.html; `unblind.py`; rerun compare with `--judgments`.

## Waiting on the user
Handbook; baseline_v4 original code (optional now); Phase 1 files; Colab runs; human labels (verifier page ≈40 min; validation review page `datasets/v2/human_review/validation_review_v2.html`).

## Next actions for me
1. (done) Demo committed; local venv pins huggingface-hub<1.0 (gradio had upgraded it and broken transformers 4.48.3).
2. Write README (setup, structure, reproduction), report skeleton (IEEE), video scripts, viva notes, filling in only measured numbers.
3. On GPU results: comparison, blind AI judging, error analysis, report numbers.

## Handbook (DS-462_GenAI_Project_Handout.pdf, read 2026-12-14)
- Printed deadline: Sun 13 Dec 2026, which is before today; the user is working to their own 44–48 h window.
- Track 1 (Scientific Literature Q&A).
- Marks:
  - P1 Transformers 10; P2 RAG 10; P3 PEFT 10; Evaluation 10; IEEE report 5; videos 30 (demo/eval 10 + code 20); viva 25.
  - Bonus +10: hybrid BM25+dense (+4), Gradio UI (+3) and claim-level citation verification (+3). All three are built.
- REQUIRED and MISSING: Phase 1. Three from-scratch Transformers:
  - Encoder classifies abstracts NLP/CV/ML; decoder is a next-token LM on abstracts; encoder–decoder writes 1-line TL;DRs.
  - Own attention, masks, PE, FFN, LN; no nn.Transformer.
  - d_model 128–256, 2–4 layers, 2–4 heads, seq 128–256.
  - Loss curves plus 3 qualitative checks per variant. The groupmate has not done it.
- P3 requires "manually verify a validation split": the HUMAN review of datasets/v2 validation is REQUIRED.
- P3 ablation table must include format compliance, citation accuracy, and ROUGE/BERTScore/LLM-as-judge faithfulness. ROUGE-L still to add.
- Track 1 evaluation: section-level Recall@k, [PaperID, Sec] citation precision and cross-paper conflation errors. Still to add: section-level recall and a conflation count.
- WP3 asks for an ablation over chunking strategies and top-k. Hybrid/BM25/dense is done; a top-k sweep is cheap.
- Videos: each 7–10 min (hard cap 12). Video 2: every member explains code THEY wrote, on camera. Rubric penalises reading AI comments off a script.
- Folders phase1_transformers/, phase2_rag/, phase3_peft/; requirements.txt, README.md.

## Phase 1 DONE (2026-12-15, AI-implemented at the user's request; CPU)
- Code: `phase1_transformers/` (tokenizer, transformer, three train scripts). Tests: `tests/test_phase1.py`, 8 passing; full suite 39 passing.
- Results:
  - Encoder accuracy 0.898 (majority baseline 0.333).
  - Decoder LM perplexity 83.5 (unigram 544).
  - Encoder–decoder ROUGE-L 0.230 (lead-1 0.251).
- Run 1, with default embedding init plus weight tying, stalled. It is archived in `results/_run1_default_init` and documented as a finding.
- Report Phase 1 section filled in. The report may now exceed 6 pages: check on Overleaf.
- Video 2 requires every member to explain code they wrote. The user must study the Phase 1 code before recording.
