# EvidenceLens

A research assistant for 30 Document AI papers that answers questions in short, cited sentences. It retrieves passages and writes a short answer from them. Each claim is linked to the exact source span that supports it. When the evidence is insufficient, it **withholds** the answer instead of guessing.

Components:
- Hybrid retrieval: BM25 + BGE-small dense search + reciprocal rank fusion.
- Generation with Qwen2.5-3B-Instruct.
- An automatic claim-support checker: an NLI cross-encoder plus a number-consistency rule.
- A QLoRA adapter trained to answer in this exact grounded format.

Course project for Generative AI. Status and open items: [PROGRESS.md](PROGRESS.md).

## Pipeline
```
question ─► BM25 ranking ─┐
          ─► BGE + FAISS ─┴► RRF fusion (+ section boost) ─► cosine gate (≥0.55) ─► sentence-level evidence spans
                                                                                        │ (≤8 per paper)
          answer + citations ◄─ NLI support check per claim (≥0.8, numbers must appear) ◄─ Qwen2.5-3B (+ LoRA)
          or "withheld"         (retry once if the check fails)
```

| Part | Where | Notes |
|---|---|---|
| Corpus | `data/processed_v2/chunks.jsonl` | 1,072 eligible chunks from 30 arXiv papers, sha256 `900621c2…`; section labels unverified |
| Retrieval | `phase2_rag/hybrid.py` | BM25 (k1 1.5, b 0.75), BGE-small-en-v1.5 (384-d, exact FAISS IP), RRF k=60 |
| RAG pipeline | `phase2_rag/rag_v4.py` | Reconstruction of the frozen `baseline_v4`; replay-verified against all 60 saved runs ([details](docs/RAG_V4_RECONSTRUCTION.md)) |
| Fine-tuning | `phase3_peft/` | 4-bit NF4 QLoRA, assistant-only loss, validation-loss selection, resumable checkpoints |
| Instruction data | `datasets/v2/` | 650 conversations, papers held out for validation, provenance per row ([audit](docs/DATASET_AUDIT.md)) |
| Evaluation | `evaluation/`, `tools/eval/` | 10 dev and 30 reserved test questions; [metric definitions](docs/METRICS.md) |
| Frozen baseline | `frozen/` | Read-only outputs of the original runs; never edited |
| Demo | `app/` | Gradio UI: answers, clickable citations, evidence spans, base vs fine-tuned |
| From-scratch Transformers | `phase1_transformers/` | Group members' component (see that folder) |

## View the demo (no GPU needed)
```bash
pip install gradio==6.33.0
python app/app.py          # then open http://127.0.0.1:7860
```
This shows the saved outputs of the evaluated runs. To ask live questions, use `app/Demo_Colab.ipynb` on a Colab T4. It needs the trained adapter (120 MB), which is not in this repository.

## Reproduce
**Local CPU** (retrieval, replay of the pipeline, data checks, analyses). Python 3.10+:
```bash
pip install -r requirements_hybrid.txt PyMuPDF==1.26.6 pytest
python -m pytest -q tests/                      # includes the pipeline replay tests
python tools/data/check_dataset.py datasets/v2   # dataset integrity + leakage checks
python analysis/retrieval_ablation/run_ablation.py
```
**GPU (Google Colab, Tesla T4)**: build the bundle with `python tools/make_colab_bundle.py` and upload it to `MyDrive/EvidenceLens/`. Then run:
1. `phase3_peft/QLoRA_Train_Colab.ipynb`: data checks, sanity overfit, training, loss curves, validation generation.
2. `phase3_peft/RAG_Eval_Colab.ipynb`: dev reproduction check, then a single final test run each for the base model and the adapter.

The base model is pinned to `Qwen/Qwen2.5-3B-Instruct@aa8e7253`, and every run records its library versions.

## Results
Results are filled in only from saved outputs; see `docs/` and `analysis/`.
- **Retrieval** (test, 27 answerable): hybrid Recall@6 0.432, MRR@6 0.318. Hybrid beats dense-only on MRR@6 (+0.15, 95% CI [0.03, 0.28]) but is not better than BM25-only ([ablation](docs/RETRIEVAL_ABLATION.md)).
- **Model selection** (10 dev questions, AI-assisted judgments): [MODEL_SELECTION.md](docs/MODEL_SELECTION.md).
- **Frozen base model** (test, AI-assisted assessment): strict correctness 9/27, strict citation-set precision 22/33, 3/3 unanswerable withheld.
- **Fine-tuned vs base** (test, one run each, blind AI judge): strict correctness 7/27 vs 10/27 (difference not statistically significant), citation precision 22/25 vs 20/30, unanswerable withheld 2/3 vs 3/3 ([full results](results/rag_test/RESULTS.md)).

## Honesty notes
- The instruction data and several analyses were AI-assisted. Human verification is recorded only where a person actually exported decisions.
- Automatic NLI acceptance is not proof that a citation is correct. The verifier is evaluated separately against human labels.
- Large files (PDFs, adapters, checkpoints) are kept out of Git. PDFs come from the arXiv links in `data/papers.json`.
