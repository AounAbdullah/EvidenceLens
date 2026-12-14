# EvidenceLens demo (Gradio)

`app/app.py` is an interactive demo of the EvidenceLens pipeline (`phase2_rag/rag_v4.py`). It has two tabs:

- **Saved results** (CPU, no model): pick a question and compare any two run folders side by side, for example the
  frozen base run against the adapter run. For evaluation questions the reference answer is shown and labelled as such.
- **Live question** (GPU only): type a question, optionally limit it to some papers, and choose *Base model*,
  *Fine-tuned (QLoRA adapter)* or *Both side by side*. Models load once, on the first question.

Each answer shows a status badge (Answered / Withheld: insufficient evidence / Withheld: support check failed) with a
plain-language explanation, and the answer sentences with numbered citations. Clicking `[1]` scrolls to the cited
evidence and highlights it: the exact span inside its passage, with paper title, page, chunk id, arXiv link and the
section label (marked unverified). Two collapsible panels show **How this answer was checked** (claims, NLI
entailment against the 0.80 threshold, every attempt with its raw output and why it was rejected) and
**Retrieved passages** (BM25 rank, dense rank, cosine, RRF score). All corpus and model text is HTML-escaped.

## Run locally (saved results, CPU)

```bash
pip install -r app/requirements_app.txt
python app/app.py --saved-only            # http://127.0.0.1:7860
```

On Windows with the project venv:

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "c:\Evidence lens\.venv_cpu\Scripts\python.exe" app\app.py --saved-only
```

Run folders are found automatically in `frozen/baseline_3b`, `frozen/model_selection/*` and `rag_runs/*`
(any folder containing `Q*.json`). Add others with `--runs PATH [PATH ...]`. Each path can be a run folder or a
parent of run folders. When `rag_runs/test_base_float16` and `rag_runs/test_adapter_float16` exist, they are
selected as Run A and Run B by default.

Without `--saved-only` the Live tab is also shown. On a machine without CUDA it only says
"Live generation needs a GPU; use saved-results mode."

## Run on Colab (GPU, share link)

Open `app/Demo_Colab.ipynb` on a T4 runtime and run the three cells. Or, by hand, after setting up the project as in
`phase3_peft/RAG_Eval_Colab.ipynb`:

```bash
pip install "gradio==6.33.0"
python app/app.py --share \
    --adapter /content/drive/MyDrive/EvidenceLens/runs/qlora_v2_r16/adapter_best \
    --runs /content/drive/MyDrive/EvidenceLens/rag_runs
```

The cell prints a public `https://….gradio.live` link (valid for about a week, while the cell is running).

## Adapter

`--adapter PATH` points at a PEFT adapter folder (containing `adapter_model.safetensors`). It enables the
*Fine-tuned* and *Both side by side* options. Without it, only the base model is offered.
The base model is loaded once with `phase3_peft/rag_eval.EvalGenerator` (`--dtype float16` by default, the same
precision as the evaluation runs). With an adapter, base answers come from the same model with the adapter
disabled (`disable_adapter()`; the LoRA weights are unmerged, so the base weights are untouched). This needs
one 3B model in GPU memory instead of two.

## Other options

`--dtype bfloat16`, `--host 0.0.0.0`, `--port 7860`.

## Tests

`python -m pytest tests/test_app_render.py` renders saved results to HTML (no server) and checks that every citation
links to an existing evidence span, that the highlighted text is the exact span, and that untrusted text is escaped.

## Limitations

- Automatic support checks are not proof of correctness. An entailed sentence can still be incomplete. For example,
  the saved Q01 answer names only two of the three datasets and passes the check.
- Live answers use the reconstructed pipeline. Retry prompts and multi-paper comparison retrieval are documented
  as unverified in `docs/RAG_V4_RECONSTRUCTION.md`, so live outputs can differ from the frozen runs.
- Live mode has not been run end to end outside Colab (no local GPU).
