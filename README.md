# EvidenceLens — Milestone 1 starter

A research-paper assistant for Document AI. This release selects the corpus and implements PDF download, extraction, page/section-tagged word chunks, and a transparent BM25 search baseline.

**Status:** This is the first working milestone, not a completed course submission. There is no LLM generation, dense search, trained Transformer, LoRA adapter, UI, or claim verifier yet. Do not present retrieved passages as generated answers or report bonus features as complete.

## Start in Colab
1. Open `01_Corpus_and_Search.ipynb` in Google Colab (File > Upload notebook).
2. Use a CPU runtime. Run cells in order and upload the supplied project ZIP when requested.
3. Download five papers, extract their text, inspect the chunks, and search.
4. Use the final cell to download a checkpoint before the session ends.
5. Once extraction is checked, change the download limit to 30 and rerun ingestion.

The notebook also explains optional Google Drive checkpoints. If you return in a new session, upload your saved checkpoint ZIP in the upload cell. Internet access is required for packages and PDFs. Network failures should be retried later or resolved by placing the matching `Pxxx.pdf` in `data/pdfs/`.

## Run locally / Kaggle
Python 3.10+ recommended. From this folder:
```bash
python -m pip install -r requirements.txt
python phase2_rag/corpus.py download --limit 5
python phase2_rag/corpus.py ingest
python phase2_rag/corpus.py search "spatial information layout" --paper-id P001
```
On Kaggle, upload/extract the ZIP into `/kaggle/working`, enable Internet and run the same commands from the project folder. The Colab-only upload/download/Drive cells do not work on Kaggle.

## Understand the folders
- `data/papers.json`: verified bibliographic source links, authors, dates and categories.
- `data/papers.bib`: arXiv bibliographic metadata (preprint dates, not necessarily conference dates).
- `docs/PAPER_SELECTION.md`: why each category is included and a manageable reading order.
- `phase2_rag/corpus.py`: executable baseline; read one function at a time.
- `data/processed/`: generated chunks, human-readable text and page audit.
- `phase1_transformers/`, `phase3_peft/`: plans only in this release.
- `docs/LEARNING_AND_BUILD_PLAN.md`: next milestones and viva checkpoints.

## Known limitations — inspect before building further
PDF extraction uses PyMuPDF text blocks with heuristic column ordering, not a production multi-column parser. Equations, tables, footnotes and columns may be interleaved. Section detection is deliberately conservative and heuristic: all labels are initially unreviewed; unmatched content stays Unclassified. Page numbers are PDF page positions, not printed page labels. Chunk sizes are words, not model tokens. Any major parsing/chunking change can change chunk IDs: freeze the corpus before annotating the final benchmark. Do not interpret BM25 scores as confidence or use a threshold from this prototype for the final RAG.

## Honest reproducibility
Use the download hashes to identify PDF versions. Keep training/validation/test splits separate. Fine-tuning examples may use the research corpus, but never copy benchmark questions or reference answers into training. Retain original source citations and comply with each paper's license for redistribution. PDFs are downloaded from their source, not bundled with this starter.
