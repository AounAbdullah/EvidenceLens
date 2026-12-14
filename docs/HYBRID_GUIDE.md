# EvidenceLens — hybrid retrieval milestone

## What exists now
BM25 keyword search, BGE-small English embeddings, a FAISS vector index, reciprocal rank fusion, paper filters, separate retrieval per compared paper, exploratory result exports, and a reviewed-gold evaluation runner. The module uses the exact 1,072-chunk provisional V2 corpus. It does not generate answers, verify claims or train a model.

## Setup
Open 02_Hybrid_Search.ipynb in a fresh Colab CPU runtime. Upload EvidenceLens_Hybrid_Search.zip when asked and run cells in order. This ZIP includes the corrected text corpus so you do not need the 163 MB PDF checkpoint. The first model download needs Internet. No API key or paid LLM is required. Keep your original full checkpoint separately: the hybrid ZIP does not replace it.

Dependencies are pinned for Sentence Transformers, Transformers and FAISS; the notebook uses Colab's existing PyTorch. If pip requests a restart, restart the session and rerun from the import cell. The files normally remain after a kernel restart, but not after deleting/disconnecting the runtime. The code is also runnable locally with Python 3.10+.

## Understand the flow
Question -> BM25 ranking and semantic ranking -> reciprocal rank fusion -> evidence passages with original V2 IDs and pages.

BM25 uses term frequency, rarity and document length. We use positive IDF log(1+(N-df+0.5)/(df+0.5)), k1=1.5, b=0.75, a small documented English stop list, and lowercase alphanumeric tokenization. Query terms are unique for scoring. Corpus statistics do not change when you filter papers.

The BGE-small-en-v1.5 model converts each passage into a 384-dimensional vector. It is a pretrained embedding model, not our future answer-generation LLM. We use the model's retrieval instruction on questions only. A pinned model commit is stored in hybrid.py and in every index manifest.

Vectors are normalized to length 1. FAISS IndexFlatIP computes exact inner-product search, which equals cosine similarity for normalized vectors. At this corpus size approximate search is unnecessary.

Long passages are split into overlapping 400-token windows (64-token overlap); normalized window embeddings are summed and normalized again to obtain one vector per original chunk. This prevents dropping the end of long passages while preserving the original chunk ID. Pooling can dilute a very specific detail; evaluate that trade-off later. The original text remains the evidence shown to the user.

## Fusion example
A chunk ranked 2nd by BM25 and 5th by dense search receives:
1/(60+2) + 1/(60+5).
A chunk appearing in only one candidate list receives only that contribution. We combine the first 30 candidates per retriever by default, then show the top 5. We do not add the raw BM25 and cosine scores because their scales differ. RRF is an ordering score, not a probability of correctness.

Paper filtering happens before selecting each branch's top candidates. For a comparison, compare_papers retrieves k_each results independently from each selected paper; a normal multi-paper search does not guarantee balanced representation.

## Read and explain these functions
- tokenize and BM25.scores: what makes a technical term useful for keyword matching?
- HybridSearch.build: how do tokens become vectors and a saved index?
- HybridSearch._allowed: why filter before top-k selection?
- reciprocal_rank_fusion: why combine ranks instead of raw scores?
- HybridSearch.search: what do the returned source IDs and scores mean?
- retrieval_metrics: how does recall differ from reciprocal rank?

## What is not yet established
A hybrid implementation is not proof that it improves retrieval. The six demo questions are exploratory examples, not a frozen test benchmark. Do not report Recall@k/MRR without manually reviewed gold evidence. The evaluator requires reviewed=true, a matching corpus fingerprint, known gold chunk IDs, and an explicit answerable label. It reports average chunk Recall@k and MRR@k across answerable questions only. Refusal behavior is evaluated later in the complete RAG system.

The corpus remains provisional: section candidates have not all been reviewed. Some tables and appendices were conservatively excluded. Inspect sources before citing numeric results. There is no calibrated insufficient-evidence threshold here: dense search will return neighbors even for an unrelated question. Later, the answering layer must detect weak evidence and refuse unsupported answers.

## Persistence
Index manifests contain the corpus hash, model revision, chunk order, file hashes, dimensions, token-window information, build time and package versions. A stale or corrupted cache raises an error. After deliberate corpus edits, run engine.build(rebuild=True), then recheck benchmark source IDs.

The notebook exports a compact checkpoint containing code, text corpus, index and exploratory results but not the PDFs or downloaded model weights. Restore the original PDF checkpoint separately when working on extraction. Exported result scores and times are observations, not model accuracy.

## Sources
- BGE model card: https://huggingface.co/BAAI/bge-small-en-v1.5
- Sentence Transformers semantic search: https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html
- FAISS metric explanation: https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances

## Next milestone
Review returned passages and section boundaries; then connect a small open-weights LLM to the retrieved evidence with strict source citations and an insufficient-evidence fallback. Keep Phase 1 from-scratch Transformers and Phase 3 LoRA/QLoRA training on the project plan. This implementation addresses the hybrid-retrieval bonus feature; marks remain subject to the instructor's assessment.
