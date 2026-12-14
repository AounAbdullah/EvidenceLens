# Learn while building

## First session: retrieval before generation
Run the notebook on five papers. Inspect one abstract and one methods page against the PDF. Search a question and explain why a returned passage is relevant. Record a bad result too. You do not need to read 30 papers cover to cover today.

For each important function, answer: What enters? What leaves? What can fail? How would I check it? Modify one small parameter and predict the effect before running it.

### Five questions you should be able to answer now
1. What is a corpus? Our selected collection of research papers.
2. What is a chunk? A short passage stored with source metadata, small enough to retrieve and later fit in a model prompt.
3. Why preserve page and section? So we can locate evidence and distinguish methods from results.
4. Does downloading a paper train a model? No. Downloading, indexing and training are different operations.
5. What does BM25 do? It ranks passages using query-term frequency, term rarity and length normalization. It does not understand or generate an answer.

## Next milestones and acceptance gates
1. Corpus baseline (this release): source manifest, successful downloads, inspected extraction, reproducible search. Review reading order and fix section detection before scaling.
2. Dense + hybrid retrieval: add a small embedding model and FAISS; combine dense and BM25 rankings with reciprocal rank fusion. Evaluate dense-only vs hybrid with fixed corpus and queries. Test paper filters and balanced per-paper retrieval.
3. Base RAG: choose a small open-weights instruction model after checking available GPU memory. Pass retrieved chunks with IDs. Require citations and context-only answers. Calibrate abstention on a validation set. Invalid citations and weak evidence must not become confident answers.
4. Phase 1 in parallel: implement tokenization, attention, masks, embeddings, positions, FFNs, residuals and LayerNorm in PyTorch. Build all three variants, train on suitable scientific-abstract datasets, save validation/training curves and three examples per variant. Never substitute nn.Transformer for the required implementation.
5. PEFT: curate 300–400 initial examples with retrieved context and cited target answers; manually review validation data. Train a real adapter, log rank/alpha/modules/parameter fraction/loss and save checkpoints. Integrate it into the same RAG pipeline.
6. Bonus completion: hybrid search (+4), Streamlit/Gradio UI (+3), automated claim-to-source support verification (+3). Presence of a citation is not proof of support. Evaluate the verifier on human-labeled claims.
7. Evaluation and submission: freeze 40 test questions with reference evidence, compare baseline and adapted models under matched settings, inspect failures. Produce 4–6 page IEEE report, both 7–10 minute videos, and viva preparation. Confirm ambiguous grading/video wording with instructor.

## Evaluation specification (not generated test data)
Target: 15 single-paper questions, 10 comparisons, 5 synthesis requests, 10 missing-evidence/out-of-scope cases. Each entry needs question_id, question, selected paper IDs, reference answer, gold chunk IDs, question type and whether abstention is expected. Write these after the chunks are checked and frozen.

Reserve separate validation questions for retrieval settings and thresholds. Do not optimize on the final test set. Distinguish a valid ID from a genuinely supporting citation. Compare dense/base, hybrid/base, hybrid/adapter. Keep prompts/context budget/decoding consistent in the adapter comparison. Inspect unsupported claims, missed evidence, cross-paper conflation and false refusals. Report measured results even if adaptation does not improve them.

## Using AI coding assistants responsibly
Ask for one component and its explanation at a time. Run and inspect it before adding the next component. Keep an implementation log of your contributions, tests and fixes. Explain the real assistance used if the course requests disclosure. Never invent experiments or claim generated code was manually authored. Each member should understand and explain the code they contributed to and modified.

Useful coding prompt:
"Implement only [component] in this existing project. Explain its inputs, outputs and assumptions. Keep the code readable. Do not invent results or overwrite data. Show one failure case and how to verify it. Stop before adding unrelated features."

## Compute and persistence
Use Colab CPU for this first milestone. Use an available GPU for training after checking VRAM; free GPU type and availability are not guaranteed. Kaggle is a fallback, not a promise of a particular GPU. Save datasets, configs, adapters and logs outside the temporary runtime after every long job. Do not train a large model from scratch: only the three small teaching models are from scratch.
