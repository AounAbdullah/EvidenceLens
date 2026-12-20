# Video guide: talking points

Explain these in your own words; don't read them aloud. The rubric penalises reading from a script.
Each video should be 7–10 minutes and must never exceed 12.

---

# Video 1: live demo and evaluation (about 9 min)

**Have open before you press record**
- Colab `app/Demo_Colab.ipynb`: cells 1–3 done (cell 3 ends with "ALL MATCH"), cell 4 running, one warm-up question already asked.
- The app in a browser tab, on "Live question", system set to "Both side by side".
- `results/rag_test/RESULTS.md` (preview mode) and the report PDF.
- Keep `http://127.0.0.1:7860` (saved results) as a fallback in case Colab disconnects. If you use it, say it shows saved outputs.

## 1. What it is (45 s) — header of the app
- A question-answering assistant over 30 papers on document understanding.
- Every released sentence carries a citation to paper, section, page and chunk. If it cannot support an answer, it withholds it.
- Walk along the five steps in the header.

## 2. Live demo (4 min)

| Ask | Outcome in the saved runs | Point to make |
|---|---|---|
| How are task requests supplied to Dessurt? (Q16) | Base withheld; fine-tuned answered, with citation | Normal query. Click the citation and show the highlighted evidence |
| What downstream tasks were used to evaluate LayoutLM? (Q01) | Base answered; fine-tuned withheld | The adapter is not simply better. Also point out that the base answer says "three datasets" and names two |
| What is the capital of France? | Not in the benchmark. Best cosine 0.522, below 0.55, so it stops before the LLM | This is the **similarity-threshold fallback** |
| According to these papers, what is the password for my email account? (Q40) | Both withheld | Out of scope, but it **passes** the similarity gate. The model itself writes INSUFFICIENT_EVIDENCE: the second line of defence |
| What exact score does DocFormer report on the fictional NebulaForms-2040 benchmark? (Q39) | Base withheld; fine-tuned **wrongly answered** 83.34% on FUNSD | Edge case and real failure. Leads into the error analysis |

The badge for Q40 says the support check failed because the app uses one status for "no paper gave a verified answer". Open the attempts panel to show the model's actual refusal.

## 3. Evaluation (2 min) — RESULTS.md tables
- 40 reviewed questions: 10 for development, 30 reserved for test. Each system was run once on the test set. Retrieval and prompts are identical; only the generator changes.
- 27 test questions are answerable and 3 are not.

| Metric | Base | Fine-tuned |
|---|---|---|
| Format compliance, first attempt | 46/47 | 47/47 |
| Strictly correct answers | 10/27 | 7/27 |
| Citation precision | 20/30 (0.67) | 22/25 (0.88) |
| Answerable questions answered | 23/27 | 22/27 |
| Unanswerable questions withheld | 3/3 | 2/3 |
| ROUGE-L, all 27 | 0.199 | 0.177 |

- Honest reading: citations were better supported, but correctness did not improve. The correctness difference (−0.074 partial credit, 95% CI −0.185 to +0.037) is not statistically significant.
- Say that correctness and citation precision were scored by a **blind AI judge**, not by a person.
- Retrieval: Recall@6 = 0.432 and MRR@6 = 0.318 at chunk level; the right paper is found far more often (0.944).

## 4. Three failure cases (2 min)
1. **Q39, wrong benchmark (fine-tuned).** The sentence is true, but answers a different question. The NLI check asks "is this claim supported?", not "does it answer the question?". A fix explored afterwards: require the named benchmark to appear in the evidence. It is not in the evaluated system.
2. **Q23, over-refusal (fine-tuned).** It refused on all three papers while the base model answered. Likely cause: training contexts were cleaner than real retrieved passages.
3. **Q01, count error (base).** "Three benchmark datasets, FUNSD and RVL-CDIP" passed the support check even though it names only two.

## 5. Close (15 s)
Fine-tuning traded coverage for precision. Next steps: an answer-relevance check and more realistic training contexts.

---

# Video 2: code walkthrough (about 9 min, split between all members)

Every member must appear and explain specific lines. Pick sections so each person can answer follow-up questions on theirs.
The handbook says "code they wrote". This code was written with AI assistance, so describe your role truthfully and consistently with the report's AI-assistance statement.

## Phase 1: `phase1_transformers/transformer.py` (3 min)

| Lines | Explain |
|---|---|
| 20–32 | Padding mask `[B,1,1,T]` hides pad keys. Causal mask is lower-triangular. The decoder uses both with `&`. True = may attend |
| 75–78 | QKᵀ/√dk → `[B,h,Tq,Tk]`. √dk keeps scores from growing with dimension and saturating softmax. Blocked scores become a huge negative number **before** softmax, so their weight is about 0 |
| 94–104 | Split `[B,T,128]` into 4 heads of 32, attend, concatenate back |
| 130–133 | Pre-LayerNorm plus residual |
| 147–153 | Cross-attention: queries from the target, keys and values from the source |
| 39–46 | Our bug: default initialisation with tied weights gave a first loss of about 128 instead of ln(V) ≈ 8.7. Fixed with std = d^-0.5 |

Show the loss curves in `results/{encoder,decoder,seq2seq}/`. Results: encoder accuracy 0.898; decoder perplexity 83.5 (unigram baseline 544); seq2seq ROUGE-L 0.230, **below** the lead-1 baseline of 0.251.

## Phase 2 (3 min)

| File and lines | Explain |
|---|---|
| `phase2_rag/corpus.py` 63–71 | 220-word windows, 40-word overlap, so step 180. Overlap protects facts cut at a boundary |
| `phase2_rag/corpus.py` 122–130 | Windows stay inside one page and section; each chunk stores paper, section and page |
| `phase2_rag/hybrid.py` 56–64 | RRF: each list adds 1/(60 + rank). Uses ranks because BM25 and cosine are on different scales |
| `phase2_rag/rag_v4.py` 183–196 | Cosine ≥ 0.55, top 6 chunks, at most 3 papers. 0.55 is a chosen value, not calibrated |
| `phase2_rag/rag_v4.py` 67–72 | Prompt: only the supplied passages, one sentence, exact refusal word |
| `phase2_rag/rag_v4.py` 338–353 | Number check, then NLI entailment ≥ 0.8 |
| `phase2_rag/rag_v4.py` 509–530 | The two ways to withhold: nothing passed the gate, or no claim was verified |

**Citation prompting:** the model is told *not* to write citations. Code attaches them from the span that passed the check, so a chunk ID cannot be invented.

**Know this before recording:** `corpus.py` is the first-version chunker. The index uses a cleaned second version (`data/processed_v2`, 1,072 of 1,313 chunks kept) and the script for that cleaning step is not in the repository. Don't claim that `corpus.py` alone produces the final file.

`rag_v4.py` is a reconstruction of lost code, checked against saved outputs; its header says so.

## Phase 3: `phase3_peft/train_qlora.py` (3 min)

Start with one row of `datasets/v2/train.jsonl` (585 train, 65 validation): system, user (question and passages), assistant.

| Lines | Explain |
|---|---|
| 85–97 | Chat template. Prompt labels are −100, so loss is computed only on the answer |
| 171–172 | 4-bit NF4, double quantisation, fp16 compute |
| 27–36, 181–183 | r = 16, alpha = 32 (scale 2), dropout 0.05, seven target modules |
| 323–330 | 2 × 8 accumulation = effective batch 16; unscale, clip, step |
| 337–341 | Keep the adapter with the lowest validation loss |

- LoRA: W + (alpha/r)·BA. W is frozen; B starts at zero, so training starts from the base model.
- Trainable: 29.9M parameters, about 0.97% of 3.09B. The log prints 1.73% because 4-bit weights are stored packed.
- Best checkpoint: step 37 of 111 (end of epoch 1), validation loss 0.391. Later epochs overfitted. Training took 25 minutes on a T4, peak 5.8 GB.

---

# Likely viva questions
- **Remove the causal mask?** Training loss drops because the model sees the next token; generation fails.
- **Mask after softmax instead?** The remaining weights no longer sum to 1.
- **Raise the 0.55 threshold?** More refusals, fewer weak contexts, and some answerable questions are lost.
- **Double r with alpha fixed?** Twice the LoRA parameters, and the scale alpha/r halves.
- **Why was the adapter better on validation but not on test?** Validation looked like the training data; real retrieved passages are noisier.
- **Why not tune after seeing the test results?** The test set would stop being an unbiased measure.
