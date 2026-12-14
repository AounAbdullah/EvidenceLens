# Phase 1: minimal Transformers from scratch (Track 1 toy tasks)

There are three small Transformer variants, implemented directly in PyTorch:

| Variant | Task | Data |
|---|---|---|
| Encoder-only (BERT-style) | Classify an arXiv abstract as NLP / CV / ML | 4,500 arXiv abstracts from Jan 2023, 1,500 per primary category (cs.CL / cs.CV / cs.LG), split 80/10/10 stratified |
| Decoder-only (GPT-style) | Next-token language model on abstracts | The same abstract splits |
| Encoder–decoder (T5/BART-style) | Abstract → one-line TL;DR | SciTLDR-A (Cachola et al., 2020): 1,992 train / 619 dev / 618 test abstracts with author and reviewer TL;DRs |

`nn.Transformer`, `nn.MultiheadAttention` and PyTorch's fused attention are **not** used; a test enforces this.

## Files

| File | What it contains |
|---|---|
| `tokenizer.py` | Word-level tokenizer built from the training split: lower-case, words / numbers / punctuation; `<pad> <unk> <bos> <eos> <cls>` |
| `transformer.py` | Every building block: masks, token embedding (× √d), sinusoidal positional encoding, scaled dot-product attention, multi-head attention, FFN, pre-LayerNorm residual blocks, and the three models |
| `train_encoder.py`, `train_decoder.py`, `train_seq2seq.py` | One training script per variant. Each logs train and validation loss, keeps the best checkpoint by validation loss, evaluates on test and writes sanity checks |
| `common.py` | Data splits, batching, learning-rate schedule, plotting |
| `data/fetch_data.py` | Downloads the datasets. The downloaded files are committed. |
| `../tests/test_phase1.py` | Tests of the attention formula, masks, look-ahead, padding invariance, cross-attention shapes, and the absence of library attention |
| `results/<variant>/` | `config.json`, `history.json`, `loss_curve.png`, `metrics.json`, `sanity_checks.md`, `tokenizer.json` (checkpoints `model.pt` are not in Git) |

## Architecture (shapes: B batch, T length, d d_model, h heads, dk = d/h)

1. **Tokens → embeddings:** `[B,T]` → `[B,T,d]`, scaled by √d.
2. **Positional encoding:** a fixed sinusoidal `[T,d]` is added to the embeddings.
3. **Multi-head attention:**
   - Q, K and V are each a linear map to `[B,T,d]`, split into heads as `[B,h,T,dk]`.
   - The scores are `QKᵀ/√dk`, shape `[B,h,Tq,Tk]`.
   - Masked positions are set to the most negative float.
   - A softmax over the keys gives the weights, and `weights @ V` gives `[B,h,Tq,dk]`.
   - The heads are concatenated back to `[B,Tq,d]` and passed through an output linear layer.
4. **Masks:** boolean, where True means "may attend". There are three kinds:
   - Padding mask `[B,1,1,Tk]`: no query may attend to pad keys.
   - Causal mask `[1,1,T,T]`: lower-triangular, so position i sees only positions 0..i.
   - Decoder self-attention mask: causal AND padding.
5. **Block:** `x + Dropout(Attn(LN(x)))`, then `x + Dropout(FFN(LN(x)))`.
   - This is the pre-LayerNorm placement (as in GPT-2), which is more stable for small models trained from scratch.
   - The FFN is d → 4d → d with GELU.
6. **Encoder-decoder decoder block:**
   - masked self-attention over the target;
   - cross-attention, with queries from the target and keys/values from the encoder output, using the source padding mask;
   - an FFN.
7. **Model heads:**
   - The encoder classifier reads the final `<cls>` state.
   - The LM and the seq2seq output projection are tied to the embedding matrix.

All three models are within the handbook limits: d_model 128, 2–3 layers, 4 heads, max length 128–256.

## Reproduce (CPU is enough)

```bash
python phase1_transformers/data/fetch_data.py      # only if data/*.jsonl is missing
python -m pytest tests/test_phase1.py -q
python phase1_transformers/train_encoder.py --epochs 10
python phase1_transformers/train_decoder.py --epochs 10
python phase1_transformers/train_seq2seq.py --epochs 30
```

All scripts use seed 13. CPU results can differ slightly between machines and PyTorch versions.

## Results

All models were trained on CPU (Ryzen 5 5600, 6 threads). For each one, the checkpoint with the lowest validation loss was evaluated once on test. Loss curves are in `results/<variant>/loss_curve.png`, and qualitative checks are in `results/<variant>/sanity_checks.md`.

| Variant | Size | Train time | Best epoch (val) | Test result | Reference point |
|---|---|---|---|---|---|
| Encoder classifier | d 128, 2 layers, 4 heads, len 256; 1.42M params | 10.7 min | 3.0 | accuracy **0.898**, macro-F1 0.898 | majority class 0.333 |
| Decoder LM | d 128, 3 layers, 4 heads, context 128; 1.36M params (tied) | 13.7 min | 10.0 | perplexity **83.5** | unigram 544; uniform 6,000 |
| Encoder–decoder | d 128, 2+2 layers, 4 heads, src 256 / tgt 48; 1.95M params (tied) | 14.3 min (early-stopped at 18 of 30 epochs) | 13.0 | ROUGE-L F1 **0.230** (max over refs); 610/618 distinct outputs | copy first sentence ("lead-1") 0.251 |

### Encoder classifier
- **Confusion matrix** (rows are the gold label, columns the prediction; order NLP/CV/ML):

  | Gold \ Predicted | NLP | CV | ML |
  |---|---|---|---|
  | NLP | 140 | 1 | 9 |
  | CV | 3 | 139 | 8 |
  | ML | 6 | 19 | 125 |

- **Errors:** ML is the hardest class (F1 0.856) and is most often confused with CV. Many cs.LG papers are about images.
- **Overfitting:** validation loss rises after epoch 3 while training loss approaches 0 (1.4M parameters, 3,600 abstracts), so the checkpoint from epoch 3 was kept.

### Decoder LM
- **Perplexity:** 83.5 is 6.5× lower than a unigram model, so the model uses its context.
- **Next-word checks:**
  - after "state of the", the word "art" has probability 0.047, against <0.001 for "model";
  - after "experimental results show that our", "method" has 0.221.
- **Greedy decoding:** it falls into loops ("the <unk> of the <unk> ..."), the usual failure of greedy decoding with a small LM.
- **Top-k sampling:** it gives locally fluent but incoherent abstract-like text.
- **Vocabulary coverage:** 4.6% of validation tokens are `<unk>` (6k word vocabulary).

### Encoder–decoder (TL;DR)
- **Output quality:** the model writes topical, well-formed TL;DRs ("we propose a novel graph … model …" for a graph-translation paper). They are generic, and they score below simply copying the abstract's first sentence.
- **Why:** 1,992 training pairs are far too few to learn summarisation from scratch. Pretrained seq2seq models are trained on billions of tokens.
- **Training:** validation loss is lowest at epoch 13, and training stopped early at epoch 18.
- **Verdict:** this shows that the pipeline (cross-attention, teacher forcing, causal target mask, greedy decoding with an n-gram block) works end to end. It does not show useful summarisation quality.

### Debugging finding: embedding initialisation with weight tying (`results/_run1_default_init/`)
- **What went wrong:**
  - The first run used PyTorch's default `nn.Embedding` initialisation, N(0, 1).
  - The LM and the seq2seq model reuse that matrix as the output projection, so the initial logits had a standard deviation of about 11.
  - The first loss was about 128 instead of ln(V) ≈ 8.7.
- **Effect:**
  - The decoder only reached perplexity 464, barely better than unigram.
  - The seq2seq model produced only 2 distinct outputs for 618 test abstracts.
  - The untied encoder was unaffected (87.6% accuracy).
- **Fix:** initialise with std = d^-0.5, so that embeddings × √d have unit scale.
- **After the fix:** perplexity 83.5, 610 distinct TL;DRs, and the encoder also improved to 89.8%.

## References
- A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
- A. Karpathy, minGPT (github.com/karpathy/minGPT), for the pre-LN decoder layout and weight tying.
- A. Rush, "The Annotated Transformer" (Harvard NLP), for the encoder-decoder structure and the sinusoidal encoding.
- I. Cachola et al., "TLDR: Extreme Summarization of Scientific Documents," Findings of EMNLP 2020 (SciTLDR).
- arXiv API metadata (CC0).
