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

RESULTS_PLACEHOLDER

## References
- A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
- A. Karpathy, minGPT (github.com/karpathy/minGPT), for the pre-LN decoder layout and weight tying.
- A. Rush, "The Annotated Transformer" (Harvard NLP), for the encoder-decoder structure and the sinusoidal encoding.
- I. Cachola et al., "TLDR: Extreme Summarization of Scientific Documents," Findings of EMNLP 2020 (SciTLDR).
- arXiv API metadata (CC0).
