"""Minimal Transformer building blocks and the three model variants, written from scratch in PyTorch.

nn.Transformer, nn.TransformerEncoder*, nn.MultiheadAttention and F.scaled_dot_product_attention are not used.
The design follows "Attention Is All You Need" (Vaswani et al., 2017), with the pre-LayerNorm placement used
in GPT-2 and minGPT.

Shape notation used in comments:
  B = batch size, T = sequence length (Tq queries, Tk keys), d = d_model, h = heads, dk = d / h, V = vocab size.

Masks are boolean, True = "may attend", and broadcast to the attention scores [B, h, Tq, Tk].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- masks
def padding_mask(ids, pad_id):
    """ids [B, T] -> [B, 1, 1, T]: every query may attend to non-pad keys only."""
    return (ids != pad_id)[:, None, None, :]


def causal_mask(T, device=None):
    """[1, 1, T, T] lower-triangular: query i may attend to keys 0..i (no look-ahead)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


def decoder_self_mask(ids, pad_id):
    """Causal AND padding mask for decoder self-attention: [B, 1, T, T]."""
    return padding_mask(ids, pad_id) & causal_mask(ids.size(1), ids.device)


# ----------------------------------------------------------------------------- embeddings
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, pad_id):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # PyTorch's default N(0, 1) init is too large when this matrix is also the output projection (weight tying):
        # initial logits had std ~11 and the first loss was ~128 instead of ln(V) ~ 8.7, and training stalled
        # (results/_run1_default_init). std = d^-0.5 gives unit-scale inputs after the sqrt(d) scaling below.
        nn.init.normal_(self.emb.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.scale = math.sqrt(d_model)

    def forward(self, ids):                      # [B, T] -> [B, T, d]
        return self.emb(ids) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(pos / 10000^(2i/d)). Fixed, not learned."""

    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                                      # [max_len, 1]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # [d/2]
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)                                                # [max_len, d]
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                        # x [B, T, d]
        if x.size(1) > self.pe.size(0):
            raise ValueError(f"sequence length {x.size(1)} > max_len {self.pe.size(0)}")
        return self.drop(x + self.pe[: x.size(1)])


# ----------------------------------------------------------------------------- attention
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """q [B,h,Tq,dk], k [B,h,Tk,dk], v [B,h,Tk,dk], mask broadcastable to [B,h,Tq,Tk].
    Returns output [B,h,Tq,dk] and attention weights [B,h,Tq,Tk]."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))          # [B,h,Tq,Tk]
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)   # blocked keys -> ~0 after softmax
    weights = scores.softmax(dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.wq, self.wk, self.wv = (nn.Linear(d_model, d_model) for _ in range(3))
        self.wo = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_weights = None                 # kept for inspection / tests

    def split(self, x):                          # [B, T, d] -> [B, h, T, dk]
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        """x_q [B,Tq,d] gives queries; x_kv [B,Tk,d] gives keys and values (x_kv is x_q for self-attention)."""
        q, k, v = self.split(self.wq(x_q)), self.split(self.wk(x_kv)), self.split(self.wv(x_kv))
        out, self.last_weights = scaled_dot_product_attention(q, k, v, mask, self.drop)   # [B,h,Tq,dk]
        B, _, Tq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.h * self.dk)               # concat heads -> [B,Tq,d]
        return self.wo(out)


class FeedForward(nn.Module):
    """Position-wise FFN: d -> d_ff -> d, applied to every position independently."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):                        # [B, T, d] -> [B, T, d]
        return self.net(x)


# ----------------------------------------------------------------------------- blocks
class EncoderBlock(nn.Module):
    """Self-attention + FFN, each wrapped as x + Dropout(Sublayer(LayerNorm(x))) (pre-LN residual).
    Used by the encoder (padding mask) and by the decoder-only LM (causal + padding mask)."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):                  # x [B, T, d]
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))
        return x + self.drop(self.ffn(self.ln2(x)))


class DecoderBlock(nn.Module):
    """Encoder-decoder decoder block: masked self-attention, cross-attention to the encoder output, FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, self_mask, cross_mask):
        """y [B,Tt,d] target states; memory [B,Ts,d] encoder output;
        self_mask [B,1,Tt,Tt] causal+pad; cross_mask [B,1,1,Ts] source padding."""
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, self_mask))
        y = y + self.drop(self.cross_attn(self.ln2(y), memory, cross_mask))   # queries: target, keys/values: source
        return y + self.drop(self.ffn(self.ln3(y)))


# ----------------------------------------------------------------------------- models
class EncoderClassifier(nn.Module):
    """BERT-style: [CLS] + tokens -> encoder blocks -> final state of [CLS] -> linear -> class logits."""

    def __init__(self, vocab_size, n_classes, pad_id, d_model=128, n_layers=2, n_heads=4, d_ff=512, max_len=256, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids):                      # ids [B, T], ids[:, 0] = <cls>
        mask = padding_mask(ids, self.pad_id)    # [B,1,1,T]
        x = self.pos(self.embed(ids))            # [B,T,d]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln(x)[:, 0])       # [CLS] state [B,d] -> logits [B, n_classes]


class DecoderLM(nn.Module):
    """GPT-style causal language model. The output projection is tied to the token embedding."""

    def __init__(self, vocab_size, pad_id, d_model=128, n_layers=3, n_heads=4, d_ff=512, max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight          # weight tying

    def forward(self, ids):                      # ids [B, T] -> logits [B, T, V]
        mask = decoder_self_mask(ids, self.pad_id)            # [B,1,T,T]
        x = self.pos(self.embed(ids))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln(x))

    @torch.no_grad()
    def generate(self, ids, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        """ids [1, T0]. temperature=0 -> greedy. Keeps only the last max_len tokens as context."""
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_len:])[:, -1]      # [1, V], next-token logits
            logits[:, self.pad_id] = float("-inf")
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = logits.topk(top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and nxt.item() == eos_id:
                break
        return ids


class EncoderDecoder(nn.Module):
    """T5/BART-style seq2seq with a shared vocabulary: shared embedding, tied output projection."""

    def __init__(self, vocab_size, pad_id, d_model=128, n_enc=2, n_dec=2, n_heads=4, d_ff=512, max_len=256, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.enc = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_enc))
        self.dec = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_dec))
        self.ln_enc, self.ln_dec = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.emb.weight

    def encode(self, src):                       # src [B, Ts] -> memory [B, Ts, d], src_mask [B,1,1,Ts]
        src_mask = padding_mask(src, self.pad_id)
        x = self.pos(self.embed(src))
        for blk in self.enc:
            x = blk(x, src_mask)
        return self.ln_enc(x), src_mask

    def decode(self, tgt_in, memory, src_mask):  # tgt_in [B, Tt] (starts with <bos>) -> logits [B, Tt, V]
        y = self.pos(self.embed(tgt_in))
        self_mask = decoder_self_mask(tgt_in, self.pad_id)
        for blk in self.dec:
            y = blk(y, memory, self_mask, src_mask)
        return self.out(self.ln_dec(y))

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy(self, src, bos_id, eos_id, max_len=48, no_repeat_ngram=3):
        """Greedy decoding for one source [1, Ts]. Optionally blocks any repeated n-gram (a common decoding rule)."""
        self.eval()
        memory, src_mask = self.encode(src)
        out = [bos_id]
        for _ in range(max_len):
            logits = self.decode(torch.tensor([out], device=src.device), memory, src_mask)[0, -1]
            logits[self.pad_id] = float("-inf")
            if no_repeat_ngram and len(out) >= no_repeat_ngram:
                prefix = tuple(out[-(no_repeat_ngram - 1):])
                for i in range(len(out) - no_repeat_ngram + 1):
                    if tuple(out[i:i + no_repeat_ngram - 1]) == prefix:
                        logits[out[i + no_repeat_ngram - 1]] = float("-inf")
            nxt = int(logits.argmax())
            out.append(nxt)
            if nxt == eos_id:
                break
        return out[1:]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lm_loss(logits, targets, pad_id):
    """Cross-entropy over all non-pad target positions. logits [B,T,V], targets [B,T]."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id)
