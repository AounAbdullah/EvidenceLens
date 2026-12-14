"""Phase 1 correctness tests: attention maths, causal masking, padding masking, cross-attention shapes.

    python -m pytest tests/test_phase1.py -q
"""
import math
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase1_transformers"))
from tokenizer import WordTokenizer  # noqa: E402
from transformer import (DecoderLM, EncoderClassifier, EncoderDecoder, MultiHeadAttention, causal_mask,  # noqa: E402
                         decoder_self_mask, padding_mask, scaled_dot_product_attention)

PAD = 0
torch.manual_seed(0)


def test_attention_matches_formula():
    q, k, v = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 7, 8), torch.randn(2, 4, 7, 8)
    out, w = scaled_dot_product_attention(q, k, v)
    ref_w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(8), dim=-1)
    assert out.shape == (2, 4, 5, 8) and w.shape == (2, 4, 5, 7)
    assert torch.allclose(w, ref_w, atol=1e-6) and torch.allclose(out, ref_w @ v, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 5), atol=1e-6)


def test_mask_shapes_and_values():
    ids = torch.tensor([[5, 6, 7, PAD], [5, PAD, PAD, PAD]])
    assert padding_mask(ids, PAD).shape == (2, 1, 1, 4)
    c = causal_mask(4)[0, 0]
    assert c.tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    m = decoder_self_mask(ids, PAD)
    assert m.shape == (2, 1, 4, 4) and not m[0, 0, 2, 3] and not m[1, 0, 3, 1] and m[1, 0, 3, 0]


def test_masked_keys_get_zero_weight():
    mha = MultiHeadAttention(16, 4, dropout=0.0).eval()
    x = torch.randn(1, 5, 16)
    ids = torch.tensor([[3, 4, 5, PAD, PAD]])
    mha(x, x, padding_mask(ids, PAD))
    assert mha.last_weights[..., 3:].abs().max() < 1e-6


def test_decoder_lm_has_no_lookahead():
    m = DecoderLM(50, PAD, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_len=16).eval()
    a = torch.randint(5, 50, (1, 10))
    b = a.clone(); b[0, 6:] = torch.randint(5, 50, (4,))         # change only the future (positions 6..9)
    la, lb = m(a), m(b)
    assert torch.allclose(la[0, :6], lb[0, :6], atol=1e-5)          # outputs at positions 0..5 are unchanged
    assert not torch.allclose(la[0, 6:], lb[0, 6:])


def test_encoder_ignores_padding():
    m = EncoderClassifier(50, 3, PAD, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_len=32).eval()
    ids = torch.tensor([[4, 10, 11, 12]])
    padded = torch.tensor([[4, 10, 11, 12, PAD, PAD, PAD, PAD, PAD]])
    assert torch.allclose(m(ids), m(padded), atol=1e-5)


def test_seq2seq_masks_and_cross_attention():
    m = EncoderDecoder(60, PAD, d_model=32, n_enc=2, n_dec=2, n_heads=4, d_ff=64, max_len=32).eval()
    src = torch.randint(5, 60, (2, 12)); src[1, 8:] = PAD
    tgt = torch.randint(5, 60, (2, 7))
    logits = m(src, tgt)
    assert logits.shape == (2, 7, 60)
    assert m.dec[0].cross_attn.last_weights.shape == (2, 4, 7, 12)          # [B, h, Tt, Ts]
    assert m.dec[0].cross_attn.last_weights[1, ..., 8:].abs().max() < 1e-6  # padded source never attended
    tgt2 = tgt.clone(); tgt2[:, 4:] = torch.randint(5, 60, (2, 3))         # future target tokens changed
    assert torch.allclose(logits[:, :4], m(src, tgt2)[:, :4], atol=1e-5)
    src2 = torch.cat([src, torch.full((2, 5), PAD)], dim=1)               # extra source padding
    assert torch.allclose(logits, m(src2, tgt), atol=1e-5)


def test_tokenizer_roundtrip_and_unk():
    tok = WordTokenizer.build(["We propose a model.", "We propose a new model, called X."], min_freq=1)
    ids = tok.encode("We propose a model.", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids) == "we propose a model."
    assert tok.encode("zebra")[0] == tok.unk_id


def test_no_library_transformer_layers():
    src = (ROOT / "phase1_transformers/transformer.py").read_text(encoding="utf-8")
    code = re.sub(r'"""[\s\S]*?"""', "", src)
    for banned in ["nn.Transformer", "nn.MultiheadAttention", "scaled_dot_product_attention(q, k, v, attn_mask"]:
        assert banned not in code
    assert "F.scaled_dot_product_attention" not in code
