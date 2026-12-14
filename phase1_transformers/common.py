"""Shared helpers for the three Phase 1 training scripts: data splits, batching, LR schedule, logging, plots."""
import json
import math
import random
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
LABELS = ["NLP", "CV", "ML"]


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def arxiv_splits(seed=13):
    """Stratified 80/10/10 split of the arXiv abstracts (same split for the encoder and the decoder)."""
    rows = read_jsonl(DATA / "arxiv_abstracts.jsonl")
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for lab in LABELS:
        part = [r for r in rows if r["label"] == lab]
        rng.shuffle(part)
        n = len(part)
        out["train"] += part[: int(0.8 * n)]
        out["val"] += part[int(0.8 * n): int(0.9 * n)]
        out["test"] += part[int(0.9 * n):]
    for v in out.values():
        rng.shuffle(v)
    return out


def pad_batch(seqs, pad_id):
    """List of id lists -> LongTensor [B, max_len] right-padded with pad_id."""
    T = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (T - len(s)) for s in seqs], dtype=torch.long)


def batches(items, batch_size, shuffle, seed=None):
    idx = list(range(len(items)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), batch_size):
        yield [items[j] for j in idx[i:i + batch_size]]


def warmup_cosine(step, total, warmup):
    """LR multiplier: linear warm-up, then cosine decay to 10% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))


def plot_curves(history, path, title, ylabel="cross-entropy loss"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [h for h in history if "train_loss" in h]
    va = [h for h in history if "val_loss" in h]
    plt.figure(figsize=(6, 3.6))
    plt.plot([h["epoch"] for h in tr], [h["train_loss"] for h in tr], label="train (running mean)")
    plt.plot([h["epoch"] for h in va], [h["val_loss"] for h in va], "o-", label="validation")
    plt.xlabel("epoch"); plt.ylabel(ylabel); plt.title(title); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
