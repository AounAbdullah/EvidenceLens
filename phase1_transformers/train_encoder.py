"""Encoder-only (BERT-style) topic classifier: arXiv abstract -> NLP / CV / ML.

    python phase1_transformers/train_encoder.py [--epochs 8]
Writes results/encoder/: config.json, history.json, loss_curve.png, metrics.json, sanity_checks.md, tokenizer.json.
The model checkpoint (model.pt) is kept out of Git.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from common import LABELS, RESULTS, arxiv_splits, batches, pad_batch, plot_curves, save_json, set_seed, warmup_cosine
from tokenizer import WordTokenizer
from transformer import EncoderClassifier, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()
CFG = dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, max_len=256, dropout=0.1,
           batch_size=32, lr=5e-4, weight_decay=0.01, warmup=100, epochs=args.epochs, seed=args.seed,
           vocab_min_freq=2, vocab_max=8000, evals_per_epoch=4)
OUT = RESULTS / "encoder"; OUT.mkdir(parents=True, exist_ok=True)
set_seed(CFG["seed"])
torch.set_num_threads(6)

split = arxiv_splits()
tok = WordTokenizer.build([r["abstract"] for r in split["train"]], CFG["vocab_min_freq"], CFG["vocab_max"])
tok.save(OUT / "tokenizer.json")
enc = lambda rows: [(tok.encode(r["abstract"], add_cls=True, max_len=CFG["max_len"]), LABELS.index(r["label"])) for r in rows]
data = {k: enc(v) for k, v in split.items()}

model = EncoderClassifier(len(tok), len(LABELS), tok.pad_id, CFG["d_model"], CFG["n_layers"], CFG["n_heads"],
                          CFG["d_ff"], CFG["max_len"], CFG["dropout"])
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
steps_per_epoch = -(-len(data["train"]) // CFG["batch_size"])
total = steps_per_epoch * CFG["epochs"]
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, total, CFG["warmup"]))
eval_every = steps_per_epoch // CFG["evals_per_epoch"]
save_json({**CFG, "vocab_size": len(tok), "params": count_params(model),
           "split_sizes": {k: len(v) for k, v in data.items()}}, OUT / "config.json")
print(f"vocab {len(tok)}  params {count_params(model):,}  steps/epoch {steps_per_epoch}")


def to_tensors(b):
    return pad_batch([x for x, _ in b], tok.pad_id), torch.tensor([y for _, y in b])


@torch.no_grad()
def evaluate(rows):
    model.eval()
    loss_sum, n, preds = 0.0, 0, []
    for b in batches(rows, 64, shuffle=False):
        x, y = to_tensors(b)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item(); n += len(b)
        preds += logits.argmax(-1).tolist()
    model.train()
    return loss_sum / n, preds


history, best, step, run = [], float("inf"), 0, []
t0 = time.time()
model.train()
for ep in range(CFG["epochs"]):
    for b in batches(data["train"], CFG["batch_size"], shuffle=True, seed=CFG["seed"] + ep):
        x, y = to_tensors(b)                         # x [B, T], y [B]
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        run.append(loss.item())
        if step % eval_every == 0 or step == total:
            vl, vp = evaluate(data["val"])
            vacc = sum(p == y for p, (_, y) in zip(vp, data["val"])) / len(vp)
            rec = {"step": step, "epoch": round(step / steps_per_epoch, 3), "train_loss": sum(run) / len(run),
                   "val_loss": vl, "val_acc": vacc, "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec); run = []
            print(rec, flush=True)
            if vl < best:
                best = vl; torch.save(model.state_dict(), OUT / "model.pt"); rec["best"] = True

save_json(history, OUT / "history.json")
plot_curves(history, OUT / "loss_curve.png", "Encoder classifier (NLP/CV/ML)")

# ---- test evaluation with the best checkpoint (selected on validation loss)
model.load_state_dict(torch.load(OUT / "model.pt"))
tl, tp = evaluate(data["test"])
gold = [y for _, y in data["test"]]
conf = [[sum(1 for g, p in zip(gold, tp) if g == i and p == j) for j in range(3)] for i in range(3)]
per = {}
for i, lab in enumerate(LABELS):
    tp_ = conf[i][i]; fp = sum(conf[r][i] for r in range(3)) - tp_; fn = sum(conf[i]) - tp_
    pr, rc = tp_ / max(1, tp_ + fp), tp_ / max(1, tp_ + fn)
    per[lab] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / max(1e-9, pr + rc), 4)}
best_rec = min((h for h in history), key=lambda h: h["val_loss"])
metrics = {"test_loss": tl, "test_accuracy": sum(g == p for g, p in zip(gold, tp)) / len(gold),
           "macro_f1": round(sum(v["f1"] for v in per.values()) / 3, 4), "per_class": per,
           "confusion_matrix_rows_gold_cols_pred": {"labels": LABELS, "matrix": conf},
           "best_step": best_rec["step"], "best_val_loss": best_rec["val_loss"],
           "majority_baseline_accuracy": max(gold.count(i) for i in range(3)) / len(gold),
           "train_seconds": round(time.time() - t0, 1)}
save_json(metrics, OUT / "metrics.json")
print(metrics)

# ---- qualitative sanity checks: real test abstracts (correct and wrong) + hand-written inputs
model.eval()
lines = ["# Encoder classifier: qualitative sanity checks", "",
         "Model: best checkpoint (by validation loss). Probabilities are softmax over NLP / CV / ML.", ""]


def show(text, gold_label=None):
    with torch.no_grad():
        p = model(torch.tensor([tok.encode(text, add_cls=True, max_len=CFG["max_len"])])).softmax(-1)[0]
    pred = LABELS[int(p.argmax())]
    probs = ", ".join(f"{l} {p[i]:.2f}" for i, l in enumerate(LABELS))
    g = f" | gold **{gold_label}**" if gold_label else ""
    lines.extend([f"- Input: \"{text[:300]}{'...' if len(text) > 300 else ''}\"",
                  f"  - Predicted **{pred}** ({probs}){g}", ""])


test_rows = split["test"]
right = [r for r, p in zip(test_rows, tp) if LABELS[p] == r["label"]]
wrong = [r for r, p in zip(test_rows, tp) if LABELS[p] != r["label"]]
lines.append("## Test abstracts, one correct example per class")
for lab in LABELS:
    show(next(r for r in right if r["label"] == lab)["abstract"], lab)
lines.append("## Test abstracts the model got wrong (first three)")
for r in wrong[:3]:
    show(r["abstract"], r["label"])
lines.append("## Hand-written inputs")
for t in ["We fine-tune a multilingual language model for machine translation and question answering on low-resource languages.",
          "We propose a convolutional network for semantic segmentation of street scenes from camera images.",
          "We prove a convergence bound for stochastic gradient descent with adaptive step sizes on non-convex objectives."]:
    show(t)
(OUT / "sanity_checks.md").write_text("\n".join(lines), encoding="utf-8")
print("done in", round(time.time() - t0, 1), "s")
