"""Encoder-decoder (T5/BART-style) model: scientific abstract -> one-line TL;DR (SciTLDR-A).

    python phase1_transformers/train_seq2seq.py [--epochs 30]

Training uses teacher forcing:
- the decoder input is <bos> + TL;DR and the target is TL;DR + <eos>;
- the causal mask prevents the decoder from seeing later target words;
- cross-attention lets every target position look at all non-pad source positions.

Every (abstract, TL;DR) pair in train is one example. Validation loss uses the first dev TL;DR.
Test ROUGE-L takes the maximum over all reference TL;DRs.

Writes results/seq2seq/: config.json, history.json, loss_curve.png, metrics.json, sanity_checks.md, tokenizer.json.
"""
import argparse
import re
import time

import torch

from common import DATA, RESULTS, batches, pad_batch, plot_curves, read_jsonl, save_json, set_seed, warmup_cosine
from tokenizer import WordTokenizer, split_words
from transformer import EncoderDecoder, count_params, lm_loss

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()
CFG = dict(d_model=128, n_enc=2, n_dec=2, n_heads=4, d_ff=512, src_max_len=256, tgt_max_len=48, dropout=0.15,
           batch_size=32, lr=7e-4, weight_decay=0.01, warmup=150, epochs=args.epochs, seed=args.seed,
           vocab_min_freq=2, vocab_max=8000, evals_per_epoch=1, no_repeat_ngram=3, decode="greedy")
OUT = RESULTS / "seq2seq"; OUT.mkdir(parents=True, exist_ok=True)
set_seed(CFG["seed"])
torch.set_num_threads(6)

raw = {s: read_jsonl(DATA / f"scitldr_{s}.jsonl") for s in ["train", "dev", "test"]}
tok = WordTokenizer.build([r["abstract"] for r in raw["train"]] + [t for r in raw["train"] for t in r["tldrs"]],
                          CFG["vocab_min_freq"], CFG["vocab_max"])
tok.save(OUT / "tokenizer.json")
src_ids = lambda text: tok.encode(text, add_eos=True, max_len=CFG["src_max_len"])
tgt_ids = lambda text: tok.encode(text, add_bos=True, add_eos=True, max_len=CFG["tgt_max_len"])
train = [(src_ids(r["abstract"]), tgt_ids(t)) for r in raw["train"] for t in r["tldrs"]]
val = [(src_ids(r["abstract"]), tgt_ids(r["tldrs"][0])) for r in raw["dev"]]

model = EncoderDecoder(len(tok), tok.pad_id, CFG["d_model"], CFG["n_enc"], CFG["n_dec"], CFG["n_heads"], CFG["d_ff"],
                       CFG["src_max_len"], CFG["dropout"])
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
steps_per_epoch = -(-len(train) // CFG["batch_size"])
total = steps_per_epoch * CFG["epochs"]
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, total, CFG["warmup"]))
eval_every = steps_per_epoch // CFG["evals_per_epoch"]
save_json({**CFG, "vocab_size": len(tok), "params": count_params(model),
           "examples": {"train_pairs": len(train), "dev": len(val), "test": len(raw["test"])}}, OUT / "config.json")
print(f"vocab {len(tok)}  params {count_params(model):,}  train pairs {len(train)}  steps/epoch {steps_per_epoch}")


def step_loss(b):
    src = pad_batch([s for s, _ in b], tok.pad_id)           # [B, Ts]
    tgt = pad_batch([t for _, t in b], tok.pad_id)           # [B, Tt + 1]
    logits = model(src, tgt[:, :-1])                         # decoder sees <bos> y1 .. y_{n}
    return lm_loss(logits, tgt[:, 1:], tok.pad_id)           # predicts y1 .. y_n <eos>


@torch.no_grad()
def evaluate(rows):
    model.eval()
    tot, n = 0.0, 0
    for b in batches(rows, 64, shuffle=False):
        k = sum(len(t) - 1 for _, t in b)
        tot += step_loss(b).item() * k; n += k
    model.train()
    return tot / n


history, best, step, run, patience = [], float("inf"), 0, [], 0
t0 = time.time()
model.train()
for ep in range(CFG["epochs"]):
    for b in batches(train, CFG["batch_size"], shuffle=True, seed=CFG["seed"] + ep):
        loss = step_loss(b)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        run.append(loss.item())
        if step % eval_every == 0 or step == total:
            vl = evaluate(val)
            rec = {"step": step, "epoch": round(step / steps_per_epoch, 3), "train_loss": sum(run) / len(run),
                   "val_loss": vl, "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec); run = []
            print(rec, flush=True)
            if vl < best:
                best, patience = vl, 0; torch.save(model.state_dict(), OUT / "model.pt")
            else:
                patience += 1
    if patience >= 5:                                         # early stop: 5 evaluations without improvement
        print("early stop at epoch", ep + 1); break

save_json(history, OUT / "history.json")
plot_curves(history, OUT / "loss_curve.png", "Encoder-decoder TL;DR (SciTLDR)")
model.load_state_dict(torch.load(OUT / "model.pt"))


def rouge_l(pred, ref):
    a, b = split_words(pred), split_words(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    p, r = lcs / len(a), lcs / len(b)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


first_sentence = lambda text: re.split(r"(?<=\.)\s+", text.strip())[0]
preds, scores, lead = [], [], []
for r in raw["test"]:
    out = model.greedy(torch.tensor([src_ids(r["abstract"])]), tok.bos_id, tok.eos_id, CFG["tgt_max_len"], CFG["no_repeat_ngram"])
    pred = tok.decode(out); preds.append(pred)
    scores.append(max(rouge_l(pred, t) for t in r["tldrs"]))
    lead.append(max(rouge_l(first_sentence(r["abstract"]), t) for t in r["tldrs"]))
best_rec = min(history, key=lambda h: h["val_loss"])
metrics = {"test_loss_first_ref": evaluate([(src_ids(r["abstract"]), tgt_ids(r["tldrs"][0])) for r in raw["test"]]),
           "test_rougeL_f1_max_over_refs": sum(scores) / len(scores),
           "lead1_baseline_rougeL_f1": sum(lead) / len(lead),
           "distinct_predictions": len(set(preds)), "n_test": len(preds),
           "best_step": best_rec["step"], "best_epoch": best_rec["epoch"], "best_val_loss": best_rec["val_loss"],
           "train_seconds": round(time.time() - t0, 1)}
save_json(metrics, OUT / "metrics.json")
save_json([{"id": r["id"], "prediction": p, "references": r["tldrs"], "rougeL": s} for r, p, s in zip(raw["test"], preds, scores)],
          OUT / "test_predictions.json")
print(metrics)

lines = ["# Encoder-decoder TL;DR: qualitative sanity checks", "",
         f"Best checkpoint by validation loss; greedy decoding, no repeated 3-grams. Test ROUGE-L {metrics['test_rougeL_f1_max_over_refs']:.3f} "
         f"(max over references) against {metrics['lead1_baseline_rougeL_f1']:.3f} for copying the abstract's first sentence. "
         f"{metrics['distinct_predictions']}/{len(preds)} test predictions are distinct.", ""]
order = sorted(range(len(scores)), key=lambda i: scores[i])
picks = [("highest ROUGE-L", order[-1]), ("median ROUGE-L", order[len(order) // 2]), ("lowest ROUGE-L", order[0]),
         ("first test item", 0), ("second test item", 1)]
for label, i in picks:
    r = raw["test"][i]
    lines += [f"## {label} ({r['id']})", f"- Abstract (start): \"{r['abstract'][:350]}...\"",
              f"- Model TL;DR: **{preds[i]}**", f"- Reference TL;DR: {r['tldrs'][0]}", f"- ROUGE-L: {scores[i]:.3f}", ""]
(OUT / "sanity_checks.md").write_text("\n".join(lines), encoding="utf-8")
print("done in", round(time.time() - t0, 1), "s")
