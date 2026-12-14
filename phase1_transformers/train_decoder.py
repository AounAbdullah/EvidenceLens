"""Decoder-only (GPT-style) causal language model trained on arXiv abstracts (next-token prediction).

    python phase1_transformers/train_decoder.py [--epochs 10]
Uses the same train/val/test split of abstracts as the encoder.

Data preparation:
- every abstract becomes <bos> tokens <eos>;
- all of them are concatenated into one long stream;
- the stream is cut into blocks of max_len + 1 tokens.

The input is block[:-1] and the target is block[1:]: at every position, predict the next token.
The causal mask stops position i from seeing positions after i.

Writes results/decoder/: config.json, history.json, loss_curve.png, metrics.json, sanity_checks.md, tokenizer.json.
"""
import argparse
import math
import time
from collections import Counter

import torch

from common import RESULTS, arxiv_splits, batches, plot_curves, save_json, set_seed, warmup_cosine
from tokenizer import WordTokenizer
from transformer import DecoderLM, count_params, lm_loss

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()
CFG = dict(d_model=128, n_layers=3, n_heads=4, d_ff=512, max_len=128, dropout=0.1,
           batch_size=32, lr=1e-3, weight_decay=0.01, warmup=150, epochs=args.epochs, seed=args.seed,
           vocab_min_freq=3, vocab_max=6000, evals_per_epoch=4)
OUT = RESULTS / "decoder"; OUT.mkdir(parents=True, exist_ok=True)
set_seed(CFG["seed"])
torch.set_num_threads(6)

split = arxiv_splits()
tok = WordTokenizer.build([r["abstract"] for r in split["train"]], CFG["vocab_min_freq"], CFG["vocab_max"])
tok.save(OUT / "tokenizer.json")


def blocks_of(rows):
    stream = [t for r in rows for t in tok.encode(r["abstract"], add_bos=True, add_eos=True)]
    L = CFG["max_len"] + 1
    return [stream[i:i + L] for i in range(0, len(stream) - L + 1, L)], stream


data, streams = {}, {}
for k, v in split.items():
    data[k], streams[k] = blocks_of(v)
model = DecoderLM(len(tok), tok.pad_id, CFG["d_model"], CFG["n_layers"], CFG["n_heads"], CFG["d_ff"],
                  CFG["max_len"], CFG["dropout"])
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
steps_per_epoch = -(-len(data["train"]) // CFG["batch_size"])
total = steps_per_epoch * CFG["epochs"]
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, total, CFG["warmup"]))
eval_every = steps_per_epoch // CFG["evals_per_epoch"]

# Reference points for the loss: a uniform guess over the vocabulary, and a unigram (word-frequency) model.
uni = Counter(streams["train"])
n_tr = len(streams["train"])
unigram_val_ce = -sum(math.log((uni[t] + 1) / (n_tr + len(tok))) for t in streams["val"]) / len(streams["val"])
save_json({**CFG, "vocab_size": len(tok), "params": count_params(model),
           "blocks": {k: len(v) for k, v in data.items()}, "tokens": {k: len(v) for k, v in streams.items()},
           "unk_rate_val": streams["val"].count(tok.unk_id) / len(streams["val"])}, OUT / "config.json")
print(f"vocab {len(tok)}  params {count_params(model):,}  train blocks {len(data['train'])}  steps/epoch {steps_per_epoch}")


@torch.no_grad()
def evaluate(blocks):
    model.eval()
    tot, n = 0.0, 0
    for b in batches(blocks, 64, shuffle=False):
        x = torch.tensor(b)                      # [B, max_len + 1]
        logits = model(x[:, :-1])                # [B, T, V]
        tot += lm_loss(logits, x[:, 1:], tok.pad_id).item() * x[:, 1:].numel(); n += x[:, 1:].numel()
    model.train()
    return tot / n


history, best, step, run = [], float("inf"), 0, []
t0 = time.time()
model.train()
for ep in range(CFG["epochs"]):
    for b in batches(data["train"], CFG["batch_size"], shuffle=True, seed=CFG["seed"] + ep):
        x = torch.tensor(b)                      # [B, T+1]
        loss = lm_loss(model(x[:, :-1]), x[:, 1:], tok.pad_id)   # predict token t+1 from tokens 0..t
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        run.append(loss.item())
        if step % eval_every == 0 or step == total:
            vl = evaluate(data["val"])
            rec = {"step": step, "epoch": round(step / steps_per_epoch, 3), "train_loss": sum(run) / len(run),
                   "val_loss": vl, "val_ppl": math.exp(vl), "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec); run = []
            print(rec, flush=True)
            if vl < best:
                best = vl; torch.save(model.state_dict(), OUT / "model.pt")

save_json(history, OUT / "history.json")
plot_curves(history, OUT / "loss_curve.png", "Decoder-only LM on arXiv abstracts")
model.load_state_dict(torch.load(OUT / "model.pt"))
test_loss = evaluate(data["test"])
best_rec = min(history, key=lambda h: h["val_loss"])
metrics = {"test_loss": test_loss, "test_perplexity": math.exp(test_loss),
           "best_step": best_rec["step"], "best_val_loss": best_rec["val_loss"], "best_val_perplexity": math.exp(best_rec["val_loss"]),
           "uniform_baseline_perplexity": len(tok), "unigram_baseline_val_perplexity": math.exp(unigram_val_ce),
           "train_seconds": round(time.time() - t0, 1)}
save_json(metrics, OUT / "metrics.json")
print(metrics)

# ---- qualitative sanity checks: continuations of prompts (greedy and seeded top-k sampling)
g = torch.Generator().manual_seed(0)
lines = ["# Decoder-only LM: qualitative sanity checks", "",
         f"Best checkpoint by validation loss. Test perplexity {math.exp(test_loss):.1f}, "
         f"against {math.exp(unigram_val_ce):.0f} for a unigram (word-frequency) model and {len(tok)} for a uniform guess.",
         "Greedy = always the most likely next word; sampled = top-k 20, temperature 0.8, seed 0.", ""]
for prompt in ["in this paper, we propose", "convolutional neural networks", "large language models",
               "we evaluate our method on"]:
    ids = torch.tensor([tok.encode(prompt, add_bos=True)])
    greedy = tok.decode(model.generate(ids, 40, temperature=0, eos_id=tok.eos_id)[0, ids.size(1):].tolist())
    sampled = tok.decode(model.generate(ids, 40, temperature=0.8, top_k=20, eos_id=tok.eos_id, generator=g)[0, ids.size(1):].tolist())
    lines += [f"- Prompt: **{prompt}**", f"  - Greedy: ... {greedy}", f"  - Sampled: ... {sampled}", ""]

# Next-word check: the model should prefer a plausible word over an implausible one.
lines.append("## Next-word probabilities")
for ctx, cands in [("we propose a novel", ["method", "the", "of"]), ("state of the", ["art", "model", "and"]),
                   ("experimental results show that our", ["method", "results", "of"])]:
    with torch.no_grad():
        p = model(torch.tensor([tok.encode(ctx, add_bos=True)]))[0, -1].softmax(-1)
    lines.append(f"- \"{ctx} ___\": " + ", ".join(f"{c} {p[tok.stoi.get(c, tok.unk_id)]:.3f}" for c in cands))
(OUT / "sanity_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("done in", round(time.time() - t0, 1), "s")
