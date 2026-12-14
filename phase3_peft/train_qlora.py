"""QLoRA fine-tuning of Qwen2.5-3B-Instruct for EvidenceLens (Colab Tesla T4).

Plain PyTorch loop, kept short so that every step can be explained:
  1. Render each conversation with the model's own chat template.
  2. Compute loss ONLY on assistant tokens (prompt tokens get label -100).
  3. Load the base model in 4-bit NF4, train LoRA adapters in fp32, run forward passes in fp16 autocast.
  4. Evaluate validation loss on a schedule, keep the best adapter by VALIDATION loss.
  5. Save resumable checkpoints (adapter, optimizer, scheduler, scaler, RNG, step) to persistent storage.

Usage (Colab):
  python phase3_peft/train_qlora.py --data datasets/v2 --out /content/drive/MyDrive/EvidenceLens/runs/qlora_v2 [--resume]
  python phase3_peft/train_qlora.py --data datasets/v2 --out /tmp/sanity --sanity     # tiny overfit check
  python phase3_peft/train_qlora.py --data datasets/v2 --out /tmp/x --inspect-only    # template/masking/length report
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, platform, random, shutil, sys, time
from pathlib import Path

import torch

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"  # same revision as the frozen baseline
SYSTEM_PROMPT_SHA256 = "29145892ebd73b8d64f14a7357576aa8f29e35a5da8b16db52a10cc1f4f7b303"
REFUSAL = "INSUFFICIENT_EVIDENCE"

DEFAULTS = dict(
    seed=42,
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lr=2e-4, weight_decay=0.0, warmup_ratio=0.05, epochs=3,
    micro_batch=2, grad_accum=8,           # effective batch 16
    max_len=2048,                          # sequences longer than this are DROPPED and reported, never truncated
    eval_every=10, max_grad_norm=1.0,
    gradient_checkpointing=True,
)


# ----------------------------------------------------------------------------- utilities
def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np; np.random.seed(seed)
    except ImportError:
        pass


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def versions() -> dict:
    out = {"python": platform.python_version(), "torch": torch.__version__}
    for name in ["transformers", "peft", "bitsandbytes", "accelerate", "numpy"]:
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
        out["cuda"] = torch.version.cuda
    return out


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- tokenization + masking
def encode_example(tok, messages: list[dict], max_len: int) -> dict | None:
    """Return input_ids/labels with loss only on the assistant answer and its closing <|im_end|>.

    ids = tokens(prompt_text) + tokens(answer + "<|im_end|>"), where prompt_text is the chat template of
    (system, user) plus the generation prompt: exactly the string the RAG pipeline feeds at inference, so the
    model is trained on the same token boundary it sees when generating. The trailing newline that the template
    adds after <|im_end|> is not trained. `boundary_consistent` records whether this equals tokenizing the
    full templated conversation in one go (it should for Qwen2.5).
    """
    assert [m["role"] for m in messages] == ["system", "user", "assistant"], "expected system/user/assistant"
    prompt_text = tok.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(messages, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template: full conversation does not start with the generation prompt")
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    a_ids = tok(messages[2]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if a_ids[-1] != tok.convert_tokens_to_ids("<|im_end|>"):
        raise ValueError("<|im_end|> is not a single special token")
    ids = p_ids + a_ids
    f_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids, "prompt_len": len(p_ids),
            "prompt_sha256": sha256_text(prompt_text), "boundary_consistent": f_ids[: len(ids)] == ids}


def manual_prompt(messages: list[dict]) -> str:
    """The exact string used by the frozen baseline_v4 pipeline (verified against 83 saved prompt hashes)."""
    s, u = messages[0]["content"], messages[1]["content"]
    return f"<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"


def inspect_dataset(tok, rows: dict[str, list[dict]], max_len: int, report_path: Path | None) -> dict:
    """Template, masking, length and truncation report. Raises on any structural problem."""
    report = {"max_len": max_len, "splits": {}}
    for split, data in rows.items():
        lens, ans_lens, dropped, template_ok, boundary_ok = [], [], [], 0, 0
        for i, r in enumerate(data):
            msgs = r["messages"]
            if sha256_text(msgs[0]["content"]) != SYSTEM_PROMPT_SHA256:
                raise ValueError(f"{split}[{i}] system prompt differs from the frozen pipeline prompt")
            json.loads(msgs[1]["content"])  # user payload must be the pipeline's JSON
            if tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True) == manual_prompt(msgs):
                template_ok += 1
            enc = encode_example(tok, msgs, max_len=10**9)
            boundary_ok += enc["boundary_consistent"]
            if len(enc["input_ids"]) > max_len:
                dropped.append(i)
            lens.append(len(enc["input_ids"]))
            ans_lens.append(sum(1 for x in enc["labels"] if x != -100))
        lens_sorted = sorted(lens)
        report["splits"][split] = {
            "rows": len(data),
            "template_matches_frozen_pipeline": template_ok,
            "token_boundary_consistent": boundary_ok,
            "tokens_min": lens_sorted[0], "tokens_median": lens_sorted[len(lens) // 2],
            "tokens_p95": lens_sorted[int(0.95 * (len(lens) - 1))], "tokens_max": lens_sorted[-1],
            "answer_tokens_max": max(ans_lens), "answer_tokens_mean": round(sum(ans_lens) / len(ans_lens), 1),
            "dropped_over_max_len": dropped,
        }
    # Show one masked example so a human can confirm that only the answer carries loss.
    ex = rows["train"][0]["messages"]
    enc = encode_example(tok, ex, max_len=10**9)
    trained = tok.decode([t for t, l in zip(enc["input_ids"], enc["labels"]) if l != -100])
    report["masking_example"] = {"assistant_target": ex[2]["content"], "decoded_loss_tokens": trained,
                                 "prompt_tokens": enc["prompt_len"], "loss_tokens": len(enc["input_ids"]) - enc["prompt_len"]}
    if trained.replace("<|im_end|>", "") != ex[2]["content"]:
        raise ValueError(f"masking check failed: {trained!r} != {ex[2]['content']!r}")
    if report_path:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):  # right padding; padded positions carry no loss and no attention
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


# ----------------------------------------------------------------------------- model
def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_qlora_model(cfg: dict):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    kw = dict(revision=BASE_REVISION, quantization_config=bnb, device_map={"": 0})
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16, **kw)
    except TypeError:  # older transformers uses torch_dtype
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, **kw)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
    if cfg["gradient_checkpointing"]:
        model.config.use_cache = False
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    # LoRA weights in fp32 for stable optimizer updates; the frozen 4-bit base stays quantized.
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, {"trainable_params": trainable, "total_params_as_loaded": total,
                   "trainable_fraction": trainable / total,
                   "note": "total counts 4-bit packed base weights as stored; see also base_param_count"}


@torch.no_grad()
def evaluate_loss(model, data: list[dict], pad_id: int, bs: int) -> float:
    """Token-weighted mean cross-entropy over assistant tokens of the validation set."""
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for i in range(0, len(data), bs):
        b = collate(data[i:i + bs], pad_id)
        b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        shift_logits = logits[:, :-1].float(); shift_labels = b["labels"][:, 1:]
        loss = torch.nn.functional.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                                                 shift_labels.reshape(-1), ignore_index=-100, reduction="sum")
        tot_loss += loss.item(); tot_tok += int((shift_labels != -100).sum())
    model.train()
    return tot_loss / max(tot_tok, 1)


def batch_loss(model, b: dict) -> tuple[torch.Tensor, int]:
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    shift_logits = logits[:, :-1].float(); shift_labels = b["labels"][:, 1:]
    n_tok = int((shift_labels != -100).sum())
    loss_sum = torch.nn.functional.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                                                 shift_labels.reshape(-1), ignore_index=-100, reduction="sum")
    return loss_sum, n_tok


# ----------------------------------------------------------------------------- checkpointing
def save_checkpoint(out: Path, tag: str, model, tok, opt, sched, scaler, state: dict) -> Path:
    d = out / "checkpoints" / tag
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp); tok.save_pretrained(tmp)
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                "rng": {"python": random.getstate(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all()}, "state": state}, tmp / "trainer_state.pt")
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)  # atomic-ish: a crash mid-save never leaves a half-written "latest"
    (out / "checkpoints" / "LATEST").write_text(tag, encoding="utf-8")
    return d


def load_checkpoint(out: Path, model, opt, sched, scaler) -> dict | None:
    latest = out / "checkpoints" / "LATEST"
    if not latest.exists():
        return None
    d = out / "checkpoints" / latest.read_text(encoding="utf-8").strip()
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(str(d / "adapter_model.safetensors")))
    ck = torch.load(d / "trainer_state.pt", weights_only=False)
    opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
    random.setstate(ck["rng"]["python"]); torch.set_rng_state(ck["rng"]["torch"]); torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
    print(f"Resumed from {d} at optimizer step {ck['state']['step']}")
    return ck["state"]


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train.jsonl and validation.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sanity", action="store_true", help="overfit 8 training rows for 30 steps")
    ap.add_argument("--inspect-only", action="store_true")
    ap.add_argument("--config", help="JSON file overriding DEFAULTS")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))
    if args.sanity:
        cfg.update(epochs=30, micro_batch=2, grad_accum=1, eval_every=5, warmup_ratio=0.0, lr=2e-4)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    data_dir = Path(args.data)
    raw = {"train": read_jsonl(data_dir / "train.jsonl"), "validation": read_jsonl(data_dir / "validation.jsonl")}
    if args.sanity:
        raw = {"train": raw["train"][:8], "validation": raw["train"][:8]}  # same rows: loss must fall towards 0

    tok = load_tokenizer()
    report = inspect_dataset(tok, raw, cfg["max_len"], out / "data_report.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.inspect_only:
        return

    enc = {s: [e for e in (encode_example(tok, r["messages"], cfg["max_len"]) for r in rows) if e is not None]
           for s, rows in raw.items()}
    model, pinfo = load_qlora_model(cfg)
    print(pinfo)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_micro = math.ceil(len(enc["train"]) / cfg["micro_batch"])
    steps_per_epoch = math.ceil(n_micro / cfg["grad_accum"])  # one optimizer step per accumulation group
    total_steps = steps_per_epoch * cfg["epochs"]
    warm = int(cfg["warmup_ratio"] * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda")

    state = {"step": 0, "best_val": float("inf"), "best_step": None, "history": []}
    if args.resume:
        state = load_checkpoint(out, model, opt, sched, scaler) or state

    run_info = {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "config": cfg, "params": pinfo,
                "data": {"dir": str(data_dir), "train_rows": len(enc["train"]), "validation_rows": len(enc["validation"]),
                         "sha256": {f: file_sha(data_dir / f) for f in ["train.jsonl", "validation.jsonl"]}},
                "quantization": "bitsandbytes 4-bit NF4, double quant, fp16 compute", "versions": versions(),
                "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "sanity": args.sanity}
    (out / "run_config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    model.train(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(state["step"] // steps_per_epoch, cfg["epochs"]):
        order = list(range(len(enc["train"])))
        random.Random(cfg["seed"] + epoch).shuffle(order)  # deterministic per epoch, also after resume
        micro = [order[i:i + cfg["micro_batch"]] for i in range(0, len(order), cfg["micro_batch"])]
        groups = [micro[i:i + cfg["grad_accum"]] for i in range(0, len(micro), cfg["grad_accum"])]
        assert len(groups) == steps_per_epoch
        for gi in range(state["step"] - epoch * steps_per_epoch, len(groups)):
            g = groups[gi]
            n_tok = sum(sum(1 for x in enc["train"][j]["labels"][1:] if x != -100) for mb in g for j in mb)
            loss_report = 0.0
            for mb in g:
                b = {k: v.cuda() for k, v in collate([enc["train"][j] for j in mb], tok.pad_token_id).items()}
                loss_sum, _ = batch_loss(model, b)
                loss = loss_sum / n_tok          # token-weighted mean over the whole accumulation group
                scaler.scale(loss).backward(); loss_report += loss.item()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).item()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            state["step"] += 1
            rec = {"step": state["step"], "epoch": epoch + (gi + 1) / len(groups), "train_loss": loss_report,
                   "lr": sched.get_last_lr()[0], "grad_norm": gnorm, "elapsed_s": round(time.time() - t0, 1),
                   "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            last = state["step"] == total_steps
            if state["step"] % cfg["eval_every"] == 0 or gi == len(groups) - 1 or last:
                rec["val_loss"] = evaluate_loss(model, enc["validation"], tok.pad_token_id, cfg["micro_batch"])
                if rec["val_loss"] < state["best_val"]:
                    state["best_val"], state["best_step"] = rec["val_loss"], state["step"]
                    if not args.sanity:
                        save_checkpoint(out, "best", model, tok, opt, sched, scaler, dict(state))
            state["history"].append(rec); print(json.dumps(rec))
            with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if not args.sanity and (state["step"] % cfg["eval_every"] == 0 or gi == len(groups) - 1):
                save_checkpoint(out, "last", model, tok, opt, sched, scaler, dict(state))

    summary = {"best_val_loss": state["best_val"], "best_step": state["best_step"], "final_step": state["step"],
               "train_seconds_this_session": round(time.time() - t0, 1),
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), **pinfo}
    if args.sanity:
        h = [r for r in state["history"] if "val_loss" in r]
        summary["sanity_first_val"], summary["sanity_last_val"] = h[0]["val_loss"], h[-1]["val_loss"]
        summary["sanity_pass"] = h[-1]["val_loss"] < 0.2 * h[0]["val_loss"]
    else:
        best = out / "checkpoints" / "best"
        final = out / "adapter_best"
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(best, final, ignore=shutil.ignore_patterns("trainer_state.pt"))
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
