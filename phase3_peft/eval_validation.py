"""Generate on the VALIDATION conversations with the base model and with adapter(s); score format/refusal/overlap.

This is the selection metric for adapters (the reserved test set is never used for selection).
Base and adapter run under the SAME 4-bit NF4 base weights and greedy decoding, so differences come from the adapter.

  python phase3_peft/eval_validation.py --data datasets/v2 --adapter RUN/adapter_best --out RUN/val_generation.json
"""
from __future__ import annotations

import argparse, json, re, string, time
from pathlib import Path

import torch

REFUSAL = "INSUFFICIENT_EVIDENCE"


def normalize(s: str) -> list[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return s.split()


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize(pred), normalize(ref)
    if not p or not r:
        return float(p == r)
    common = {}
    for t in p:
        common[t] = min(p.count(t), r.count(t))
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def format_ok(text: str) -> dict:
    """Mechanical format rules from the system prompt. Does NOT judge factual quality."""
    t = text.strip()
    if t == REFUSAL:
        return {"ok": True, "kind": "refusal"}
    problems = []
    if REFUSAL in t:
        problems.append("refusal_token_mixed_with_text")
    if len(t.split()) > 60:
        problems.append("over_60_words")
    if re.search(r"\[[^\]]*\]|\bP0\d\d\b|_E\d\d|_C\d{5}", t):
        problems.append("citation_or_id")
    if re.search(r"^\s*([-*•]|\d+\.)\s", t, flags=re.M) or "\n" in t:
        problems.append("list_or_multiline")
    if t.startswith("{") or t.startswith("```"):
        problems.append("json_or_code")
    if len(re.findall(r"[.!?](\s|$)", t)) > 1:
        problems.append("more_than_one_sentence")
    return {"ok": not problems, "kind": "answer", "problems": problems}


def score(rows: list[dict], preds: list[str]) -> dict:
    n_ref = sum(r["messages"][2]["content"] == REFUSAL for r in rows)
    tp = fp = fn = 0; f1s = []; fmt = 0
    for r, p in zip(rows, preds):
        gold_ref = r["messages"][2]["content"] == REFUSAL
        pred_ref = p.strip() == REFUSAL
        tp += gold_ref and pred_ref; fp += (not gold_ref) and pred_ref; fn += gold_ref and not pred_ref
        if not gold_ref:
            f1s.append(token_f1(p, r["messages"][2]["content"]) if not pred_ref else 0.0)
        fmt += format_ok(p)["ok"]
    n_ans = len(rows) - n_ref
    return {
        "n": len(rows), "n_answerable": n_ans, "n_refusal_gold": n_ref,
        "refusal_recall": tp / n_ref if n_ref else None,                     # gold refusals correctly refused
        "refusal_precision": tp / (tp + fp) if tp + fp else None,           # refusals that were warranted
        "false_refusal_rate": fp / n_ans if n_ans else None,                 # answerable rows wrongly refused
        "answer_token_f1_mean": sum(f1s) / len(f1s) if f1s else None,        # lexical overlap only, not correctness
        "format_compliance": fmt / len(rows),
    }


@torch.no_grad()
def generate_all(model, tok, rows: list[dict], max_new_tokens: int = 180) -> tuple[list[str], float]:
    model.eval(); outs = []; t0 = time.time()
    for r in rows:
        prompt = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return outs, time.time() - t0


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from train_qlora import BASE_MODEL, BASE_REVISION, load_tokenizer
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter", action="append", default=[], help="adapter dir; repeat to compare several")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-base", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(Path(args.data) / "validation.jsonl", encoding="utf-8") if l.strip()]
    tok = load_tokenizer()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, quantization_config=bnb,
                                                device_map={"": 0}, dtype=torch.float16)
    result = {"data": args.data, "precision": "4-bit NF4 base for every system", "decoding": "greedy, max_new_tokens=180",
              "systems": {}}
    if not args.skip_base:
        preds, secs = generate_all(base, tok, rows)
        result["systems"]["base_nf4"] = {"metrics": score(rows, preds), "seconds": secs, "predictions": preds}
        print("base_nf4", json.dumps(result["systems"]["base_nf4"]["metrics"]))
    for a in args.adapter:
        model = PeftModel.from_pretrained(base, a)
        preds, secs = generate_all(model, tok, rows)
        result["systems"][f"adapter:{a}"] = {"metrics": score(rows, preds), "seconds": secs, "predictions": preds}
        print(a, json.dumps(result["systems"][f"adapter:{a}"]["metrics"]))
        base = model.unload()  # remove adapter layers before loading the next one
    result["targets"] = [r["messages"][2]["content"] for r in rows]
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
