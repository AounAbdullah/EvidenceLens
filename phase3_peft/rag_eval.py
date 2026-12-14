"""Run the reconstructed baseline_v4 RAG pipeline with the base model or the base model + LoRA adapter.

Everything except the generator is identical between systems: retrieval, gate, evidence spans, prompt,
decoding (greedy, max_new_tokens=180), NLI support checker and thresholds.

  # 1. reproduction check on dev (base, fp16) against the frozen model-selection outputs
  python phase3_peft/rag_eval.py --split dev --system base --dtype float16 --out RUNS/rag_dev_base_fp16
  # 2. adapter on dev (selection / sanity, allowed to inform decisions)
  python phase3_peft/rag_eval.py --split dev --system adapter --adapter RUN/adapter_best --dtype float16 --out RUNS/rag_dev_adapter_fp16
  # 3. FINAL test run, once per system, after all decisions are frozen
  python phase3_peft/rag_eval.py --split test --system base --dtype float16 --out RUNS/rag_test_base_fp16 --final-test
  python phase3_peft/rag_eval.py --split test --system adapter --adapter RUN/adapter_best --dtype float16 --out RUNS/rag_test_adapter_fp16 --final-test

Per question a JSON file in the frozen output schema is written (existing files are skipped, so a crashed run resumes).
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "phase2_rag"))

import torch  # noqa: E402
from phase2_rag import rag_v4  # noqa: E402

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


class EvalGenerator:
    """Greedy generator: base model in fp16/bf16 or 4-bit NF4, optionally with a LoRA adapter on top."""
    wants_text = False

    def __init__(self, dtype: str, adapter: str | None, nf4: bool):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name, self.revision = BASE_MODEL, BASE_REVISION
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
        dt = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        kw = dict(revision=BASE_REVISION, device_map={"": 0})
        if nf4:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)
        try:
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dt, **kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dt, **kw)
        self.adapter_sha = None
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)  # unmerged LoRA; base weights untouched
            st = Path(adapter) / "adapter_model.safetensors"
            self.adapter_sha = hashlib.sha256(st.read_bytes()).hexdigest()
        self.model = model.eval()

    def count_tokens(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    @torch.no_grad()
    def generate(self, messages, max_new_tokens):
        text = messages if isinstance(messages, str) else rag_v4.render_chat(messages)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, pad_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        new = out[0, enc["input_ids"].shape[1]:]
        return (self.tokenizer.decode(new, skip_special_tokens=True), int(enc["input_ids"].shape[1]),
                int(new.shape[0]), round(time.perf_counter() - t0, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--system", choices=["base", "adapter"], required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--nf4", action="store_true", help="load the base in 4-bit NF4 (as during QLoRA training)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-test", action="store_true", help="required for --split test")
    a = ap.parse_args()
    if a.split == "test" and not a.final_test:
        sys.exit("Refusing to run the reserved test split without --final-test. Make all decisions on dev/validation first.")
    if a.system == "adapter" and not a.adapter:
        sys.exit("--adapter is required for --system adapter")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    qs = [q for q in json.load(open(ROOT / "evaluation/reviewed_questions_final.json", encoding="utf-8")) if q["split"] == a.split]
    engine = rag_v4.get_engine(str(ROOT))
    verifier = rag_v4.get_verifier(device="cuda" if torch.cuda.is_available() else "cpu")
    gen = EvalGenerator(a.dtype, a.adapter if a.system == "adapter" else None, a.nf4)
    system_cfg = {"system": a.system, "precision": ("nf4+" if a.nf4 else "") + a.dtype, "adapter": a.adapter,
                  "adapter_sha256": gen.adapter_sha, "split": a.split,
                  "pipeline": "baseline_v4 reconstruction (phase2_rag/rag_v4.py); retry prompt reconstructed, unverified"}
    lock = out / "RUN_INFO.json"
    if a.split == "test" and lock.exists() and json.loads(lock.read_text())["completed"]:
        sys.exit(f"{out} already holds a completed final test run. Do not rerun the test split for the same system.")
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for q in qs:
        f = out / f"{q['id']}.json"
        if f.exists():
            continue
        res = rag_v4.run_question(q["question"], gen, paper_ids=None, question_id=q["id"], engine=engine,
                                  verifier=verifier, config_extra=system_cfg)
        f.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(q["id"], res["status"], "|", res["answer"][:120])
    import importlib
    info = {**system_cfg, "completed": True, "questions": [q["id"] for q in qs], "wall_seconds_this_session": round(time.time() - t0, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0),
            "versions": {m: importlib.import_module(m).__version__ for m in ["torch", "transformers", "peft", "sentence_transformers"]
                         if importlib.util.find_spec(m)}}
    lock.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
