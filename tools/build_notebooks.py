"""Generate the Colab notebooks from plain cell lists (keeps notebooks reviewable as code)."""
import json, sys
from pathlib import Path

def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        out.append(c)
    return {"cells": out, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}

COMMON_SETUP = [
("code", r'''
# 1. GPU check: Runtime > Change runtime type > T4 GPU
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import torch; assert torch.cuda.is_available(), "No GPU: switch the runtime to T4"
print(torch.__version__, torch.cuda.get_device_name(0))
'''),
("code", r'''
# 2. Mount Google Drive (the one manual step: approve the Google sign-in pop-up).
#    Upload EvidenceLens_colab_bundle.zip to  MyDrive/EvidenceLens/  beforehand.
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/EvidenceLens'
import os; os.makedirs(DRIVE, exist_ok=True); print(os.listdir(DRIVE))
'''),
("code", r'''
# 3. Unpack the project bundle into /content/EvidenceLens (fresh copy each session).
!rm -rf /content/EvidenceLens && unzip -q -o "$DRIVE/EvidenceLens_colab_bundle.zip" -d /content/
%cd /content/EvidenceLens
!ls
'''),
("code", r'''
# 4. Dependencies. transformers is pinned to the version used for the frozen baseline (5.6.0).
#    peft / bitsandbytes / accelerate are resolved by pip and their exact versions are recorded below.
!pip -q install "transformers==5.6.0" peft bitsandbytes accelerate
import importlib, json
vers = {m: importlib.import_module(m).__version__ for m in ["torch","transformers","peft","bitsandbytes","accelerate"]}
print(vers); json.dump(vers, open(f"{DRIVE}/env_versions_train.json","w"), indent=2)
!pip freeze > "$DRIVE/pip_freeze_train.txt"
'''),
]

train = [
("markdown", r'''
# EvidenceLens: QLoRA fine-tuning of Qwen2.5-3B-Instruct (Colab T4)

**What this notebook does.** It trains a LoRA adapter on the EvidenceLens instruction dataset. The base model is loaded in 4-bit NF4 (QLoRA), loss is computed only on the assistant answer, the best adapter is kept by **validation** loss, and every checkpoint is saved to Google Drive so a disconnected session can resume.

**Files needed in `MyDrive/EvidenceLens/`:** `EvidenceLens_colab_bundle.zip` (made locally with `python tools/make_colab_bundle.py`).

**Run order:** cells 1–4 (setup), 5 (data checks, about 1 min), 6 (sanity overfit, about 3 min), 7 (full training: about 25–40 min on a T4, an estimate to be replaced by the logged time), 8 (curves), 9 (validation generation: base vs adapter).

If the runtime disconnects during cell 7, rerun cells 1–4 and then cell 7 again: `--resume` continues from the last checkpoint on Drive.
'''),
*COMMON_SETUP,
("code", r'''
# 5. Data checks with the real tokenizer: chat template = frozen pipeline prompt, loss masking, token lengths, truncation.
import os
DATA = "datasets/v2" if os.path.exists("datasets/v2/train.jsonl") else "datasets/v1"
if DATA.endswith("v1"):
    print("WARNING: audited v2 dataset not in this bundle. v1 may be used for cells 5-6 (mechanics only), NOT for cell 7.")
RUN = f"{DRIVE}/runs/qlora_{DATA.split('/')[-1]}_r16"
!python phase3_peft/train_qlora.py --data $DATA --out $RUN --inspect-only
'''),
("code", r'''
# 6. Sanity check: overfit 8 training rows. Validation = the same rows, so loss must collapse (pass = final < 20% of first).
!python phase3_peft/train_qlora.py --data $DATA --out /content/sanity --sanity
print(open("/content/sanity/train_summary.json").read())
!cp -r /content/sanity "$DRIVE/runs/sanity_{DATA.split('/')[-1]}"
'''),
("code", r'''
# 7. Full training (resumable). Logs, checkpoints, best adapter and summary are written to Drive.
assert DATA.endswith("v2"), "Full training must use the audited dataset (datasets/v2). Upload the newer bundle."
!python phase3_peft/train_qlora.py --data $DATA --out "$RUN" --resume
'''),
("code", r'''
# 8. Loss curves (train loss per optimizer step, validation loss at eval points).
import json, matplotlib.pyplot as plt
log = [json.loads(l) for l in open(f"{RUN}/log.jsonl")]
# keep the last record per step (a resumed run may repeat steps after the last checkpoint)
by_step = {r["step"]: r for r in log}; log = [by_step[s] for s in sorted(by_step)]
plt.figure(figsize=(7,4))
plt.plot([r["step"] for r in log], [r["train_loss"] for r in log], label="train (assistant tokens)")
v = [r for r in log if "val_loss" in r]
plt.plot([r["step"] for r in v], [r["val_loss"] for r in v], "o-", label="validation")
plt.xlabel("optimizer step"); plt.ylabel("cross-entropy"); plt.legend(); plt.title("QLoRA Qwen2.5-3B: loss")
plt.tight_layout(); plt.savefig(f"{RUN}/loss_curve.png", dpi=160); plt.show()
print(open(f"{RUN}/train_summary.json").read())
'''),
("code", r'''
# 9. Validation generation: base (NF4) vs adapter (NF4 base + LoRA), greedy. Selection metric; NOT the test set.
!python phase3_peft/eval_validation.py --data $DATA --adapter "$RUN/adapter_best" --out "$RUN/val_generation.json"
import json; r = json.load(open(f"{RUN}/val_generation.json"))
for k, s in r["systems"].items(): print(k, json.dumps(s["metrics"], indent=1))
'''),
]


rag_eval = [
("markdown", r'''
# EvidenceLens: base vs fine-tuned model inside the same RAG pipeline (Colab T4)

Runs the reconstructed baseline_v4 pipeline (`phase2_rag/rag_v4.py`, replay-verified against 60 saved runs) with
(a) the original Qwen2.5-3B-Instruct and (b) the same model plus the trained LoRA adapter. Retrieval, evidence spans,
prompt, greedy decoding and the NLI support checker are identical; only the generator differs.

**Order matters (test-set hygiene):** dev reproduction check, then dev adapter run, then freeze decisions, then **one** final test run per system.

**Files needed in `MyDrive/EvidenceLens/`:** `EvidenceLens_colab_bundle.zip` and the trained run folder `runs/qlora_v2_r16/adapter_best/`.
'''),
*COMMON_SETUP,
("code", r'''
# 5. Retrieval/verifier versions used by the frozen baseline
!pip -q install "sentence-transformers==6.3.0" "faiss-cpu==1.10.0"
ADAPTER = f"{DRIVE}/runs/qlora_v2_r16/adapter_best"
RUNS = f"{DRIVE}/rag_runs"
import os; print("adapter present:", os.path.exists(ADAPTER))
'''),
("code", r'''
# 6. Reproduction check on the 10 DEV questions: base model, fp16. Compare with the frozen model-selection run.
#    Attempt-1 prompts are byte-identical, so identical generations confirm the precision/kernels match the frozen run.
!python phase3_peft/rag_eval.py --split dev --system base --dtype float16 --out "$RUNS/dev_base_fp16"
!python tools/eval/repro_check.py "$RUNS/dev_base_fp16" frozen/model_selection/Qwen__Qwen2.5-3B-Instruct
# If most generations differ, try bfloat16 (rerun this cell with --dtype bfloat16 into dev_base_bf16) and keep the
# precision that reproduces the frozen outputs for EVERY later run.
'''),
("code", r'''
# 7. Adapter on the same DEV questions, same precision.
DTYPE = "float16"   # set to the precision chosen in cell 6
!python phase3_peft/rag_eval.py --split dev --system adapter --adapter "$ADAPTER" --dtype $DTYPE --out "$RUNS/dev_adapter_$DTYPE"
'''),
("code", r'''
# 8. FINAL TEST RUN: once per system, after the adapter and all settings are frozen. Do not iterate on these results.
!python phase3_peft/rag_eval.py --split test --system base --dtype $DTYPE --out "$RUNS/test_base_$DTYPE" --final-test
!python phase3_peft/rag_eval.py --split test --system adapter --adapter "$ADAPTER" --dtype $DTYPE --out "$RUNS/test_adapter_$DTYPE" --final-test
!python tools/eval/repro_check.py "$RUNS/test_base_$DTYPE" frozen/baseline_3b
'''),
("code", r'''
# 9. Optional (time permitting): same comparison with the 4-bit NF4 base, i.e. the precision used during QLoRA training.
# !python phase3_peft/rag_eval.py --split test --system base --nf4 --dtype float16 --out "$RUNS/test_base_nf4" --final-test
# !python phase3_peft/rag_eval.py --split test --system adapter --nf4 --adapter "$ADAPTER" --dtype float16 --out "$RUNS/test_adapter_nf4" --final-test
!cd "$DRIVE" && zip -qr rag_runs.zip rag_runs && ls -la rag_runs.zip
'''),
]
Path("phase3_peft/QLoRA_Train_Colab.ipynb").write_text(json.dumps(nb(train), indent=1), encoding="utf-8")
Path("phase3_peft/RAG_Eval_Colab.ipynb").write_text(json.dumps(nb(rag_eval), indent=1), encoding="utf-8")
print("notebooks written")
