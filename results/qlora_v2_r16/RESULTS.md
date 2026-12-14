# QLoRA run `qlora_v2_r16`: measured results

Run on Colab Tesla T4, one session, no resume. Every number below is copied from the files in this folder.
The adapter weights (120 MB) are kept out of Git; their hashes are listed in `ADAPTER_SHA256.txt`
(`adapter_model.safetensors` sha256 `e2c77769…5d4c`).

## Setup (from `run_config.json`)
- Base model: Qwen/Qwen2.5-3B-Instruct @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`, 4-bit NF4 with double quantisation and fp16 compute.
- LoRA: r 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down. 29,933,568 trainable parameters.
  - That is about 0.97% of the 3.09 B parameters on the model card.
  - The logged 1.73% uses the 4-bit packed parameter count as its denominator, so do not quote it as the fraction of the model.
- Optimiser: AdamW, lr 2e-4, cosine schedule with 5% warmup.
- Batches: micro-batch 2 × gradient accumulation 8 (effective batch 16).
- Length: 3 epochs, 37 steps per epoch, 111 steps in total. Seed 42.
- Data: `datasets/v2`, 585 training and 65 validation rows. The sha256 hashes match the committed files.
  - All 650 rows match the frozen pipeline's chat template.
  - None were truncated or dropped (longest is 563 tokens).
  - Loss is computed on assistant tokens only (`data_report.json`).
- Versions: torch 2.14.1+cu130, transformers 5.6.0, peft 0.22.0, bitsandbytes 0.51.0, accelerate 1.16.0.

## Sanity check (`sanity/`)
The run overfits 8 rows, evaluated on those same 8 rows. Validation loss fell from 0.584 to 1.8e-5, so `sanity_pass` is true.

## Training (`log.jsonl`, `train_summary.json`, `loss_curve.png`)

| Step | Epoch | Validation loss |
|---|---|---|
| 10 | 0.27 | 0.456 |
| 20 | 0.54 | 0.440 |
| 30 | 0.81 | 0.392 |
| **37** | **1.00** | **0.391 (best: this adapter was kept)** |
| 40 | 1.08 | 0.399 |
| 50 | 1.35 | 0.525 |
| 74 | 2.00 | 0.533 |
| 111 | 3.00 | 0.596 |

- **Training loss by epoch:** 0.496, 0.118 and 0.020. After epoch 1 the model memorises the training set and validation loss rises. Choosing the checkpoint by validation loss alone keeps the end-of-epoch-1 adapter.
- **Runtime and memory:** 1,502.8 s (about 25 minutes) of training. Peak GPU memory was 5.78 GB of the T4's 15 GB.
- **Overflow:** there was one fp16 gradient overflow (non-finite gradient norm), at step 74. The GradScaler skipped that update. It came after the selected checkpoint.

## Validation generation (`val_generation.json`)
Both systems use the same NF4 base and greedy decoding with max_new_tokens 180. There are 65 rows: 43 answerable and 22 where the correct output is `INSUFFICIENT_EVIDENCE`.

| Metric | Base | Adapter |
|---|---|---|
| Refusal recall (correct refusals / 22) | 21/22 (0.955) | 21/22 (0.955) |
| Refusal precision | 0.618 (21/34) | 1.000 (21/21) |
| False refusals on answerable rows | 13/43 (0.302) | 0/43 (0.000) |
| Mean answer token-F1 vs reference | 0.403 | 0.695 |
| Format compliance | 1.0 | 1.0 |
| Generation time for 65 rows | 82.0 s | 181.8 s |

**Per-row changes**
- All 13 base false refusals become answers.
- The adapter's token-F1 is higher on 30 answerable rows and lower on none, using a 0.1 margin.
- Both systems fail on the same refusal row, index 53. The passages do not name Qwen-VL's language-model initialisation. Both systems invent the same circular answer ("Qwen-VL initialised from Qwen-VL"). Fine-tuning did not fix this hallucination; in the full pipeline the support checker is the safeguard for it.

## Caveats
- The validation rows come from the same templated instruction-data generator as the training rows. These are in-distribution results and do not show that the full RAG system improves. That evidence comes from the dev and test runs of the full pipeline (`phase3_peft/RAG_Eval_Colab.ipynb`).
- The adapter runs unmerged on top of the NF4 base, which made generation about 2.2× slower here.
- Validation was used to select the checkpoint. The reserved test questions were not used in any training decision.
