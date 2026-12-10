# BR35H E2AD Reproduction Results

## 1. Official Configuration Preserved
- **Repository Reference:** `https://github.com/TumCCC/E2AD` (pinned commit `6df38c7449aee9c7c7fea5187d9a1e992ef80dd6`, `e2ad_br35h.py`)
- **Architecture:** `E2AD(bn_pretrain=False)`, ResNet-50 ImageNet encoder (`51,107,116` total params), 2 independent `ResNetDecoder_SC` decoders, 4 PAM `SA` modules, TCCL (`alpha_aux=0.5`), `amap_reduction='max'`.
- **Hyperparameters:** `4000` exact optimizer updates (`128,000` total exposures ≈ `142.22×` per image; not epochs; note upstream `EDC_MS` off-by-one loop can run `4,001`), `batch_size=32`, `eval_batch_size=64`, `AdamW` (`lr=0.0005`, `lr_encoder=5e-05`, `wd=0.0001`, `clip=1.0`), `img_size=256`, `seed=0`, `amp=False`.

## 2. Leakage-Safe Protocol Adaptation (Distinct from Official Repo)
- Excluded `original/` entirely.
- Deterministic `90:10` split (`seed=0`) of prepared `train/NORMAL`: **`900` train NORMAL** + **`100` calibration NORMAL** (no gradients, no test involvement).
- Checkpoints saved every `100` updates solely for crash recovery; **no test or validation evaluation occurred during training** (`eval_during_training=False`).
- Fixed **95th-percentile** calibration threshold `τ = 0.213178` (`anomaly_score >= τ -> ABNORMAL`).
- Evaluated `final_checkpoint.pth` (`4,000` updates) **once** on `2,000` test images (`500` NORMAL, `1,500` ABNORMAL; no-skill AUPRC baseline = `0.75`). No test-based checkpoint selection or threshold sweep.

## 3. Hardware Adaptation
- **Execution Mode:** `strict` (`Strict official BR35H FP32 policy (AMP=False, global batch_size=32).`), `DataParallel=True`, `gpu_ids=[0, 1]`.
- **DataParallel BatchNorm Semantics:** With `bn_pretrain=False` across `2× T4`, `DataParallel` splits global `BS=32` across GPUs (`~16`/GPU) without `SyncBatchNorm`; each replica computes local micro-batch statistics and keeps replica-0 running buffers, so BatchNorm semantics are not identical to official single-GPU `BS=32` execution.
- **RAM Cache:** `chunked_uint8_ram_cache` (`0.549 GB`).

## 4. Results Summary (`n = 2,000`)
- **AUROC:** `99.5977%` | **AUPRC:** `99.8069%` (baseline `75.00%`)
- **Accuracy:** `85.2000%` | **Precision:** `99.6700%` | **Recall/Sensitivity:** `80.5333%` | **Specificity:** `99.2000%` | **F1:** `89.0855%`
- **Confusion Matrix:** `{'tn': 496, 'fp': 4, 'fn': 292, 'tp': 1208}`
