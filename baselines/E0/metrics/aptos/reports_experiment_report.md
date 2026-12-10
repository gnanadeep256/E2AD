# APTOS 2019 EA2D Anomaly Detection Experiment Report

## 1. Provenance & Dataset Integrity
- **Paper:** Anomaly Detection in Medical Images Using Encoder-Attention-2Decoders Reconstruction (IEEE Transactions on Medical Imaging, Vol. 44, No. 8, Aug 2025)
- **Official Repository Reference:** https://github.com/TumCCC/E2AD (`6df38c7449aee9c7c7fea5187d9a1e992ef80dd6`)
- **Verified Dataset Root:** `/kaggle/input/datasets/gnanadeepthatavarthi/aptos-dataset/APTOS`
- **Prepared Split Verification (`original/train.csv`, n=3,662):**
  - Train NORMAL prepared: `1,000` (grade 0) -> deterministic `90:10` split (`SEED=0`): **`900` train NORMAL** + **`100` calibration NORMAL**.
  - Test NORMAL: **`805`** (grade 0) | Test ABNORMAL: **`1,857`** (grades 1–4) | Total Held-Out Test: **`2,662`**.
  - Competition unlabeled `original/test_images/` (`1,928` images): **Excluded** from training, calibration, and testing.
  - All IDs cross-verified against `original/train.csv`; train, calibration, and test ID sets are strictly disjoint.

## 2. EA2D Architecture & Fundus Preprocessing
- **Model:** `E2AD` with ImageNet-pretrained ResNet-50 encoder (`bn_pretrain=False` matching official APTOS baseline), two independent `ResNetDecoder_SC` decoders (`51,107,116` total trainable params), 4 PAM `SA` modules (`1024`/`512` channels), TCCL loss (`alpha_aux=0.5`), and `amap_reduction='max'`.
- **Preprocessing (RGB Fundus-Preserving):** RGB retained (never grayscale), deterministic bilinear resize preserving aspect ratio + symmetric `(0, 0, 0)` letterbox pad to `256×256` (no retinal cropping, no CLAHE), followed by ImageNet normalization. Identical across train, calibration, and test.

## 3. Training Configuration, Exposures & Hardware Telemetry
- **Execution Mode:** `strict` (`amp=False`)
- **Optimizer / LRs / Clip:** `AdamW`, `lr_encoder=1e-05`, `lr_decoder=0.0005`, `weight_decay=0.0001`, `grad_clip=1.0`
- **Iteration Semantics & Repeated Exposure:** `1200` optimizer updates (matching official `e2ad_aptos.py` `1,200` updates) at global `batch_size=32` = `38,400` total image exposures on `900` unique NORMAL training images (~`42.67×` mean exposures per image; NOT 1,200 epochs). Checkpoint cadence matches `num_eval_iter=50` (`checkpoint_freq=50`).
- **Hardware & Multi-GPU:** `gpu_count=2`, `data_parallel=True`, `gpu_ids=[0, 1]`, peak GPU stats: `[{'gpu': 0, 'alloc_mb': 639.2, 'reserved_mb': 8064.0, 'peak_mb': 7708.8}, {'gpu': 1, 'alloc_mb': 16.2, 'reserved_mb': 7948.0, 'peak_mb': 7296.1}]`.
- **RAM Caching:** `status=ram_cache_active`, actual uint8 cache `0.671 GB` (vs. `2.68 GB` float32), budget `13.91 GB` of `27.82 GB` effective available RAM, build time `296.49s`.
- **Training Duration:** `1321.17s` (`22.02 min`), final loss `0.2151`, best training-objective loss `0.1985` at update `1182`.

## 4. Normal-Only Calibration & Held-Out Test Evaluation (n=2,662)
- **Calibration Methodology:** `checkpoints/final.pth` scored on the `100` reserved calibration NORMAL images; frozen threshold set to the **95th percentile** (`τ = 0.281987`). Rule: `predicted_label = 1 (ABNORMAL) if anomaly_score >= frozen_threshold else 0 (NORMAL)`.
- **Overall Held-Out Test Metrics (Single Pass, No Test Leakage):**

| Metric | Value |
|---|---:|
| AUROC | 97.5862% |
| AUPRC / Average Precision | 98.8541% |
| Accuracy | 92.9376% |
| Precision | 97.1203% |
| Recall / Sensitivity | 92.6225% |
| Specificity | 93.6646% |
| F1-Score | 94.8181% |
| Confusion Matrix [TN / FP / FN / TP] | [754 / 51 / 137 / 1720] |

## 5. Per-Original-Grade Breakdown
| Grade | Label | Count | Mean Score | Std | Min | Max | Detection Rate @ τ | AUROC vs Test NORMAL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | No DR (NORMAL) | 805 | 0.2331 | 0.0312 | 0.1731 | 0.4103 | 6.34% | Reference |
| 1 | Mild (G1) | 370 | 0.3309 | 0.0586 | 0.2051 | 0.4842 | 77.30% | 93.66% |
| 2 | Moderate (G2) | 999 | 0.3779 | 0.0585 | 0.2331 | 0.5743 | 95.60% | 98.44% |
| 3 | Severe (G3) | 193 | 0.3903 | 0.0528 | 0.2554 | 0.5581 | 98.96% | 99.17% |
| 4 | Proliferative (G4) | 295 | 0.3696 | 0.0486 | 0.2206 | 0.5340 | 97.63% | 98.59% |

## 6. Protocol Safeguards vs. Official Repository & Paper Differences
1. **APTOS-Specific Hyperparameters Preserved (`e2ad_aptos.py`):** Uses `num_train_iter = 1200`, `num_eval_iter = 50` cadence, `batch_size = 32`, `eval_batch_size = 64`, `AdamW` (`lr_decoder = 5e-4`, `lr_encoder = 1e-5`, `weight_decay = 1e-4`), `grad_clip = 1.0`, `img_size = 256`, `num_workers = 4` (Linux/Kaggle), `seed = 0`, `AMP = False`, and `E2AD(bn_pretrain=False)` — distinct from OCT2017's `2000` / `100` / `bn_pretrain=True`.
2. **Methodological Calibration Split (`900` vs. `1,000`):** Carved out `100` NORMAL images (`10%`) for normal-only threshold calibration rather than training on all `1,000` NORMAL images.
3. **Held-Out Test Protocol (No Periodic Test Evaluation or F1 Sweep):** Unlike official `e2ad_aptos.py` (which evaluates the 2,662 test images every 50 steps to save `best_auc.pth` and selects threshold via `return_best_thr` on test predictions), this notebook leaves the 2,662 test set strictly untouched during training, uses `final.pth` (iter `1,200`), and freezes `τ` at the 95th percentile of calibration NORMAL scores.
4. **RGB Letterbox Preprocessing:** Uses aspect-ratio-preserving `256×256` letterbox resize + pad rather than warp `Resize` + `CenterCrop`.
5. **Binary Anomaly AUROC vs. 5-Class QWK:** Binary anomaly detection metrics must not be compared directly with APTOS competition quadratic weighted kappa (QWK).
6. **Hardware Nondeterminism:** Despite `cudnn.deterministic=True`, exact bit-for-bit reproducibility across CUDA kernels/atomics (e.g., `F.interpolate` bilinear backward) is not guaranteed across hardware drivers.
