# ISIC 2018 EA2D Reproduction Experiment Report

## 1. Experiment & Dataset Provenance
- **Title:** ISIC 2018 EA2D (Encoder-Attention-2Decoders) Anomaly Detection Reproduction
- **Dataset Source Path:** `/kaggle/input/datasets/gnanadeepthatavarthi/isic-2k18`
- **Actual Counts Observed:** `train/NORMAL = 6705`, `test/NORMAL = 123`, `test/ABNORMAL = 70`, `total = 6898` (matches reference `6705/123/70`: `True`)
- **Audit Summary:** extensions `{'.jpg': 6898}`, zero-byte `0`, unreadable `0`, color modes `{'RGB': 6898}`, duplicate filenames across splits `0`, SHA256 duplicate groups `2` (cross-split: `0`).
- **Train / Calibration / Test Split:** Train NORMAL `95%` = `6370` | Calibration NORMAL `5%` = `335` | Test = `193` (`123` NORMAL, `70` ABNORMAL).

## 2. Architecture, Hyperparameters & Preprocessing
- **Architecture:** `E2AD(bn_pretrain=False)` (`51,107,116` trainable params): ImageNet-pretrained ResNet-50 encoder (`loaded_from_imagenet=True`, source `/root/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth`), 2 independent `ResNetDecoder_SC` bilinear decoders, 4 PAM `SA` modules, TCCL (`alpha_aux=0.5`), `amap_reduction='mean'`.
- **Official ISIC Hyperparameters:** `num_train_iter=400` (`12,800` total image exposures ≈ `2.01×` per train image; NOT epochs), `num_eval_iter=50` checkpoint cadence, `batch_size=32`, `eval_batch_size=64`, `AdamW`, `lr_decoder=0.0001`, `lr_encoder=1e-05`, `weight_decay=0.0001`, `momentum=0.9`, `grad_clip=1.0`, `bn_momentum=0.01`, scheduler `milestones=[10000000000.0]`, `seed=0` (single run).
- **Preprocessing:** Official `RGB -> Resize(256) -> CenterCrop(224) -> ImageNet Normalize` (`uint8` RAM cache status: `ram_cache_active`).

## 3. Hardware, Execution Mode & Training Telemetry
- **GPU Hardware:** `gpu_count=2`, `DataParallel=True`, `gpu_ids=[0, 1]`, post-training GPU stats `[{'gpu': 0, 'alloc_mb': 834.2, 'reserved_mb': 6442.0, 'peak_mb': 6079.5}, {'gpu': 1, 'alloc_mb': 16.6, 'reserved_mb': 6064.0, 'peak_mb': 5672.2}]`.
- **Execution Mode:** `strict` (`amp=False`; `Strict official FP32 mode (AMP=False, cudnn.benchmark=False, global batch_size=32).`).
- **Training Duration & Final Loss:** `336.21s` (`5.60 min`), final losses `{'total_loss': 0.8741685748100281, 'loss_O': 0.8728793859481812, 'loss_T': 0.8630384206771851, 'loss_aux': 0.012419342994689941}`.

## 4. Calibration & Held-Out Test Evaluation (Evaluated Once)
- **Calibration Threshold (Normal-Only 95th Percentile):** `τ = 0.381306` (`anomaly_score >= τ -> ABNORMAL`).
- **Held-Out Test Metrics (`n=193`):**
  - **AUROC:** `90.8130%` | **AUPRC:** `77.5640%`
  - **Accuracy:** `70.9845%` | **Precision:** `81.8182%` | **Recall / Sensitivity:** `25.7143%` | **Specificity:** `96.7480%` | **F1:** `39.1304%`
  - **Confusion Matrix:** `TP=18, TN=119, FP=4, FN=52`
- **Artifact Paths:** predictions `metrics/per_image_predictions.csv`, checkpoints `checkpoints/latest.pth` & `checkpoints/final.pth`, ZIP `/kaggle/working/ISIC2018_E2AD_Results/ISIC2018_E2AD_Results.zip`.

## 5. Known Limitations & Deviations from Official E2AD Evaluation
1. **Single Seed (`seed=0`):** Single training seed rather than averaging 5 independent runs.
2. **Leak-Free 5% Calibration Split (`6370` train / `335` cal):** Unlike `e2ad_isic.py` (which trains on all `6,705` NORMAL images, evaluates test every `50` steps to choose `best_auc`, and tunes F1 threshold via `return_best_thr`), this notebook excludes `5%` for calibration, evaluates test **strictly once** using `final.pth` at update `400`, and does not perform test-label checkpoint or threshold selection.
3. **Small Imbalanced Test Set (`n=193`, `123` NORMAL vs `70` ABNORMAL):** Thresholded metrics have noticeable finite-sample variance; do not claim exact paper reproduction where evaluation protocol differs.
4. **Hardware Adaptation:** Used 2× T4 `torch.nn.DataParallel` (`16`/GPU) with strict FP32 (`amp=False`) or opt-in AMP (`t4_adapted`).
