# EA2D OCT2017 Reproduction Report

## 1. Provenance
- **Paper:** Anomaly Detection in Medical Images Using Encoder-Attention-2Decoders Reconstruction (IEEE Transactions on Medical Imaging, Vol. 44, No. 8, Aug 2025)
- **Official Repository:** https://github.com/TumCCC/E2AD
- **Pinned Reference Commit:** `6df38c7449aee9c7c7fea5187d9a1e992ef80dd6`
- **Execution Mode:** `strict` (Strict official TumCCC/E2AD@6df38c7 configuration: FP32 (amp=False), global batch_size=32.)
- **Dataset Source:** https://www.kaggle.com/datasets/paultimothymooney/kermany2018 (Original: https://data.mendeley.com/datasets/rscbjbr9sj/1)

## 2. Dataset & Pooled Evaluation Protocol Disclosure
- **Resolved Path:** `/kaggle/input/datasets/paultimothymooney/kermany2018/OCT2017 `
- **Training Split:** `train/NORMAL` only = 26,315 images.
- **Pooled Evaluation Split (`val + test`):** 1,000 images = 250/class (`32` from `val` + `968` from `test`).
- **Protocol Note:** Paper-oriented pooled evaluation protocol matching the paper's 1,000-image scale; differs from official `TumCCC/E2AD@6df38c7` `test`-only loader (968 images). `val` images were never used for training or tuning.
- **Zero-Byte Files:** 0
- **Full PIL Corruption Audit Performed:** False (Corrupt Files: None, Checked Splits: [])
- **Exact Train/Test Duplicate Disclosure:** `NORMAL-1759350-1.jpeg`, `NORMAL-629493-1.jpeg`, `NORMAL-76914-1.jpeg` preserved untouched.

## 3. Architecture, Hyperparameters & Hardware
- **Model:** `E2AD(bn_pretrain=True)` (`DataParallel=True`, `gpu_ids=[0, 1]`)
- **Optimizer / LRs:** `AdamW`, `lr_encoder=1e-05`, `lr_decoder=0.0005`, `weight_decay=0.0001`, `grad_clip=1.0`
- **Batch / Precision / Updates:** global `batch_size=32`, `eval_batch_size=64`, `amp=False`, `completed_iterations=2000`
- **Input Pipeline:** `mode=ram_cache`, `num_workers=0`, `pin_memory=True`, `ram_cache_active=True`
- **Training Duration (Seed 0):** 2291.93s (38.20 min)
- **Peak GPU Stats:** `[{'gpu': 0, 'alloc_mb': 653.3, 'reserved_mb': 8770.0, 'peak_mb': 7721.8}, {'gpu': 1, 'alloc_mb': 16.2, 'reserved_mb': 8642.0, 'peak_mb': 7295.7}]`

## 4. Evaluation Results (Pooled `val + test`, n=1,000)
- **Leakage Disclosure:** Official `methods/edc1.py` selects `best_checkpoint.pth` via evaluation AUROC and sweeps `return_best_thr` on evaluation predictions for F1.

| Checkpoint | AUROC | AP | F1 | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Final (iter 2000, n=1000) | 99.8059% | 99.9318% | 99.1989% | 98.8000% | 99.0667% | 98.0000% |
| Best (iter 1900, n=1000) | 99.8693% | 99.9571% | 99.2632% | 98.9000% | 98.8000% | 99.2000% |
| Paper Table I (5-run last iter, n=1000) | 99.84% | N/A | 98.95% | 98.42% | 99.04% | 96.56% |
| Paper Table I† (best during train, n=1000) | 99.89% | N/A | 99.14% | 98.70% | 99.33% | 96.80% |
