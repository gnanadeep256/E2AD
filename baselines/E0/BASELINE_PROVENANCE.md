# E0 Authoritative Baseline & E1 Notebook Provenance

This file records the cryptographic provenance connecting the authoritative executed **E0 (`basee/`)** baseline notebooks, their output-stripped Git-trackable copies in `baselines/E0/`, their Kaggle result archives (kept local only, never committed), and the derived **E1 (`MedImageInsight DaViT`)** notebooks under `notebooks/`.

---

## 1. Authoritative E0 Notebooks (`basee/` -> `baselines/E0/`)

- Every notebook under `baselines/E0/*.ipynb` preserves **100% identical cell types, code cells, and Markdown text** from its corresponding `basee/` file, with only execution outputs, execution counts, and embedded base64 PNGs cleared.
- Original `basee/` notebooks (`15.41 MB` raw due to embedded PNG plots) and result ZIPs (`3.34 GB` combined) are preserved completely untouched locally and are **not** committed to Git.

| Dataset | Authoritative Source (`basee/`) | Original Bytes & SHA-256 | Output-Stripped Copy (`baselines/E0/`) | Stripped Bytes & SHA-256 | Result ZIP Identity (Local Only) |
|---|---|---:|---|---:|---|
| **OCT2017** | `basee/OCT2017/OCT2017.ipynb` | `6,644,595` B<br>`e62c829bf757b248bd7e07d1f1fc9bc950336e26b371896749b0726e0f263a19` | `baselines/E0/OCT2017.ipynb` | `158,084` B<br>`4459d2ad7bdfe546702708cde759afa1193eb76eec653acf0c96a68d228de666` | `basee/OCT2017/E2AD_OCT2017_artifacts.zip`<br>`926,671,534` B<br>`b6880b41d287f8960dcab812783bf128a5217b5e6ae2c27d040d57ebe9129036` |
| **APTOS2019** | `basee/APTOS/APTOS.ipynb` | `5,971,174` B<br>`258e91469771973b0912ff24cbdcd4b16443b08a99c50494bdb114a49d19828c` | `baselines/E0/APTOS.ipynb` | `157,357` B<br>`6aa54d7091c262133a7a972ac4be372c253b3cfbae4c62f3de36cdb9ab0e7dcb` | `basee/APTOS/aptos_ea2d_artifacts.zip`<br>`934,769,830` B<br>`3cc8bfe8d4c9097d949325eb1a3e7c8d9f6e292733f48a367f1c5c7495f582a4` |
| **ISIC2018** | `basee/ISIC/ea2d-isic.ipynb` | `2,243,195` B<br>`f33dece38ae72e4540cbcfee6745b7551a6b33aeceda0efaeefe50e6d2d89006` | `baselines/E0/ea2d-isic.ipynb` | `138,840` B<br>`fc992a53ad48bc9e397765e1e78d4da420a3e703e2b058fbd112802600ec5b04` | `basee/ISIC/ISIC2018_E2AD_Results.zip`<br>`739,203,358` B<br>`a9c223f45d584e641e590eb8e9bab3fc29ffc74a74e0275a4ac76ca610a87292` |
| **BR35H** | `basee/BR35H/BR35H.ipynb` | `549,662` B<br>`2b1f038aa97aea0d6f9bc33370c22463f9d236267cf8e292ad69b399e0332f9e` | `baselines/E0/BR35H.ipynb` | `106,635` B<br>`d46f2f74b84d623e7f8f1ec63e3d9fb3d62e7815f6c75e552a3b7455d242cb02` | `basee/BR35H/BR35H_E2AD_Results.zip`<br>`740,801,073` B<br>`50f8a9b35995b9a8bea3fd66412e34e0711b477279763ae3c10a1d3c5e47fbf5` |

---

## 2. Derived E1 Notebooks (`notebooks/*_E1_MedImageInsight.ipynb`)

- **MedImageInsight HF Repository:** `lion-ai/MedImageInsights`
- **Immutable Repo Commit Revision (`encoder_revision`):** `8b332dbcc542ca6b84b955269e547533960ab197`
- **Immutable Checkpoint Revision (`encoder_checkpoint_revision`):** `sha256:5eeda63bf616a61664bc95b2c09d3b3d7125209e635678bd3f5f324e9bdb1414`
- **SafeTensors Vision Blob OID / Size:** `2024.09.27/vision_model/medimageinsigt-v1.0.0.pt` (`7f0cbb233d8517b706d752e66ca50320812a9313`, `2,464,060,700` bytes)

| Dataset | Derived E1 Notebook | Derived From E0 Source | E1 Bytes & SHA-256 | Protocol Notes |
|---|---|---|---:|---|
| **OCT2017** | `notebooks/OCT2017_E1_MedImageInsight.ipynb` | `basee/OCT2017/OCT2017.ipynb` (`e62c829bf757...`) | `147,079` B<br>`60d89f3ca7216dff7a2f21f1159ed8e0a06ac2434b82d504f09bdb06f45dbd26` | Preserves `256×256`, `bn_pretrain=True` (guarded for DaViT DropPath), `amap_reduction='max'`, `2,000` iters, pooled `val+test` (`1,000`), `RUN_TRAINING=False`. |
| **APTOS2019** | `notebooks/APTOS_E1_MedImageInsight.ipynb` | `basee/APTOS/APTOS.ipynb` (`258e91469771...`) | `154,724` B<br>`0b7249c8c4735d90d05e4d14cfe1b8ea008700289e614e134c70a9955f20ab72` | Preserves `256×256` RGB letterbox, `bn_pretrain=False`, `amap_reduction='max'`, `1,200` iters, `900` train / `100` cal / `2,662` test, `RUN_TRAINING=False`. **Artifact-management change only:** omits repeated per-improvement disk writes of `checkpoints/best_train_objective.pth` while retaining `best_train_loss`, `best_it`, CSV/JSONL logs, `latest.pth`, and `final.pth`. |
| **ISIC2018** | `notebooks/ISIC2018_E1_MedImageInsight.ipynb` | `basee/ISIC/ea2d-isic.ipynb` (`f33dece38ae7...`) | `133,578` B<br>`2c375732cea54277fe8c02cd488a9ddd560d4e382435cca6d37028b9cebe17a5` | Preserves `256→224` crop, `bn_pretrain=False`, `amap_reduction='mean'`, `400` iters (`lr_dec=1e-4`), `95:5` cal / `193` test, `RUN_TRAINING=False`. |
| **BR35H** | `notebooks/BR35H_E1_MedImageInsight.ipynb` | `basee/BR35H/BR35H.ipynb` (`2b1f038aa97a...`) | `104,671` B<br>`b2eefca9507497381d0b6e748ac8cb4e5f6cf4ea782b1b0f28c81bbd667c43b5` | Preserves `256×256` RGB crop, `bn_pretrain=False`, `amap_reduction='max'`, `4,000` iters (`lr_enc=5e-5`), `900` train / `100` cal / `2,000` test, `RUN_TRAINING=False`. |

---

## 3. Compact Baseline Reference Artifacts (`baselines/E0/metrics/`)

Extracted read-only from the local `basee/` ZIP archives (configs, audits, calibration summaries, evaluation metrics, and markdown reports only; zero checkpoints or PNG images):

- **`oct2017/`**: `config_reproduction_config.json` (2,158 B), `audit_dataset_audit.json` (2,507 B), `logs_evaluation_log.csv` (4,988 B), `logs_run_metadata.json` (7,696 B), `metrics_evaluation_metrics.json` (2,466 B), `metrics_per_class_metrics.csv` (622 B), `report_reproduction_report.md` (2,815 B)
- **`aptos/`**: `logs_experiment_config.json` (2,257 B), `logs_dataset_audit.json` (583 B), `logs_run_metadata.json` (7,682 B), `evaluation_calibration_summary.json` (684 B), `evaluation_metrics.json` (717 B), `evaluation_per_grade_metrics.csv` (802 B), `evaluation_confusion_matrix.csv` (69 B), `evaluation_classification_report.txt` (326 B), `reports_experiment_report.md` (5,753 B)
- **`isic2018/`**: `logs_configuration.json` (1,737 B), `logs_dataset_audit.json` (1,371 B), `metrics_final_metrics.json` (898 B), `metrics_confusion_matrix.csv` (65 B), `reports_experiment_report.md` (3,917 B), `reports_experiment_summary.txt` (193 B), `environment_gpu_environment.txt` (158 B), `environment_package_versions.txt` (292 B)
- **`br35h/`**: `logs_training_config.json` (2,305 B), `audit_dataset_audit.json` (961 B), `calibration_threshold.json` (400 B), `evaluation_metrics.json` (964 B), `evaluation_confusion_matrix.csv` (68 B), `README_RESULTS.md` (2,367 B)
