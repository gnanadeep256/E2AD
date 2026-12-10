# E1: MedImageInsight DaViT Image Encoder inside E2AD

**Branch:** `research/e1-medimageinsight` (branched cleanly from `main` @ `b4cd89d25d467e52d37210c19dde537becc8504b`)  
**Scope:** Modular replacement of E2AD's ImageNet-pretrained ResNet-50 encoder (`self.edc_encoder`) with the open-weight **MedImageInsight DaViT** vision encoder (`lion-ai/MedImageInsights`), keeping both decoders (`ResNetDecoder_SC`), all four PAM SASC modules (`sa1..sa4`), cosine reconstruction losses, TCCL (`alpha_aux = 0.5`), dataset preprocessing, splits, schedules, and evaluation protocols intact.

---

## 1. Architecture & Verified Alignment with E2AD

- **Shared Encoder Module:** `models/medimageinsight_e2ad.py`
  - Loads upstream `MedImageInsight/ImageEncoder/davit_v1.py`, `2024.09.27/config.yaml`, and SafeTensors vision weights `2024.09.27/vision_model/medimageinsigt-v1.0.0.pt` via `prepare_medimageinsight_assets(...)` and `load_vision_weights_into_davit(..., min_coverage=0.99)`.
  - Pinned immutable identifiers:
    - Repository commit SHA (`encoder_revision`): `8b332dbcc542ca6b84b955269e547533960ab197`
    - Checkpoint digest revision (`encoder_checkpoint_revision`): `sha256:5eeda63bf616a61664bc95b2c09d3b3d7125209e635678bd3f5f324e9bdb1414` (LFS pointer OID `7f0cbb233d8517b706d752e66ca50320812a9313`, `2,464,060,700` bytes)
  - Extracts the four genuine spatial DaViT stages (`E1..E4`) prior to global pooling with channel dimensions `[256, 512, 1024, 2048]` at strides `[4, 8, 16, 32]`, matching `ResNetDecoder_SC` directly with **no projection adapters or spatial interpolation**:
    - `256×256` inputs (`OCT2017`, `APTOS2019`, `BR35H`): `64×64`, `32×32`, `16×16`, `8×8`
    - `224×224` inputs (`ISIC2018`): `56×56`, `28×28`, `14×14`, `7×7`
  - Provides `self.avgpool = nn.AdaptiveAvgPool2d((1, 1))` over `E4` for the global TCCL cosine consistency term across original and 180-degree rotated views.
- **Opt-In Encoder Routing in `models/edc.py`:**
  - `E2AD(..., encoder_name="resnet50", pretrained_encoder=True, encoder_kwargs=None)` preserves `resnet50` as default and adds opt-in `"medimageinsight_davit"`.
  - Exposes `loss_O`, `loss_T`, and `loss_aux` in `ret_dict` without modifying loss math or anomaly map construction.

---

## 2. Critical Fixes Incorporated in E1

1. **Zero Unused Trainable Parameters (`davit.norms` & `davit.head`):**  
   Upstream DaViT instantiates `self.norms` (`LayerNorm(2048)`) and `self.head` after spatial stages 1–4. Because `E2AD` consumes `(E1, E2, E3, E4)` and applies `AdaptiveAvgPool2d((1, 1))` directly on `E4`, `_freeze_unused_modules()` explicitly sets `requires_grad = False` and `.eval()` on `davit.norms` and `davit.head` so zero unused trainable parameters remain.
2. **Guard `bn_pretrain=True` Against Non-BatchNorm Encoders (`models/edc.py`):**  
   `E2AD` records `self.encoder_has_batchnorm = any(isinstance(m, _BatchNorm) for m in self.edc_encoder.modules())` and only calls `self.edc_encoder.eval()` due to `bn_pretrain=True` when `_BatchNorm` layers exist. For DaViT (which uses `LayerNorm` and stochastic depth / `DropPath`), OCT2017's `bn_pretrain=True` no longer forces `eval()` or disables `DropPath` during training, while ResNet-50 BatchNorm behavior stays unchanged.
3. **Trainability & Preflight-First Defaults:**  
   All four E1 notebooks start with `encoder_freeze_first_stages = 0`, `encoder_gradient_checkpointing = True`, `EXECUTION_MODE = "strict"` (FP32, global `batch_size = 32`), and **`RUN_TRAINING = False`**.

---

## 3. E1 Notebooks (Derived from Authoritative E0 Baselines)

All authoritative E0 notebooks are archived as output-stripped copies under `baselines/E0/` (see `baselines/E0/BASELINE_PROVENANCE.md` for original `basee/` paths, SHA-256 hashes, stripped SHA-256 hashes, and ZIP identities). New E1 notebooks reside under `notebooks/` and add E1 provenance/config keys (`experiment_variant`, `backbone`, `encoder_revision`, `encoder_checkpoint_revision`, `encoder_checkpoint_sha256`, `encoder_freeze_first_stages`, `encoder_gradient_checkpointing`, `encoder_input_size`) to `CRITICAL_RESUME_KEYS`:

| Dataset | Notebook | Resolution | Preserved Key Protocol (`E0` Settings) |
|---|---|---:|---|
| OCT2017 | `notebooks/OCT2017_E1_MedImageInsight.ipynb` | `256×256` | `bn_pretrain=True`, `num_train_iter=2000`, `lr=5e-4 / 1e-5`, pooled `val+test` (`1000`) |
| APTOS2019 | `notebooks/APTOS_E1_MedImageInsight.ipynb` | `256×256` | `bn_pretrain=False`, `amap_reduction="max"`, `num_train_iter=1200`, `lr=5e-4 / 1e-5`, `900` train / `100` cal / `2,662` test; **artifact-management change:** omits repeated per-improvement `best_train_objective.pth` writes while keeping `best_train_loss`, `best_it`, logs, `latest.pth`, and `final.pth` |
| ISIC2018 | `notebooks/ISIC2018_E1_MedImageInsight.ipynb` | `256 → 224` crop | `bn_pretrain=False`, `amap_reduction="mean"`, `num_train_iter=400`, `lr=1e-4 / 1e-5`, `95:5` cal / `193` test |
| BR35H | `notebooks/BR35H_E1_MedImageInsight.ipynb` | `256×256` | `bn_pretrain=False`, `num_train_iter=4000`, `lr=5e-4 / 5e-5`, `900` train / `100` cal / `2,000` test |

---

## 4. Exact Kaggle Preflight Instructions (Before Any Full Training)

### Option A — Notebook Preflight (Recommended on Kaggle 2× T4)
1. Upload or clone branch `research/e1-medimageinsight` (`https://github.com/gnanadeep256/E2AD.git`) and open one of the notebooks under `notebooks/*_E1_MedImageInsight.ipynb`.
2. Ensure Kaggle **Internet = ON** (or attach cached `lion-ai/MedImageInsights` snapshot + set `E2AD_REPO_ROOT` if running offline).
3. Keep `RUN_TRAINING = False` and `EXECUTION_MODE = "strict"`.
4. Run Cells top-to-bottom through the **Pre-Flight Verification** section (`run_e1_notebook_preflight(...)`), which:
   - Downloads/verifies `2024.09.27/config.yaml`, `davit_v1.py`, and SafeTensors `medimageinsigt-v1.0.0.pt` (`>= 99%` key coverage).
   - Verifies `[256, 512, 1024, 2048]` 4-stage NCHW shapes and zero trainable parameters on `davit.norms`/`davit.head`.
   - Executes real-batch forward (original + 180° rotated views), finite losses, backward gradients in all 4 DaViT stages, both decoders, and all 4 SASC modules, plus an `AdamW.step()` weight update.
   - Probes `[32, 16, 8, 4, 2]` with separate per-GPU VRAM reporting (`cuda:0`, `cuda:1` under `DataParallel` when `>= 2` GPUs are visible). If global FP32 `BS = 32` hits CUDA OOM, it reports the largest safe micro-batch and proposed gradient accumulation steps without silently freezing stages or enabling AMP.
5. Downstream training/evaluation/report cells skip gracefully while `RUN_TRAINING = False`. Only after inspecting the preflight telemetry should you intentionally switch `RUN_TRAINING = True` (or adopt a documented `grad_accum_steps` / `"t4_adapted"` mode if `BS = 32` OOMs).

### Option B — CLI Preflight in Kaggle Terminal
```bash
git clone --branch research/e1-medimageinsight --single-branch https://github.com/gnanadeep256/E2AD.git
cd E2AD
pip install -q -r requirements_e1_medimageinsight.txt

# 256x256 OCT2017 parity check (bn_pretrain=True):
python tools/preflight_medimageinsight_e2ad.py --input-size 256 --bn-pretrain --output-json preflight_256_oct.json

# 256x256 APTOS/BR35H check (bn_pretrain=False):
python tools/preflight_medimageinsight_e2ad.py --input-size 256 --output-json preflight_256.json

# 224x224 ISIC check (bn_pretrain=False):
python tools/preflight_medimageinsight_e2ad.py --input-size 224 --lr-decoder 1e-4 --lr-encoder 1e-5 --output-json preflight_224_isic.json
```

---

## 5. Offline Verification Locally
```bash
python tools/test_e1_medimageinsight_interface.py
```
Runs syntax checks on all `.py` files and all four `*_E1_MedImageInsight.ipynb` notebooks, plus offline DaViT/SafeTensors/E2AD interface unit tests, `.gitignore` rules, and baseline integrity checks.
