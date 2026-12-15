#!/usr/bin/env python
"""
Automated Offline Verification & Synthetic CPU End-to-End Suite for
`notebooks/B1_MedImageInsight_Frozen_ISIC.ipynb`.

Validates:
  1. Notebook JSON schema, 31-section structure (61 cells: 31 md + 30 code), cleared outputs.
  2. AST & `compile()` across all code cells, zero `SyntaxWarning`, zero interactive `input()`.
  3. Top-to-bottom undefined-variable audit, HF cache env-var ordering, and no-silent-git-pull bootstrap.
  4. Authoritative B0/B1 hyperparameters, spatial preprocessing, frozen-encoder & TCCL flags, B0 ref numbers.
  5. Synthetic 224x224 CPU E2AD probe (native 4 stages, frozen norms/head/stages, eval() under .train(),
     zero encoder grads & weight deltas, nonzero decoder/SASC grads, loss == 0.5*(loss_O + loss_T)).
  6. Two-stage automatic training gate (fails closed on error, unlocks only when all checks pass).
  7. Lightweight trainable-only checkpoints (zero `edc_encoder.` keys), strict compat checks, `auto` policy.
  8. Synthetic end-to-end ISIC B1 CPU pipeline: audit -> 95:5 split -> uint8 cache -> 2-update training ->
     95th-pct calibration -> single-pass test eval -> bootstrap CIs -> plots -> B0 vs B1 table -> report -> ZIP.
  9. Immutability of `main`, `basee/`, `baselines/`, and all prior E1 notebooks.
"""

from __future__ import annotations

import ast
import builtins
import gc
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import warnings
import zipfile
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

B1_ISIC_NB = REPO_ROOT / "notebooks" / "B1_MedImageInsight_Frozen_ISIC.ipynb"

from models.edc import E2AD, SA  # noqa: E402
from models.medimageinsight_e2ad import (  # noqa: E402
    HF_CHECKPOINT_BLOB_OID,
    HF_CHECKPOINT_REVISION,
    HF_CHECKPOINT_SHA256,
    HF_CHECKPOINT_SIZE_BYTES,
    HF_REPO_ID,
    HF_REVISION,
    UPSTREAM_DAVIT_RELATIVE_PATH,
    WEIGHTS_RELATIVE_PATH,
    build_medimageinsight_e2ad_encoder,
    inspect_davit_training_and_droppath,
)
from tools.preflight_medimageinsight_e2ad import run_e1_notebook_preflight  # noqa: E402
from tools.test_e1_medimageinsight_interface import (  # noqa: E402
    _build_synthetic_snapshot,
    _make_fake_safetensors_module,
)
from tools.test_oct2017_runall_notebook import _CellTopLevelVisitor  # noqa: E402


def _load_nb() -> dict:
    nb = json.loads(B1_ISIC_NB.read_text(encoding="utf-8"))
    assert isinstance(nb, dict) and "cells" in nb and "metadata" in nb
    assert nb.get("nbformat", 4) == 4
    return nb


def _install_albumentations_stub_if_missing():
    """Return a context manager supplying minimal Resize/CenterCrop/Normalize/ToTensorV2 if albumentations is absent."""
    try:
        import albumentations  # noqa: F401
        from albumentations.pytorch import ToTensorV2  # noqa: F401
        return nullcontext()
    except ImportError:
        pass

    class _Compose:
        def __init__(self, transforms):
            self.transforms = list(transforms)

        def __call__(self, image):
            img = image
            for tfm in self.transforms:
                img = tfm(image=img)["image"]
            return {"image": img}

    class _Resize:
        def __init__(self, height, width):
            self.height = int(height)
            self.width = int(width)

        def __call__(self, image):
            pil = Image.fromarray(image).resize((self.width, self.height), Image.BILINEAR)
            return {"image": np.asarray(pil, dtype=np.uint8)}

    class _CenterCrop:
        def __init__(self, height, width):
            self.height = int(height)
            self.width = int(width)

        def __call__(self, image):
            h, w = image.shape[:2]
            top = max(0, (h - self.height) // 2)
            left = max(0, (w - self.width) // 2)
            return {"image": image[top:top + self.height, left:left + self.width].copy()}

    class _Normalize:
        def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
            self.mean = np.asarray(mean, dtype=np.float32) * 255.0
            self.std = np.asarray(std, dtype=np.float32) * 255.0

        def __call__(self, image):
            arr = (image.astype(np.float32) - self.mean) / self.std
            return {"image": arr}

    class _Lambda:
        def __init__(self, image=None):
            self.fn = image

        def __call__(self, image):
            return {"image": self.fn(image)}

    class _ToTensorV2:
        def __call__(self, image):
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = arr[:, :, None]
            return {"image": torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))}

    alb = types.ModuleType("albumentations")
    alb.Compose = _Compose
    alb.Resize = _Resize
    alb.CenterCrop = _CenterCrop
    alb.Normalize = _Normalize
    alb.Lambda = _Lambda
    alb_pt = types.ModuleType("albumentations.pytorch")
    alb_pt.ToTensorV2 = _ToTensorV2
    alb.pytorch = alb_pt
    return mock.patch.dict(sys.modules, {"albumentations": alb, "albumentations.pytorch": alb_pt})


def _make_synthetic_safetensors_pkg(snapshot_dir: Path):
    """Build fake safetensors matching the dummy DaViT snapshot weights."""
    import sys as _sys

    davit_mod = types.ModuleType("_tmp_syn_davit")
    exec((snapshot_dir / UPSTREAM_DAVIT_RELATIVE_PATH).read_text(encoding="utf-8"), davit_mod.__dict__)
    dummy = davit_mod.DaViT()
    tmap = {f"image_encoder.{k}": v.detach().clone() for k, v in dummy.state_dict().items()}
    fake_st = _make_fake_safetensors_module(tmap)
    return _sys.modules.get("safetensors"), fake_st


def test_1_and_2_schema_compile_and_no_input() -> list[dict]:
    nb = _load_nb()
    cells = nb["cells"]
    assert len(cells) == 61, f"Expected 61 cells (31 md + 30 code), got {len(cells)}"
    md_cells = [c for c in cells if c["cell_type"] == "markdown"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(md_cells) == 31 and len(code_cells) == 30

    # Verify all 31 numbered sections exist in order
    md_text = ["".join(c["source"]).strip() for c in md_cells]
    assert md_text[0].startswith("# 1. ")
    for sec in range(2, 32):
        assert md_text[sec - 1].startswith(f"## {sec}. "), f"Section {sec} header mismatch: {md_text[sec - 1][:60]}"

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always", SyntaxWarning)
        for idx, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            assert cell.get("execution_count") is None, f"Cell {idx} has stale execution_count"
            assert not cell.get("outputs"), f"Cell {idx} has leftover outputs"
            src = "".join(cell["source"])
            tree = ast.parse(src, filename=f"{B1_ISIC_NB.name}#cell_{idx}")
            compile(src, f"{B1_ISIC_NB.name}#cell_{idx}", "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
                    raise AssertionError(f"Interactive input() call forbidden in Cell {idx}")

    syn_warns = [str(w.message) for w in wrec if issubclass(w.category, SyntaxWarning)]
    assert not syn_warns, f"Unexpected SyntaxWarnings in notebook: {syn_warns}"
    print("[PASS] Test 1-2: 61-cell JSON schema, 31 ordered sections, AST/compile, zero outputs & zero input()")
    return cells


def test_3_execution_order_hf_env_and_bootstrap(cells: list[dict]) -> None:
    known = set(dir(builtins)) | {"__name__", "__file__"}
    visitor = _CellTopLevelVisitor(known)
    all_missing = []
    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        tree = ast.parse(src)
        before = len(visitor.undefined_loads)
        visitor.visit(tree)
        for lineno, name in visitor.undefined_loads[before:]:
            all_missing.append(f"Cell {idx} L{lineno}: undefined name '{name}'")

    assert not all_missing, "Undefined names / ordering bugs:\n  " + "\n  ".join(all_missing)

    # Verify HF cache env setup precedes HF imports in Cell 2
    c2 = "".join(cells[2]["source"])
    for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME"):
        assert f'os.environ["{key}"]' in c2, f"Missing {key} setup in Cell 2"

    c18 = "".join(cells[18]["source"])
    assert "HF_HUB_CACHE" in c2 and c2.index("HF_HOME") < c2.index("GIT_PROVENANCE")
    assert "huggingface_hub" in c18 or "prepare_verified_medimageinsight_cache" in c18

    # Verify Cell 2 bootstrap: no silent pull/checkout & unconditional sys.modules eviction
    fn_block = c2.split("def _git_cmd(")[1].split("GIT_PROVENANCE = _bootstrap_b1_repository()")[0]
    fn_src = "def _git_cmd(" + fn_block

    for forbidden in ('"pull"', "'pull'", '"fetch"', "'fetch'", '"checkout"', "'checkout'", '"reset"', "'reset'"):
        assert forbidden not in fn_src, f"Bootstrap must NOT perform silent git mutation ({forbidden})"

    pinned_commit = c2.split('EXPECTED_PINNED_COMMIT = "')[1].split('"')[0]
    assert len(pinned_commit) == 40
    anc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", pinned_commit, "HEAD"],
        capture_output=True, text=True, check=False,
    )
    assert anc.returncode == 0, f"EXPECTED_PINNED_COMMIT {pinned_commit} is not an ancestor of HEAD"

    fake_stale = types.ModuleType("models.medimageinsight_e2ad")
    fake_stale.__file__ = str(REPO_ROOT / "models" / "medimageinsight_e2ad.py")
    assert not hasattr(fake_stale, "prepare_verified_medimageinsight_cache")

    ns = {
        "__builtins__": __builtins__,
        "os": os,
        "sys": sys,
        "subprocess": subprocess,
        "importlib": importlib,
        "WORKING_BASE": str(REPO_ROOT.parent),
        "EXPECTED_REPO_URL": "https://github.com/gnanadeep256/E2AD.git",
        "EXPECTED_REPO_SLUG": "gnanadeep256/e2ad",
        "EXPECTED_REPO_BRANCH": "research/e1-medimageinsight",
        "EXPECTED_PINNED_COMMIT": pinned_commit,
    }
    exec(compile(fn_src, "cell2_bootstrap", "exec"), ns)

    pkg_stubs = {p: types.ModuleType(p) for p in ("einops", "timm", "mup", "yaml", "safetensors", "huggingface_hub")}
    pkg_stubs["models.medimageinsight_e2ad"] = fake_stale
    with mock.patch.dict(sys.modules, pkg_stubs):
        with mock.patch.dict(os.environ, {"E2AD_REPO_ROOT": str(REPO_ROOT)}):
            with mock.patch("subprocess.run", return_value=types.SimpleNamespace(stdout="", returncode=0)) as mrun:
                # Only allow read-only git inspection on a synthetic clean mock
                def _ro_git(cmd, **kw):
                    if "remote" in cmd:
                        return types.SimpleNamespace(stdout="https://github.com/gnanadeep256/E2AD.git\n", returncode=0)
                    if "status" in cmd:
                        return types.SimpleNamespace(stdout="", returncode=0)
                    if "branch" in cmd:
                        return types.SimpleNamespace(stdout="research/e1-medimageinsight\n", returncode=0)
                    if "rev-parse" in cmd:
                        return types.SimpleNamespace(stdout=pinned_commit + "\n", returncode=0)
                    if "merge-base" in cmd:
                        return types.SimpleNamespace(stdout="", returncode=0)
                    raise AssertionError(f"Unexpected command in _bootstrap_b1_repository: {cmd}")
                mrun.side_effect = _ro_git
                prov = ns["_bootstrap_b1_repository"]()
                assert prov["provenance_verified"] is True
                assert prov["silent_update_disabled"] is True
        reloaded = importlib.import_module("models.medimageinsight_e2ad")
        assert hasattr(reloaded, "prepare_verified_medimageinsight_cache")

        # Verify wrong branch fails loudly rather than mutating repo
        def _wrong_branch(cmd, **kw):
            if "remote" in cmd:
                return types.SimpleNamespace(stdout="https://github.com/gnanadeep256/E2AD.git\n", returncode=0)
            if "status" in cmd:
                return types.SimpleNamespace(stdout="", returncode=0)
            if "branch" in cmd:
                return types.SimpleNamespace(stdout="main\n", returncode=0)
            return types.SimpleNamespace(stdout="", returncode=0)

        with mock.patch("subprocess.run", side_effect=_wrong_branch):
            try:
                ns["_verify_pinned_e2ad_repo"](str(REPO_ROOT), "research/e1-medimageinsight", pinned_commit)
                raise AssertionError("Expected wrong-branch verification failure")
            except RuntimeError as exc:
                assert "Do not silently mutate branches" in str(exc)

    print("[PASS] Test 3: Top-to-bottom AST undefined-var audit, HF env order & read-only pinned bootstrap verified")


def test_4_b1_config_and_controls(cells: list[dict]) -> None:
    c6 = "".join(cells[6]["source"])
    # Isolate config variable extraction safely from Cell 6 top up to CONFIG definition
    full_cfg_code = c6.split("def save_b1_configuration(")[0].replace("GPU_COUNT", "2")
    ns = {
        "__builtins__": __builtins__,
        "os": os,
        "torch": torch,
        "SimpleNamespace": types.SimpleNamespace,
        "WORKING_BASE": "/kaggle/working",
        "HF_CACHE_DIR": "/kaggle/working/_hf_cache_medimageinsight",
        "HF_REPO_ID": HF_REPO_ID,
        "HF_REVISION": HF_REVISION,
        "HF_CHECKPOINT_REVISION": HF_CHECKPOINT_REVISION,
        "HF_CHECKPOINT_SHA256": HF_CHECKPOINT_SHA256,
        "HF_CHECKPOINT_SIZE_BYTES": HF_CHECKPOINT_SIZE_BYTES,
        "GIT_PROVENANCE": {"branch": "research/e1-medimageinsight", "head_commit": "4fb8606121e866db4a9f00f5af5ab9752d3a8601"},
        "MEM_INFO": {"effective_available_gb": 20.0},
    }
    with mock.patch("os.makedirs"):
        exec(compile(full_cfg_code, "cell6_cfg", "exec"), ns)
    cfg = ns["cfg"]

    assert cfg.experiment_name == "B1_MedImageInsight_Frozen_ISIC"
    assert cfg.dataset_root == "/kaggle/input/datasets/gnanadeepthatavarthi/isic-2k18"
    assert cfg.output_root.replace("\\", "/") == "/kaggle/working/ISIC2018_B1_MedImageInsight_Frozen"
    assert cfg.num_train_iter == 400
    assert cfg.num_eval_iter == 50
    assert cfg.checkpoint_freq == 50
    assert cfg.batch_size == 32
    assert cfg.eval_batch_size == 64
    assert cfg.optim == "AdamW"
    assert abs(cfg.lr_decoder - 1e-4) < 1e-12
    assert abs(cfg.weight_decay - 1e-4) < 1e-12
    assert abs(cfg.momentum - 0.9) < 1e-12
    assert abs(cfg.grad_clip - 1.0) < 1e-12
    assert cfg.img_size == 256 and cfg.crop_size == 224 and cfg.medimage_input_size == 224
    assert cfg.seed == 0
    assert abs(cfg.calibration_fraction - 0.05) < 1e-12
    assert abs(cfg.calibration_percentile - 95.0) < 1e-12
    assert cfg.bn_pretrain is False and abs(cfg.bn_momentum - 0.01) < 1e-12
    assert abs(cfg.alpha_aux - 0.5) < 1e-12
    assert cfg.amap_reduction == "mean"
    assert cfg.backbone == "medimageinsight_davit"
    assert cfg.train_encoder is False
    assert cfg.freeze_first_stages == 4
    assert cfg.gradient_checkpointing is False
    assert cfg.include_aux_in_loss is False
    assert cfg.execution_mode == "strict" and cfg.amp is False
    assert ns["AUTO_TRAIN_AFTER_PREFLIGHT"] is True
    assert ns["RUN_TRAINING"] is False
    assert ns["PREFLIGHT_PASSED"] is False
    assert cfg.existing_experiment_policy == "auto"

    # Check Section 8 uses Resize(256,256) + CenterCrop(224,224) + Normalize + ToTensorV2 (no 480)
    c14 = "".join(cells[14]["source"])
    assert "A.Resize(img_size, img_size)" in c14
    assert "A.CenterCrop(crop_size, crop_size)" in c14
    assert "A.Normalize()" in c14 and "ToTensorV2()" in c14
    assert "480" not in c14

    # Check Section 15 creates single-group decoder/SASC-only optimizer (no encoder LR group)
    c28 = "".join(cells[28]["source"])
    assert "lr_encoder" not in c28

    # Check Section 27 preserves exact B0 baseline reference
    c52 = "".join(cells[52]["source"])
    b0_code = c52.split("B0_REFERENCE = {")[1].split("METRIC_LABELS")[0]
    b0_ns = {}
    exec(compile("B0_REFERENCE = {" + b0_code, "cell52_b0", "exec"), b0_ns)
    b0 = b0_ns["B0_REFERENCE"]
    assert abs(b0["auroc"] - 0.908130081300813) < 1e-6
    assert (b0["tp"], b0["tn"], b0["fp"], b0["fn"]) == (18, 119, 4, 52)
    print("[PASS] Test 4: Authoritative B0/B1 hyperparameters, 224x224 transform, decoder-only opt & B0 baseline verified")


def test_5_synthetic_cpu_frozen_encoder_probe(cells: list[dict]) -> None:
    c28 = "".join(cells[28]["source"])
    opt_block = c28.split("def unwrap_model(")[1].split("@torch.no_grad()")[0]
    ns = {
        "__builtins__": __builtins__,
        "nn": nn,
        "torch": torch,
        "LambdaLR": torch.optim.lr_scheduler.LambdaLR,
        "nullcontext": nullcontext,
        "MODEL_PARAM_AUDIT": {"total_trainable_params": 0},
    }
    exec(compile("def unwrap_model(" + opt_block, "cell28_opt", "exec"), ns)

    with tempfile.TemporaryDirectory(prefix="e2ad_b1_probe_") as td:
        snap = _build_synthetic_snapshot(Path(td) / "snap")
        _, fake_st = _make_synthetic_safetensors_pkg(snap)

        with mock.patch.dict(sys.modules, {"safetensors": fake_st}):
            enc = build_medimageinsight_e2ad_encoder(
                input_size=224,
                pretrained=True,
                freeze_first_stages=4,
                gradient_checkpointing=False,
                snapshot_root=str(snap),
                verify_checkpoint_hash=False,
            )
            assert all(not p.requires_grad for p in enc.parameters())
            x = torch.randn(2, 3, 224, 224)
            _, e1, e2, e3, e4 = enc(x)
            pooled = enc.avgpool(e4).flatten(1)
            assert tuple(pooled.shape) == (2, 2048)
            assert tuple(e1.shape) == (2, 256, 56, 56)
            assert tuple(e2.shape) == (2, 512, 28, 28)
            assert tuple(e3.shape) == (2, 1024, 14, 14)
            assert tuple(e4.shape) == (2, 2048, 7, 7)

            model = E2AD(
                img_size=224,
                train_encoder=False,
                stop_grad=True,
                reshape=True,
                bn_pretrain=False,
                encoder_name="medimageinsight_davit",
                pretrained_encoder=True,
                encoder_kwargs={
                    "input_size": 224,
                    "freeze_first_stages": 4,
                    "gradient_checkpointing": False,
                    "snapshot_root": str(snap),
                    "verify_checkpoint_hash": False,
                },
                alpha_aux=0.5,
                include_aux_in_loss=False,
            )
            model.train()
            assert model.edc_encoder.training is False
            assert model.edc_decoder_1.training and model.edc_decoder_2.training
            ns["MODEL_PARAM_AUDIT"]["total_trainable_params"] = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )

            opt = ns["get_b1_optimizer"](model, "AdamW", lr_decoder=1e-4, weight_decay=1e-4)
            assert len(opt.param_groups) == 1
            opt_ptrs = {id(p) for p in opt.param_groups[0]["params"]}
            for p in model.edc_encoder.parameters():
                assert id(p) not in opt_ptrs

            enc_before = {k: v.detach().clone() for k, v in model.edc_encoder.state_dict().items()}
            dec_before = model.edc_decoder_1.layer1[0].conv1.weight.detach().clone()

            opt.zero_grad(set_to_none=True)
            out = model(x)
            assert tuple(out["p_all_1"].shape) == (2, 1, 56, 56)
            assert tuple(out["p_all_2"].shape) == (2, 1, 56, 56)
            lo = float(out["loss_O"].item())
            lt = float(out["loss_T"].item())
            lrec = float(out["loss_reconstruction"].item())
            ltot = float(out["loss"].item())
            assert torch.isfinite(out["loss_aux"]).all()
            assert abs(ltot - lrec) < 1e-6 and abs(ltot - 0.5 * (lo + lt)) < 1e-6

            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            for name, p in model.edc_encoder.named_parameters():
                assert p.grad is None, f"Frozen encoder param {name} unexpectedly got gradient"
            for branch in ("edc_decoder_1", "edc_decoder_2", "sa1", "sa2", "sa3", "sa4"):
                mod = getattr(model, branch)
                grads = [p.grad for p in mod.parameters() if p.grad is not None and torch.count_nonzero(p.grad) > 0]
                assert len(grads) > 0, f"Missing non-zero gradients in {branch}"

            opt.step()
            for k, v in model.edc_encoder.state_dict().items():
                assert torch.equal(v, enc_before[k]), f"Frozen encoder tensor changed: {k}"
            dec_delta = float((model.edc_decoder_1.layer1[0].conv1.weight.detach() - dec_before).abs().max().item())
            assert dec_delta > 0.0, "Decoder weights did not update after optimizer step"

            # Also verify shared preflight helper in train_encoder=False, include_aux_in_loss=False mode
            rep = run_e1_notebook_preflight(
                input_size=224,
                bn_pretrain=False,
                lr_decoder=1e-4,
                lr_encoder=0.0,
                weight_decay=1e-4,
                grad_clip=1.0,
                snapshot_root=str(snap),
                pretrained=True,
                freeze_first_stages=4,
                gradient_checkpointing=False,
                target_global_bs=2,
                use_amp=False,
                verify_checkpoint_hash=False,
                train_candidate_batches=(2,),
                eval_candidate_batches=(2,),
                amap_reduction="mean",
                train_encoder=False,
                include_aux_in_loss=False,
            )
            assert rep["all_checks_passed"] is True
            assert rep["model_checks"]["frozen_stages_have_zero_grads"] is True
            assert rep["model_checks"]["optimizer_update_succeeded"] is True

            # Execute actual notebook Cell 32 (forward smoke) & Cell 34 (2-step SA.gamma->query_conv grad verification)
            def _make_cell_model(pretrained_encoder=True):
                return E2AD(
                    img_size=224,
                    train_encoder=False,
                    stop_grad=True,
                    reshape=True,
                    bn_pretrain=False,
                    encoder_name="medimageinsight_davit",
                    pretrained_encoder=bool(pretrained_encoder),
                    encoder_kwargs={
                        "input_size": 224,
                        "freeze_first_stages": 4,
                        "gradient_checkpointing": False,
                        "snapshot_root": str(snap),
                        "verify_checkpoint_hash": False,
                    },
                    alpha_aux=0.5,
                    include_aux_in_loss=False,
                )

            def _syn_train_loader(dset, micro_batch_size=2, total_micro_batches=1, seed=0, num_workers=0):
                b = [
                    (
                        None,
                        torch.randn(micro_batch_size, 3, 224, 224),
                        torch.zeros(micro_batch_size),
                        [f"tr_{i}_{j}.png" for j in range(micro_batch_size)],
                        ["NORMAL"] * micro_batch_size,
                    )
                    for i in range(total_micro_batches)
                ]
                return b, None

            cell_ns = {
                "__builtins__": __builtins__,
                "torch": torch,
                "gc": gc,
                "RUN_TRAINING": False,
                "ACTIVE_DATASETS": {"train": [0] * 10},
                "cfg": types.SimpleNamespace(
                    seed=0, medimage_input_size=224, optim="AdamW",
                    lr_decoder=1e-4, weight_decay=1e-4, grad_clip=1.0,
                ),
                "build_resumable_train_loader": _syn_train_loader,
                "build_e2ad_model": _make_cell_model,
                "wrap_model_for_devices": lambda m, force_single_gpu=True: (m, torch.device("cpu"), []),
                "unwrap_model": ns["unwrap_model"],
                "get_b1_optimizer": ns["get_b1_optimizer"],
            }
            exec(compile("".join(cells[32]["source"]), "cell32_smoke", "exec"), cell_ns)
            assert cell_ns["FORWARD_SMOKE_REPORT"]["status"] == "PASS"
            exec(compile("".join(cells[34]["source"]), "cell34_grad", "exec"), cell_ns)
            assert cell_ns["GRAD_VERIFY_REPORT"]["status"] == "PASS"
            assert all(v > 0.0 for v in cell_ns["GRAD_VERIFY_REPORT"]["step2_sa_query_grad_norms"].values())

    print("[PASS] Test 5: 224x224 4-stage DaViT shapes, frozen encoder, diagnostic TCCL, Cell 32/34 probes & shared preflight passed")


def test_6_two_stage_gate(cells: list[dict]) -> None:
    c38 = "".join(cells[38]["source"])

    def _base_ns():
        return {
            "__builtins__": __builtins__,
            "ENCODER_SHAPE_AUDIT": {"feature_shapes": [(2, 256, 56, 56)]},
            "ENCODER_WEIGHT_REPORT": {"coverage": 1.0, "checkpoint_sha256": "5eeda6"},
            "FORWARD_SMOKE_REPORT": {"status": "PASS"},
            "GRAD_VERIFY_REPORT": {"status": "PASS"},
            "B1_PREFLIGHT_REPORT": {
                "all_checks_passed": True,
                "micro_batch_size": 32,
                "grad_accum_steps": 1,
                "selected_eval_batch_size": 64,
            },
            "B1_PREFLIGHT_JSON": "/kaggle/working/b1_preflight.json",
            "ACTIVE_DATASETS": {"calibration": [0] * 10, "test": [0] * 10},
            "get_eval_loader": lambda dset, batch_size=64: ("loader", len(dset), batch_size),
            "cfg": types.SimpleNamespace(
                require_cuda_for_full_training=False,
                micro_batch_size=32,
                grad_accum_steps=1,
                eval_batch_size=64,
            ),
            "AUTO_TRAIN_AFTER_PREFLIGHT": True,
            "RUN_TRAINING": False,
            "PREFLIGHT_PASSED": False,
            "MICRO_BATCH_SIZE": 32,
            "GRAD_ACCUM_STEPS": 1,
        }

    ns_ok = _base_ns()
    exec(compile(c38, "cell38_ok", "exec"), ns_ok)
    assert ns_ok["PREFLIGHT_PASSED"] is True and ns_ok["RUN_TRAINING"] is True

    # Failure case must keep PREFLIGHT_PASSED=False and RUN_TRAINING=False
    ns_fail = _base_ns()
    ns_fail["B1_PREFLIGHT_REPORT"]["all_checks_passed"] = False
    try:
        exec(compile(c38, "cell38_fail", "exec"), ns_fail)
        raise AssertionError("Gate should have failed closed")
    except RuntimeError as exc:
        assert "failed" in str(exc).lower()
    assert ns_fail["PREFLIGHT_PASSED"] is False and ns_fail["RUN_TRAINING"] is False

    # AUTO_TRAIN_AFTER_PREFLIGHT=False unlocks PREFLIGHT_PASSED without setting RUN_TRAINING=True
    ns_noauto = _base_ns()
    ns_noauto["AUTO_TRAIN_AFTER_PREFLIGHT"] = False
    exec(compile(c38, "cell38_noauto", "exec"), ns_noauto)
    assert ns_noauto["PREFLIGHT_PASSED"] is True and ns_noauto["RUN_TRAINING"] is False

    print("[PASS] Test 6: Two-stage automatic gate pass, fail-closed & manual toggle verified")


def test_7_lightweight_checkpoints_and_auto_resume(cells: list[dict]) -> None:
    c40 = "".join(cells[40]["source"])
    c28 = "".join(cells[28]["source"])
    opt_block = c28.split("def unwrap_model(")[1].split("@torch.no_grad()")[0]

    with tempfile.TemporaryDirectory(prefix="e2ad_b1_ckpt_") as td:
        snap = _build_synthetic_snapshot(Path(td) / "snap")
        _, fake_st = _make_synthetic_safetensors_pkg(snap)

        out_root = Path(td) / "run_dir"
        for sub in ("checkpoints", "logs", "metrics"):
            (out_root / sub).mkdir(parents=True, exist_ok=True)

        cfg_dict = {
            "experiment_name": "B1_MedImageInsight_Frozen_ISIC",
            "execution_mode": "strict",
            "dataset_name": "ISIC2018",
            "dataset_split_fingerprint": "deadbeef1234",
            "img_size": 256,
            "crop_size": 224,
            "medimage_input_size": 224,
            "imagenet_norm": True,
            "model_name": "E2AD",
            "backbone": "medimageinsight_davit",
            "encoder_repo_id": HF_REPO_ID,
            "encoder_revision": "8b332db",
            "encoder_checkpoint_revision": "c_rev",
            "encoder_checkpoint_sha256": "5eeda6",
            "train_encoder": False,
            "freeze_first_stages": 4,
            "bn_pretrain": False,
            "alpha_aux": 0.5,
            "include_aux_in_loss": False,
            "amap_reduction": "mean",
            "batch_size": 32,
            "micro_batch_size": 32,
            "grad_accum_steps": 1,
            "num_train_iter": 400,
            "optim": "AdamW",
            "lr_decoder": 1e-4,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "lr_milestones": [1e10],
            "lr_gamma": 0.2,
            "num_warmup_steps": 0,
            "amp": False,
            "seed": 0,
        }

        with mock.patch.dict(sys.modules, {"safetensors": fake_st}):
            def _make_m(pretrained_encoder=False):
                return E2AD(
                    img_size=224,
                    train_encoder=False,
                    bn_pretrain=False,
                    encoder_name="medimageinsight_davit",
                    pretrained_encoder=pretrained_encoder,
                    encoder_kwargs={
                        "input_size": 224,
                        "freeze_first_stages": 4,
                        "gradient_checkpointing": False,
                        "snapshot_root": str(snap),
                        "verify_checkpoint_hash": False,
                    },
                    alpha_aux=0.5,
                    include_aux_in_loss=False,
                )

            base_m = _make_m(pretrained_encoder=True)
            m_trn = sum(p.numel() for p in base_m.parameters() if p.requires_grad)

            ns = {
                "__builtins__": __builtins__,
                "os": os,
                "gc": gc,
                "csv": __import__("csv"),
                "json": json,
                "shutil": __import__("shutil"),
                "datetime": __import__("datetime").datetime,
                "timezone": __import__("datetime").timezone,
                "nn": nn,
                "torch": torch,
                "LambdaLR": torch.optim.lr_scheduler.LambdaLR,
                "nullcontext": nullcontext,
                "Any": __import__("typing").Any,
                "Optional": __import__("typing").Optional,
                "OUTPUT_ROOT": str(out_root),
                "SPLIT_COUNTS": {"train_normal_95pct": 38, "calibration_normal_5pct": 2},
                "CONFIG": cfg_dict,
                "cfg": types.SimpleNamespace(**cfg_dict),
                "MODEL_PARAM_AUDIT": {"total_trainable_params": m_trn},
                "get_rng_states": lambda gen=None: {},
                "build_e2ad_model": _make_m,
            }
            exec(compile("def unwrap_model(" + opt_block, "cell28_opt", "exec"), ns)
            exec(compile(c40, "cell40_ckpt", "exec"), ns)

            tsd = ns["extract_trainable_state_dict"](base_m)
            assert tsd and all(not k.startswith("edc_encoder.") for k in tsd.keys()), "Encoder weights leaked into checkpoint!"

            # Fresh dir -> "fresh"
            assert ns["resolve_existing_experiment_action"](str(out_root), "auto", cfg_dict, expected_seed=0)[0] == "fresh"

            # Recoverable save & strict reload (with module. normalization)
            opt = torch.optim.AdamW([p for p in base_m.parameters() if p.requires_grad], lr=1e-4)
            sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1000], gamma=0.2)
            gen = torch.Generator().manual_seed(0)
            latest_p = str(out_root / "checkpoints" / "latest.pth")
            final_p = str(out_root / "checkpoints" / "final.pth")
            ns["save_recoverable_checkpoint"](
                latest_p, base_m, opt, sched, None, 50, {"loss_reconstruction": 0.25}, 0, gen, 10.0, [], [], {}
            )
            ckpt_loaded = torch.load(latest_p, map_location="cpu", weights_only=False)
            assert "trainable_state_dict" in ckpt_loaded
            assert all(not k.startswith("edc_encoder.") for k in ckpt_loaded["trainable_state_dict"])
            ns["validate_checkpoint_compatibility"](ckpt_loaded, cfg_dict, expected_seed=0)
            ns["load_trainable_state_strict"](base_m, ckpt_loaded["trainable_state_dict"])

            # Bad/corrupted key mismatch rejection
            bad_sd = dict(ckpt_loaded["trainable_state_dict"])
            bad_sd.pop(next(iter(bad_sd.keys())))
            try:
                ns["load_trainable_state_strict"](base_m, bad_sd)
                raise AssertionError("Expected missing key RuntimeError")
            except RuntimeError as exc:
                assert "mismatch" in str(exc).lower()

            # Policy = "auto" with latest.pth -> "resume"
            act_res, _ = ns["resolve_existing_experiment_action"](str(out_root), "auto", cfg_dict, expected_seed=0)
            assert act_res == "resume"

            # Incompatible latest.pth config -> must raise ValueError cleanly (refusing silent overwrite)
            bad_cfg = dict(cfg_dict, lr_decoder=5e-4)
            bad_ckpt = dict(ckpt_loaded)
            bad_ckpt["config"] = bad_cfg
            torch.save(bad_ckpt, latest_p)
            try:
                ns["resolve_existing_experiment_action"](str(out_root), "auto", cfg_dict, expected_seed=0)
                raise AssertionError("Expected compatibility mismatch failure")
            except ValueError as exc:
                assert "lr_decoder" in str(exc)

            # Completed final.pth -> "completed"
            os.remove(latest_p)
            ns["save_final_checkpoint"](final_p, base_m, 400, {"loss_reconstruction": 0.2}, 0, 10.0)
            (out_root / "logs" / "training_log.csv").write_text("iteration,total_loss\n400,0.2\n", encoding="utf-8")
            act_done, _ = ns["resolve_existing_experiment_action"](str(out_root), "auto", cfg_dict, expected_seed=0, target_num_iter=400)
            assert act_done == "completed"

            # Orphan CSV without valid checkpoint -> "fresh_archived" & moved to recovery_archive_*
            orphan_dir = Path(td) / "orphan_dir"
            (orphan_dir / "logs").mkdir(parents=True, exist_ok=True)
            (orphan_dir / "logs" / "training_log.csv").write_text("orphan\n", encoding="utf-8")
            act_arch, arch_ctx = ns["resolve_existing_experiment_action"](str(orphan_dir), "auto", cfg_dict, expected_seed=0)
            assert act_arch == "fresh_archived" and Path(arch_ctx["archived_to"]).is_dir()
            assert not (orphan_dir / "logs" / "training_log.csv").is_file()

    print("[PASS] Test 7: Lightweight trainable-only checkpoints, compatibility rejection & auto-recovery verified")


def _write_syn_rgb(path: Path, base_val: int, pattern: int) -> None:
    arr = np.full((64, 64, 3), base_val, dtype=np.uint8)
    arr[12:52, 12:52, pattern % 3] = min(255, base_val + 65 + (pattern * 7) % 80)
    arr[24:40, 24:40, (pattern + 1) % 3] = max(0, base_val - 40)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_8_end_to_end_synthetic_cpu_pipeline(cells: list[dict]) -> None:
    with _install_albumentations_stub_if_missing():
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import sklearn
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            confusion_matrix,
            f1_score,
            precision_recall_curve,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
        )
        from torch.utils.data import DataLoader, Dataset

        with tempfile.TemporaryDirectory(prefix="e2ad_b1_e2e_") as td:
            root = Path(td)
            ds_root = root / "isic-2k18"
            for sub in ("train/NORMAL", "test/NORMAL", "test/ABNORMAL"):
                (ds_root / sub).mkdir(parents=True, exist_ok=True)
            for i in range(40):
                _write_syn_rgb(ds_root / "train/NORMAL" / f"ISIC_TR_{i:04d}.png", 80 + (i % 15), i)
            for i in range(6):
                _write_syn_rgb(ds_root / "test/NORMAL" / f"ISIC_TN_{i:04d}.png", 85 + i * 2, i)
                _write_syn_rgb(ds_root / "test/ABNORMAL" / f"ISIC_TA_{i:04d}.png", 170 + i * 5, i + 2)

            out_root = root / "ISIC2018_B1_MedImageInsight_Frozen"
            for sub in ("checkpoints", "logs", "metrics", "plots", "reports", "environment"):
                (out_root / sub).mkdir(parents=True, exist_ok=True)
            (out_root / "environment" / "package_versions.txt").write_text("torch=test\n", encoding="utf-8")
            (out_root / "environment" / "gpu_environment.txt").write_text("CPU synthetic test\n", encoding="utf-8")

            snap = _build_synthetic_snapshot(root / "snap")
            _, fake_st = _make_synthetic_safetensors_pkg(snap)
            hf_hub = root / "_hf_cache"
            hf_hub.mkdir(parents=True, exist_ok=True)
            (hf_hub / "medimageinsigt-v1.0.0.pt").write_bytes(b"0" * 64)
            (hf_hub / "medimageinsight_cache_manifest.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(sys.modules, {"safetensors": fake_st}):
                # Prepare unified execution namespace matching Cells 2..20 prerequisites
                c4_code = "".join(cells[4]["source"])
                c6_code = "".join(cells[6]["source"])
                c8_code = "".join(cells[8]["source"])
                c10_code = "".join(cells[10]["source"])
                c12_code = "".join(cells[12]["source"])
                c14_code = "".join(cells[14]["source"])
                c16_code = "".join(cells[16]["source"])
                c24_code = "".join(cells[24]["source"])
                c26_code = "".join(cells[26]["source"])
                c28_code = "".join(cells[28]["source"])
                c30_code = "".join(cells[30]["source"])
                c40_code = "".join(cells[40]["source"])
                c42_code = "".join(cells[42]["source"]).split("\nassert PREFLIGHT_PASSED and RUN_TRAINING")[0]
                c44_code = "".join(cells[44]["source"])
                c46_code = "".join(cells[46]["source"])
                c48_code = "".join(cells[48]["source"])
                c50_code = "".join(cells[50]["source"])
                c52_code = "".join(cells[52]["source"])
                c54_code = "".join(cells[54]["source"])
                c56_code = "".join(cells[56]["source"])

                # Build shared namespace
                ns = {
                    "__builtins__": __builtins__,
                    "os": os,
                    "sys": sys,
                    "csv": __import__("csv"),
                    "gc": gc,
                    "hashlib": __import__("hashlib"),
                    "json": json,
                    "random": __import__("random"),
                    "shutil": __import__("shutil"),
                    "time": __import__("time"),
                    "zipfile": zipfile,
                    "Counter": __import__("collections").Counter,
                    "nullcontext": nullcontext,
                    "datetime": __import__("datetime").datetime,
                    "timezone": __import__("datetime").timezone,
                    "SimpleNamespace": types.SimpleNamespace,
                    "Any": __import__("typing").Any,
                    "Callable": __import__("typing").Callable,
                    "List": __import__("typing").List,
                    "Optional": __import__("typing").Optional,
                    "Tuple": __import__("typing").Tuple,
                    "Type": __import__("typing").Type,
                    "Union": __import__("typing").Union,
                    "np": np,
                    "pd": pd,
                    "Image": Image,
                    "A": A,
                    "ToTensorV2": ToTensorV2,
                    "plt": plt,
                    "torch": torch,
                    "nn": nn,
                    "F": F,
                    "LambdaLR": torch.optim.lr_scheduler.LambdaLR,
                    "Dataset": Dataset,
                    "DataLoader": DataLoader,
                    "accuracy_score": accuracy_score,
                    "average_precision_score": average_precision_score,
                    "confusion_matrix": confusion_matrix,
                    "f1_score": f1_score,
                    "precision_recall_curve": precision_recall_curve,
                    "precision_score": precision_score,
                    "recall_score": recall_score,
                    "roc_auc_score": roc_auc_score,
                    "roc_curve": roc_curve,
                    "tqdm": (lambda *a, **kw: type("_Q", (), {
                        "__iter__": (lambda self: iter(a[0] if a else [])),
                        "update": (lambda self, n=1: None),
                        "set_postfix": (lambda self, *pa, **pkw: None),
                        "close": (lambda self: None),
                        "__enter__": (lambda self: self),
                        "__exit__": (lambda self, *ea: False),
                    })()),
                    "E2AD": E2AD,
                    "SA": SA,
                    "inspect_davit_training_and_droppath": inspect_davit_training_and_droppath,
                    "HF_REPO_ID": HF_REPO_ID,
                    "HF_REVISION": HF_REVISION,
                    "HF_CHECKPOINT_REVISION": HF_CHECKPOINT_REVISION,
                    "HF_CHECKPOINT_SHA256": HF_CHECKPOINT_SHA256,
                    "HF_CHECKPOINT_SIZE_BYTES": HF_CHECKPOINT_SIZE_BYTES,
                    "HF_CHECKPOINT_BLOB_OID": HF_CHECKPOINT_BLOB_OID,
                    "WEIGHTS_RELATIVE_PATH": WEIGHTS_RELATIVE_PATH,
                    "HF_CACHE_DIR": str(hf_hub),
                    "WORKING_BASE": str(root),
                    "E2AD_REPO_ROOT": str(REPO_ROOT),
                    "GIT_PROVENANCE": {"repo_dir": str(REPO_ROOT), "branch": "research/e1-medimageinsight", "head_commit": "4fb8606"},
                    "PACKAGE_VERSIONS": {"torch": torch.__version__, "albumentations": "stub", "pillow": Image.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
                    "MII_SNAPSHOT_ROOT": str(snap),
                    "MII_MANIFEST_PATH": str(hf_hub / "medimageinsight_cache_manifest.json"),
                    "MII_CACHE_REPORT": {
                        "revision": "8b332dbcc542ca6b84b955269e547533960ab197",
                        "checkpoint_revision": "test_ckpt_rev",
                        "checkpoint_sha256": HF_CHECKPOINT_SHA256,
                        "actual_sha256": HF_CHECKPOINT_SHA256,
                        "checkpoint_size_bytes": HF_CHECKPOINT_SIZE_BYTES,
                        "actual_size_bytes": HF_CHECKPOINT_SIZE_BYTES,
                        "digest_verified": True,
                        "action": "reused",
                    },
                    "ENCODER_WEIGHT_REPORT": {"total_safetensors_keys": 40, "image_encoder_keys": 40, "matched_keys": 40, "coverage": 1.0},
                    "ENCODER_PARAM_REPORT": {"trainable_params": 0, "total_params": 1000, "norms_training": False, "head_training": False},
                    "ENCODER_SHAPE_AUDIT": {"all_passed": True},
                    "MODEL_PARAM_AUDIT": {
                        "total_params": 1000, "frozen_encoder_params": 500, "trainable_encoder_params": 0,
                        "trainable_decoder_1_params": 200, "trainable_decoder_2_params": 200,
                        "trainable_sasc_view1_params": 50, "trainable_sasc_view2_params": 50,
                        "total_trainable_params": 500,
                    },
                    "FORWARD_SMOKE_REPORT": {"all_passed": True, "loss_total": 0.5, "loss_O": 0.5, "loss_T": 0.5, "loss_aux_diagnostic": 0.2},
                    "GRAD_VERIFY_REPORT": {"all_passed": True},
                    "B1_PREFLIGHT_REPORT": {
                        "selected_train_batch_size": 32,
                        "micro_batch_size": 2,
                        "grad_accum_steps": 1,
                        "selected_eval_batch_size": 4,
                        "probe_peak_vram_mb": {"cuda:0": 0.0},
                        "all_passed": True,
                    },
                    "get_rng_states": lambda gen=None: {},
                    "set_rng_states": lambda st, gen=None: None,
                }
                with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}):
                    exec(compile(c4_code, "c4", "exec"), ns)
                    exec(compile(c6_code, "c6", "exec"), ns)
                    # Override paths & iteration counts for fast synthetic 2-update CPU test
                    ns["DATASET_ROOT"] = str(ds_root)
                    ns["OUTPUT_ROOT"] = str(out_root)
                    ns["cfg"].output_root = str(out_root)
                    ns["cfg"].num_train_iter = 2
                    ns["cfg"].num_eval_iter = 1
                    ns["cfg"].checkpoint_freq = 1
                    ns["cfg"].batch_size = 2
                    ns["cfg"].micro_batch_size = 2
                    ns["cfg"].grad_accum_steps = 1
                    ns["cfg"].eval_batch_size = 4
                    ns["cfg"].num_workers = 0
                    ns["cfg"].pin_memory = False
                    ns["cfg"].require_cuda_for_full_training = False
                    ns["cfg"].expected_counts = {"train_normal": 40, "test_normal": 6, "test_abnormal": 6, "total": 52}
                    for k, v in (
                        ("output_root", str(out_root)), ("num_train_iter", 2), ("num_eval_iter", 1),
                        ("checkpoint_freq", 1), ("batch_size", 2), ("micro_batch_size", 2),
                        ("grad_accum_steps", 1), ("eval_batch_size", 4), ("num_workers", 0), ("pin_memory", False),
                    ):
                        ns["CONFIG"][k] = v

                    exec(compile(c8_code, "c8", "exec"), ns)
                    exec(compile(c10_code, "c10", "exec"), ns)
                    exec(compile(c12_code, "c12", "exec"), ns)
                    exec(compile(c14_code, "c14", "exec"), ns)
                    # Also directly verify ChunkedUint8Cache + tensor equivalence on the 52-image set
                    _uc = ns["build_uint8_cache_for_dataset"](ns["DISK_DATASETS"]["train"], desc="test cache", chunk_size=16)
                    _cd = ns["ISICBasicDataset"](
                        ns["DISK_DATASETS"]["train"].img_paths,
                        ns["DISK_DATASETS"]["train"].targets,
                        ns["DISK_DATASETS"]["train"].class_names,
                        "train",
                        ns["SPATIAL_TRANSFORM"],
                        cached_uint8=_uc,
                    )
                    _eq = ns["verify_cached_equivalence"](ns["DISK_DATASETS"]["train"], _cd, num_samples=8)
                    assert _eq["max_abs_diff"] == 0.0
                    _uc.release()
                    exec(compile(c16_code, "c16", "exec"), ns)
                    exec(compile(c24_code.replace('"verify_checkpoint_hash": bool(use_pre)', '"verify_checkpoint_hash": False'), "c24", "exec"), ns)
                    exec(compile(c26_code, "c26", "exec"), ns)
                    exec(compile(c28_code, "c28", "exec"), ns)
                    exec(compile(c30_code, "c30", "exec"), ns)
                    exec(compile(c40_code, "c40", "exec"), ns)
                    exec(compile(c42_code, "c42", "exec"), ns)

                    ns["PREFLIGHT_PASSED"] = True
                    ns["RUN_TRAINING"] = True
                    ns["CAL_LOADER"] = ns["get_eval_loader"](ns["ACTIVE_DATASETS"]["calibration"], batch_size=4)
                    ns["TEST_LOADER"] = ns["get_eval_loader"](ns["ACTIVE_DATASETS"]["test"], batch_size=4)
                    ns["TRAINING_STARTED"] = True
                    ns["TRAIN_SUMMARY"] = ns["run_isic_b1_training"](seed=0, run_dir=str(out_root), policy="auto")
                    ns["TRAINING_COMPLETED"] = True
                    assert ns["TRAIN_SUMMARY"]["completed_iterations"] == 2

                    # Inject latest.pth + dummy file in output root to test ZIP exclusion filters as well
                    assert (out_root / "checkpoints" / "latest.pth").is_file()
                    assert (out_root / "checkpoints" / "final.pth").is_file()
                    (out_root / "checkpoints" / "temp_partial.tmp").write_text("tmp", encoding="utf-8")

                    exec(compile(c44_code, "c44", "exec"), ns)
                    assert len(ns["CAL_DF"]) == 2
                    exec(compile(c46_code, "c46", "exec"), ns)
                    assert len(ns["TEST_PREDS_DF"]) == 12
                    exec(compile(c48_code, "c48", "exec"), ns)
                    assert 0.0 <= ns["FINAL_METRICS"]["auroc"] <= 1.0
                    exec(compile(c50_code, "c50", "exec"), ns)
                    exec(compile(c52_code, "c52", "exec"), ns)
                    # Mirror Section 19's JSON artifact write & Section 22-31 pipeline end-to-end
                    (out_root / "logs" / "b1_preflight.json").write_text(
                        json.dumps(ns["B1_PREFLIGHT_REPORT"]), encoding="utf-8"
                    )
                    exec(compile(c54_code, "c54", "exec"), ns)
                    exec(compile(c56_code, "c56", "exec"), ns)
                    exec(compile("".join(cells[58]["source"]), "c58", "exec"), ns)
                    exec(compile("".join(cells[60]["source"]), "c60", "exec"), ns)

                    rep_txt = (out_root / "reports" / "experiment_report.md").read_text(encoding="utf-8")
                    assert "include_aux_in_loss=False" in rep_txt and "B0 vs B1 Comparison Table" in rep_txt

                    zip_path = Path(ns["ZIP_PATH"])
                    assert zip_path.is_file() and zip_path.stat().st_size > 0
                    with zipfile.ZipFile(zip_path, "r") as zfv:
                        assert zfv.testzip() is None
                        names = set(zfv.namelist())
                        assert set(ns["EXPECTED_B1_ARTIFACTS"]).issubset(names)
                        assert "checkpoints/latest.pth" not in names
                        assert not any(n.endswith((".tmp", ".safetensors", ".dat", ".jpg", ".jpeg")) for n in names)

    print("[PASS] Test 8: Full synthetic 2-update CPU pipeline (split -> cache -> train -> cal -> eval -> CI -> plots -> report -> ZIP) verified")


def test_9_b0_e0_source_immutability() -> None:
    protected = [
        "baselines/",
        "basee/",
        "notebooks/OCT2017_E1_MedImageInsight.ipynb",
        "notebooks/OCT2017_E1_MedImageInsight_RunAll.ipynb",
        "notebooks/APTOS_E1_MedImageInsight.ipynb",
        "notebooks/ISIC2018_E1_MedImageInsight.ipynb",
        "notebooks/BR35H_E1_MedImageInsight.ipynb",
    ]
    status = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *protected],
        text=True,
    ).strip()
    assert not status, f"Protected baselines or prior E1 notebooks modified:\n{status}"
    main_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "main"], text=True).strip()
    assert main_sha == "b4cd89d25d467e52d37210c19dde537becc8504b", f"Unexpected main commit: {main_sha}"
    print("[PASS] Test 9: B0/E0 baselines, `basee/`, `main`, and prior E1 notebooks verified untouched")


def main() -> None:
    cells = test_1_and_2_schema_compile_and_no_input()
    test_3_execution_order_hf_env_and_bootstrap(cells)
    test_4_b1_config_and_controls(cells)
    test_5_synthetic_cpu_frozen_encoder_probe(cells)
    test_6_two_stage_gate(cells)
    test_7_lightweight_checkpoints_and_auto_resume(cells)
    test_8_end_to_end_synthetic_cpu_pipeline(cells)
    test_9_b0_e0_source_immutability()
    print("[ALL ISIC2018 B1 FROZEN NOTEBOOK TESTS PASSED]")


if __name__ == "__main__":
    main()
