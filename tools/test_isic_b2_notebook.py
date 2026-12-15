#!/usr/bin/env python
"""
Automated Offline Verification & Synthetic CPU End-to-End Suite for
`notebooks/B2_MedImageInsight_Trainable_ISIC.ipynb`.

Validates:
  1. Notebook JSON schema, 33-section order (65 cells: 33 md + 32 code), cleared outputs.
  2. AST & `compile()` across all code cells, zero `SyntaxWarning`, zero interactive `input()`.
  3. Top-to-bottom undefined-variable audit, HF cache env-var ordering, and read-only pinned repo bootstrap.
  4. Exact B2 hyperparameters, B0/B1 references, layer-wise LRs, 224x224 preprocessing, and gate defaults.
  5. Live CPU B2 probe: all-stage trainable DaViT + frozen tail, DropPath train/eval, 7-group AdamW
     (foreach=False), warmup+cosine schedule, real 8x gradient checkpointing spy, forward smoke,
     direct TCCL backward + 2-step all-10-group grads, 2-step E1..E4/Dec1..2/SA1..4 weight updates, and gate.
  6. Compact FP16-model/FP32-opt recovery checkpoint & FP32 final inference roundtrip, compatibility
     mismatch rejection, and non-interactive `auto` recovery (fresh, resume, completed, orphan archive).
  7. End-to-end 2-update synthetic CPU gradient-accumulation (`micro=2 x accum=2`, resume `1 -> 2`) pipeline:
     audit -> 95:5 split -> train -> 95th-pct calibration -> test eval -> CIs -> plots -> B0/B1/B2 table ->
     Markdown/text report -> 34-file `ZipFile.testzip()` archive (omitting `latest_recovery.pth` & HF cache).
  8. Immutability of `main`, `basee/`, `baselines/`, and all prior E1/B1 notebooks.
"""

from __future__ import annotations

import ast
import builtins
import gc
import importlib
import io
import json
import math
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

B2_ISIC_NB = REPO_ROOT / "notebooks" / "B2_MedImageInsight_Trainable_ISIC.ipynb"

from models.edc import E2AD, SA  # noqa: E402
from models.resnet_decoder import ResNetDecoder_SC  # noqa: E402
from models.medimageinsight_e2ad import (  # noqa: E402
    HF_CHECKPOINT_BLOB_OID,
    HF_CHECKPOINT_REVISION,
    HF_CHECKPOINT_SHA256,
    HF_CHECKPOINT_SIZE_BYTES,
    HF_REPO_ID,
    HF_REVISION,
    UPSTREAM_DAVIT_RELATIVE_PATH,
    WEIGHTS_RELATIVE_PATH,
    audit_medimageinsight_e2ad_encoder,
    build_medimageinsight_e2ad_encoder,
    inspect_davit_training_and_droppath,
)
from tools.test_e1_medimageinsight_interface import _build_synthetic_snapshot  # noqa: E402
from tools.test_isic_b1_notebook import (  # noqa: E402
    _install_albumentations_stub_if_missing,
    _make_synthetic_safetensors_pkg,
    _write_syn_rgb,
)
from tools.test_oct2017_runall_notebook import _CellTopLevelVisitor  # noqa: E402


class _ChunkMemFile(io.RawIOBase):
    """4 MiB chunk-backed seekable buffer avoiding contiguous io.BytesIO realloc spikes on tight-RAM hosts."""

    def __init__(self, chunk_size: int = 4 * 1024 * 1024):
        super().__init__()
        self.cs = chunk_size
        self.chunks: list[bytearray] = []
        self.pos = 0
        self.size = 0

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    @property
    def nbytes(self) -> int:
        return self.size

    def seek(self, off: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, off)
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + off)
        elif whence == io.SEEK_END:
            self.pos = max(0, self.size + off)
        return self.pos

    def write(self, b) -> int:
        mv = memoryview(b).cast("B")
        n = mv.nbytes
        i = 0
        while i < n:
            ci, co = divmod(self.pos, self.cs)
            while ci >= len(self.chunks):
                self.chunks.append(bytearray(self.cs))
            take = min(n - i, self.cs - co)
            self.chunks[ci][co : co + take] = mv[i : i + take]
            self.pos += take
            i += take
            if self.pos > self.size:
                self.size = self.pos
        return n

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        mv = memoryview(b).cast("B")
        n = min(mv.nbytes, self.size - self.pos)
        i = 0
        while i < n:
            ci, co = divmod(self.pos, self.cs)
            take = min(n - i, self.cs - co)
            mv[i : i + take] = self.chunks[ci][co : co + take]
            self.pos += take
            i += take
        return n

    def close(self) -> None:
        self.pos = 0

    def free(self) -> None:
        self.chunks.clear()
        self.size = 0
        self.pos = 0
        super().close()


def _load_nb() -> dict:
    nb = json.loads(B2_ISIC_NB.read_text(encoding="utf-8"))
    assert isinstance(nb, dict) and "cells" in nb and "metadata" in nb
    assert nb.get("nbformat", 4) == 4
    return nb


def test_1_and_2_schema_compile_and_no_input() -> list[dict]:
    nb = _load_nb()
    cells = nb["cells"]
    assert len(cells) == 65, f"Expected 65 cells (33 md + 32 code), got {len(cells)}"
    md_cells = [c for c in cells if c["cell_type"] == "markdown"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(md_cells) == 33 and len(code_cells) == 32

    md_text = ["".join(c["source"]).strip() for c in md_cells]
    assert md_text[0].startswith("# 1. ")
    for sec in range(2, 34):
        assert md_text[sec - 1].startswith(f"## {sec}. "), f"Section {sec} header mismatch: {md_text[sec - 1][:70]}"

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always", SyntaxWarning)
        for idx, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            assert cell.get("execution_count") is None, f"Cell {idx} has non-None execution_count"
            assert not cell.get("outputs"), f"Cell {idx} has leftover outputs"
            src = "".join(cell["source"])
            tree = ast.parse(src, filename=f"{B2_ISIC_NB.name}#cell_{idx}")
            compile(src, f"{B2_ISIC_NB.name}#cell_{idx}", "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
                    raise AssertionError(f"Interactive input() forbidden in Cell {idx}")

    syn_warns = [str(w.message) for w in wrec if issubclass(w.category, SyntaxWarning)]
    assert not syn_warns, f"Unexpected SyntaxWarnings in notebook: {syn_warns}"
    print("[PASS] Test 1-2: 65-cell JSON schema, 33 ordered sections, AST/compile, cleared outputs & zero input()")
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

    c2 = "".join(cells[2]["source"])
    for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME"):
        assert f'os.environ["{key}"]' in c2
    assert "PYTORCH_CUDA_ALLOC_CONF" in c2 and "expandable_segments:True" in c2
    assert c2.index("PYTORCH_CUDA_ALLOC_CONF") < c2.index("import torch")

    c4 = "".join(cells[4]["source"])
    fn_block = c4.split("def _git_cmd(")[1].split("GIT_PROVENANCE = _bootstrap_b2_repository()")[0]
    fn_src = "def _git_cmd(" + fn_block
    for forbidden in ('"pull"', "'pull'", '"fetch"', "'fetch'", '"checkout"', "'checkout'", '"reset"', "'reset'"):
        assert forbidden not in fn_src, f"Bootstrap must NOT mutate git checkout ({forbidden})"

    pinned_commit = c4.split('EXPECTED_PINNED_COMMIT = "')[1].split('"')[0]
    assert pinned_commit == "4fb8606121e866db4a9f00f5af5ab9752d3a8601"
    anc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", pinned_commit, "HEAD"],
        capture_output=True, text=True, check=False,
    )
    assert anc.returncode == 0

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
    exec(compile(fn_src, "cell4_bootstrap", "exec"), ns)
    pkg_stubs = {"models.medimageinsight_e2ad": fake_stale}
    with mock.patch.dict(sys.modules, pkg_stubs):
        with mock.patch.dict(os.environ, {"E2AD_REPO_ROOT": str(REPO_ROOT)}):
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
                raise AssertionError(f"Unexpected command: {cmd}")
            with mock.patch("subprocess.run", side_effect=_ro_git):
                prov = ns["_bootstrap_b2_repository"]()
                assert prov["provenance_verified"] is True and prov["silent_update_disabled"] is True
        reloaded = importlib.import_module("models.medimageinsight_e2ad")
        assert hasattr(reloaded, "prepare_verified_medimageinsight_cache")

    print("[PASS] Test 3: Top-to-bottom AST undefined-var audit, HF env order & read-only pinned bootstrap verified")


def test_4_b2_config_and_references(cells: list[dict]) -> None:
    c8 = "".join(cells[8]["source"])
    cfg_code = c8.split("def save_b2_configuration(")[0].replace("GPU_COUNT", "2")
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
        "EXPECTED_REPO_URL": "https://github.com/gnanadeep256/E2AD.git",
        "GIT_PROVENANCE": {
            "branch": "research/e1-medimageinsight",
            "head_commit": "4fb8606121e866db4a9f00f5af5ab9752d3a8601",
            "pinned_anchor_commit": "4fb8606121e866db4a9f00f5af5ab9752d3a8601",
        },
        "MEM_INFO": {"effective_available_ram_gb": 20.0},
    }
    with mock.patch("os.makedirs"):
        exec(compile(cfg_code, "cell8_cfg", "exec"), ns)
    cfg = ns["cfg"]

    assert cfg.experiment_name == "B2_MedImageInsight_Trainable_ISIC"
    assert cfg.output_root.replace("\\", "/") == "/kaggle/working/ISIC2018_B2_MedImageInsight_Trainable"
    assert cfg.artifact_zip_path.replace("\\", "/") == "/kaggle/working/ISIC2018_B2_MedImageInsight_Trainable.zip"
    assert cfg.train_encoder is True
    assert cfg.freeze_first_stages == 0
    assert cfg.gradient_checkpointing is True
    assert cfg.include_aux_in_loss is True
    assert abs(cfg.alpha_aux - 0.5) < 1e-12
    assert cfg.bn_pretrain is False and abs(cfg.bn_momentum - 0.01) < 1e-12
    assert cfg.amap_reduction == "mean"
    assert cfg.img_size == 256 and cfg.crop_size == 224 and cfg.medimage_input_size == 224
    assert cfg.seed == 0
    assert abs(cfg.calibration_fraction - 0.05) < 1e-12
    assert abs(cfg.calibration_percentile - 95.0) < 1e-12
    assert cfg.optim == "AdamW" and cfg.adamw_foreach is False
    assert abs(cfg.lr_encoder_e1 - 1e-6) < 1e-12
    assert abs(cfg.lr_encoder_e2 - 2e-6) < 1e-12
    assert abs(cfg.lr_encoder_e3 - 5e-6) < 1e-12
    assert abs(cfg.lr_encoder_e4 - 1e-5) < 1e-12
    assert abs(cfg.lr_sasc - 1e-4) < 1e-12
    assert abs(cfg.lr_decoder - 1e-4) < 1e-12
    assert abs(cfg.weight_decay - 1e-4) < 1e-12 and abs(cfg.grad_clip - 1.0) < 1e-12
    assert cfg.warmup_updates == 20 and abs(cfg.min_lr_ratio - 0.10) < 1e-12
    assert cfg.num_train_iter == 400 and cfg.num_eval_iter == 50 and cfg.checkpoint_freq == 50
    assert cfg.effective_batch_size == 32 and cfg.eval_batch_size == 64
    assert cfg.micro_batch_candidates == [32, 16, 8, 4]
    assert cfg.execution_mode == "t4_amp" and cfg.amp is True and cfg.amp_dtype == "float16"
    assert abs(cfg.preflight_min_vram_headroom_mb - 1024.0) < 1e-9
    assert ns["AUTO_TRAIN_AFTER_PREFLIGHT"] is True
    assert ns["RUN_TRAINING"] is False and ns["PREFLIGHT_PASSED"] is False
    assert "del x, out, raw_loss, scaled_loss" in "".join(cells[46]["source"])

    # Preprocessing check (256->224, no 480)
    c16 = "".join(cells[16]["source"])
    assert "A.Resize(img_size, img_size)" in c16 and "A.CenterCrop(crop_size, crop_size)" in c16
    assert "480" not in c16

    # Check exact B0 and B1 reference values in Section 29 (cell 56)
    c56 = "".join(cells[56]["source"])
    ref_code = "B0_REFERENCE = {" + c56.split("B0_REFERENCE = {")[1].split("METRIC_LABELS")[0]
    ref_ns = {}
    exec(compile(ref_code, "cell56_refs", "exec"), ref_ns)
    assert (ref_ns["B0_REFERENCE"]["tp"], ref_ns["B0_REFERENCE"]["tn"], ref_ns["B0_REFERENCE"]["fp"], ref_ns["B0_REFERENCE"]["fn"]) == (18, 119, 4, 52)
    assert abs(ref_ns["B1_REFERENCE"]["auroc"] - 0.942393) < 1e-9
    assert (ref_ns["B1_REFERENCE"]["tp"], ref_ns["B1_REFERENCE"]["tn"], ref_ns["B1_REFERENCE"]["fp"], ref_ns["B1_REFERENCE"]["fn"]) == (48, 117, 6, 22)
    print("[PASS] Test 4: B2 hyperparameters, discriminative LRs, AMP config, preprocessing & B0/B1 references verified")


def test_5_live_cpu_architecture_grads_step_and_gate(cells: list[dict]) -> None:
    with tempfile.TemporaryDirectory(prefix="e2ad_b2_probe_") as td:
        snap = _build_synthetic_snapshot(Path(td) / "snap")
        _, fake_st = _make_synthetic_safetensors_pkg(snap)

        with mock.patch.dict(sys.modules, {"safetensors": fake_st}), mock.patch.dict(os.environ, {"HF_HUB_CACHE": td}):
            import models.medimageinsight_e2ad as mii_mod

            # Build shared namespace mirroring Cells 5, 14, 15, 16, 17, 18, 20, 21, 22
            c8_cfg = "".join(cells[8]["source"]).split("def save_b2_configuration(")[0]
            ns = {
                "__builtins__": __builtins__,
                "os": os,
                "sys": sys,
                "traceback": __import__("traceback"),
                "gc": gc,
                "math": math,
                "Any": __import__("typing").Any,
                "Dict": __import__("typing").Dict,
                "List": __import__("typing").List,
                "Optional": __import__("typing").Optional,
                "Tuple": __import__("typing").Tuple,
                "Type": __import__("typing").Type,
                "torch": torch,
                "nn": nn,
                "F": F,
                "LambdaLR": torch.optim.lr_scheduler.LambdaLR,
                "tqdm": lambda it, **kw: it,
                "pd": __import__("pandas"),
                "DataLoader": torch.utils.data.DataLoader,
                "nullcontext": nullcontext,
                "SimpleNamespace": types.SimpleNamespace,
                "E2AD": E2AD,
                "SA": SA,
                "ResNetDecoder_SC": ResNetDecoder_SC,
                "inspect_davit_training_and_droppath": inspect_davit_training_and_droppath,
                "audit_medimageinsight_e2ad_encoder": audit_medimageinsight_e2ad_encoder,
                "WORKING_BASE": td,
                "HF_CACHE_DIR": td,
                "HF_REPO_ID": HF_REPO_ID,
                "HF_REVISION": HF_REVISION,
                "HF_CHECKPOINT_REVISION": HF_CHECKPOINT_REVISION,
                "HF_CHECKPOINT_SHA256": HF_CHECKPOINT_SHA256,
                "HF_CHECKPOINT_SIZE_BYTES": HF_CHECKPOINT_SIZE_BYTES,
                "EXPECTED_REPO_URL": "https://github.com/gnanadeep256/E2AD.git",
                "GPU_COUNT": 0,
                "GPU_DEVICES": [],
                "DISK_FREE_GB": 20.0,
                "MII_SNAPSHOT_ROOT": str(snap),
                "GIT_PROVENANCE": {"branch": "research/e1-medimageinsight", "head_commit": "4fb8606", "pinned_anchor_commit": "4fb8606"},
                "MEM_INFO": {"effective_available_ram_gb": 16.0},
            }
            exec(compile(c8_cfg, "c8_cfg", "exec"), ns)
            ns["cfg"].require_cuda_for_full_training = False
            ns["cfg"].micro_batch_size = 16
            ns["cfg"].grad_accum_steps = 2

            # Run Cell 26 (E2AD construction, patching verify_checkpoint_hash=False for synthetic weights)
            c26 = "".join(cells[26]["source"]).replace("verify_hash=True", "verify_hash=False")
            exec(compile(c26, "c26", "exec"), ns)
            assert all(type(getattr(ns["_audit_m"], f"sa{k}")) is ns["_FP32AutocastSafeSA"] for k in range(1, 5))
            rep_sa2 = ns["_audit_m"].sa2._replicate_for_data_parallel()
            assert type(rep_sa2) is ns["_FP32AutocastSafeSA"] and isinstance(rep_sa2, SA)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                assert ns["_audit_m"].sa2(torch.randn(1, 512, 28, 28, dtype=torch.float16)).dtype == torch.float32
            del rep_sa2

            # Run Cell 28 (all 4 DaViT stages trainable, norms/head frozen, DropPath active in train())
            exec(compile("".join(cells[28]["source"]), "c28", "exec"), ns)
            pa = ns["MODEL_PARAM_AUDIT"]
            assert pa["encoder_unused_frozen_params"] > 0
            assert all(pa[f"encoder_e{k}_trainable_params"] > 0 for k in range(1, 5))

            # Run Cell 30 (7-group AdamW foreach=False, warmup+cosine scheduler)
            exec(compile("".join(cells[30]["source"]), "c30", "exec"), ns)
            opt_test = ns["get_b2_optimizer"](ns["_audit_m"])
            lrs0 = ns["extract_group_lrs"](opt_test)
            assert lrs0 == {
                "davit_e1": 1e-6, "davit_e2": 2e-6, "davit_e3": 5e-6, "davit_e4": 1e-5,
                "sasc": 1e-4, "decoder_1": 1e-4, "decoder_2": 1e-4,
            }
            sch_test = ns["get_b2_warmup_cosine_scheduler"](opt_test, 20, 400, 0.10)
            assert abs(sch_test.get_last_lr()[0] - 1e-6 * (1.0 / 20.0)) < 1e-12
            assert abs(sch_test.lr_lambdas[0](19) - 1.0) < 1e-9
            assert abs(sch_test.lr_lambdas[0](399) - 0.10) < 1e-9
            # Verify CPU FP32 AdamW offload wrapper & sub-block gradient checkpointing on multi-child stage
            p_e4_idx = next(idx for idx, p in enumerate(ns["_audit_m"].edc_encoder.davit.blocks[3].parameters()) if p.requires_grad)
            m_off = ns["build_e2ad_b2_model"](pretrained_encoder=False, verify_hash=False)
            opt_off = ns["get_b2_optimizer"](m_off, offload_to_cpu=True)
            sch_off = ns["get_b2_warmup_cosine_scheduler"](opt_off, 20, 400, 0.10)
            p_e4_before = list(m_off.edc_encoder.davit.blocks[3].parameters())[p_e4_idx].detach().clone()
            p_d1_before = m_off.edc_decoder_1.layer1[0].conv1.weight.detach().clone()
            opt_off.zero_grad(set_to_none=True)
            for _micro in range(2):
                out_off = m_off(torch.randn(2, 3, 224, 224))
                (out_off["loss"].mean() / 2.0).backward()
                opt_off.accumulate_micro_grads()
            assert all(p.grad is None for p in m_off.parameters() if p.requires_grad)
            gn_off = ns["compute_b2_stage_grad_norms"](m_off, opt_off)
            assert gn_off["e4"] > 0.0 and gn_off["edc_decoder_1"] > 0.0 and gn_off["sasc_all"] > 0.0
            opt_off.step()
            opt_off.push_to_gpu_params()
            sch_off.step()
            p_e4_after = list(m_off.edc_encoder.davit.blocks[3].parameters())[p_e4_idx].detach()
            assert not torch.equal(p_e4_before, p_e4_after)
            assert not torch.equal(p_d1_before, m_off.edc_decoder_1.layer1[0].conv1.weight.detach())
            sd_off = opt_off.state_dict()
            opt_off2 = ns["get_b2_optimizer"](m_off, offload_to_cpu=True)
            opt_off2.load_state_dict(sd_off)
            opt_off2.sync_from_gpu_params()
            del m_off, opt_off, sch_off, opt_off2, p_e4_before, p_e4_after, p_d1_before, out_off, sd_off, gn_off

            del opt_test, sch_test

            # Run Cell 32 (Real 8x gradient checkpointing call verification + eval 0 calls + sub-block stage test)
            exec(compile("".join(cells[32]["source"]), "c32", "exec"), ns)
            assert ns["GRAD_CKPT_AUDIT"]["train"] == 8 and ns["GRAD_CKPT_AUDIT"]["eval"] == 0

            class _TupleSequential(nn.Sequential):
                def forward(self, *inputs):
                    for module in self._modules.values():
                        inputs = module(*inputs)
                    return inputs

            class _PassthroughSubBlock(nn.Module):
                def __init__(self, dim: int):
                    super().__init__()
                    self.scale = nn.Parameter(torch.ones(1, 1, dim))

                def forward(self, tokens: torch.Tensor, sz):
                    return tokens * self.scale, sz

            m_sub = ns["build_e2ad_b2_model"](pretrained_encoder=False, verify_hash=False)
            m_sub.edc_encoder.davit.blocks[2] = _TupleSequential(
                m_sub.edc_encoder.davit.blocks[2],
                _PassthroughSubBlock(1024),
            )
            sub_stages = ns["_maybe_enable_davit_subblock_ckpt"](m_sub.edc_encoder)
            assert sub_stages == (2,), f"Expected stage 2 subblock checkpointing, got {sub_stages}"
            assert type(m_sub.edc_encoder).__name__.startswith("_SubBlockCkpt_")
            sub_audit = ns["verify_b2_gradient_checkpointing"](m_sub)
            assert sub_audit["train"] == 10 and sub_audit["eval"] == 0, f"Unexpected subblock ckpt audit: {sub_audit}"
            del m_sub, sub_stages, sub_audit

            # Run Cell 34 (AMP setup helpers)
            exec(compile("".join(cells[34]["source"]), "c34", "exec"), ns)

            # Verify Cell 36 steady-state preflight (Phase 1+2 AdamW+accum) rejects <1024M headroom & steps down 4->2
            c36_defs = "".join(cells[36]["source"]).split("B2_PREFLIGHT_JSON =")[0]
            pf_ns = {
                **ns,
                "shutil": __import__("shutil"),
                "ACTIVE_DATASETS": {"train": [0] * 8, "calibration": [0] * 4, "test": [0] * 4},
                "build_resumable_train_loader": lambda *a, micro_batch_size=4, **kw: ([(None, torch.randn(micro_batch_size, 3, 224, 224), torch.zeros(micro_batch_size), [f"tr_{i}.png" for i in range(micro_batch_size)], ["NORMAL"] * micro_batch_size)], None),
                "get_eval_loader": lambda dset, batch_size=2: [(None, torch.randn(min(batch_size, len(dset)), 3, 224, 224), torch.zeros(min(batch_size, len(dset))), ["ev.png"] * min(batch_size, len(dset)), ["NORMAL"] * min(batch_size, len(dset)))],
                "wrap_model_for_devices": lambda m, force_single_gpu=False: (m, torch.device("cpu"), [0] if force_single_gpu else [0, 1]),
                "make_b2_amp_helpers": lambda *a, **kw: (None, nullcontext),
                "EFFECTIVE_BATCH_SIZE": 4,
                "MICRO_BATCH_CANDIDATES": [4, 2],
                "EVAL_CANDIDATE_BATCHES": [2],
                "MIN_REQUIRED_DISK_GB": 0.0,
                "GPU_COUNT": 1,
                "cfg": types.SimpleNamespace(**{**ns["CONFIG"], "require_cuda_for_full_training": False, "effective_batch_size": 4, "preflight_min_vram_headroom_mb": 1024.0}),
            }
            exec(compile(c36_defs, "c36_defs", "exec"), pf_ns)
            tr_peaks = iter([14600.0, 11800.0, 4000.0])  # cand 4 tight (<1024M), cand 2 safe (>=1024M), eval safe
            pf_ns["get_gpu_mem_stats"] = lambda: [{"gpu": 0, "name": "Tesla T4", "alloc_mb": 11000.0, "reserved_mb": 12000.0, "peak_mb": next(tr_peaks), "free_mb": 2000.0, "total_mb": 14911.0}]
            with mock.patch("torch.cuda.is_available", return_value=True), mock.patch("torch.cuda.device_count", return_value=1), mock.patch("torch.cuda.reset_peak_memory_stats"), mock.patch("torch.cuda.empty_cache"):
                pf_res = pf_ns["run_b2_memory_and_disk_preflight"]()
            assert pf_res["all_checks_passed"] is True
            assert pf_res["selected_tier"] == "Tier1_SingleGPU_GPUOpt"
            assert pf_res["train_probes"][0]["batch_size"] == 4 and pf_res["train_probes"][0]["status"] == "LOW_HEADROOM"
            assert pf_res["selected_micro_batch_size"] == 2 and pf_res["selected_grad_accum_steps"] == 2 and pf_res["selected_optimizer_offload"] is False
            del pf_ns, pf_res

            # Verify 3-tier fallback: Tier1 DP -> Tier2 SingleGPU -> Tier3 DP + CPU FP32 AdamW Offload
            pf_ns3 = {
                **ns,
                "shutil": __import__("shutil"),
                "ACTIVE_DATASETS": {"train": [0] * 8, "calibration": [0] * 4, "test": [0] * 4},
                "build_resumable_train_loader": lambda *a, micro_batch_size=4, **kw: ([(None, torch.randn(micro_batch_size, 3, 224, 224), torch.zeros(micro_batch_size), [f"tr_{i}.png" for i in range(micro_batch_size)], ["NORMAL"] * micro_batch_size)], None),
                "get_eval_loader": lambda dset, batch_size=2: [(None, torch.randn(min(batch_size, len(dset)), 3, 224, 224), torch.zeros(min(batch_size, len(dset))), ["ev.png"] * min(batch_size, len(dset)), ["NORMAL"] * min(batch_size, len(dset)))],
                "wrap_model_for_devices": lambda m, force_single_gpu=False: (m, torch.device("cpu"), [0] if force_single_gpu else [0, 1]),
                "make_b2_amp_helpers": lambda *a, **kw: (None, nullcontext),
                "EFFECTIVE_BATCH_SIZE": 4,
                "MICRO_BATCH_CANDIDATES": [4],
                "EVAL_CANDIDATE_BATCHES": [2],
                "MIN_REQUIRED_DISK_GB": 0.0,
                "GPU_COUNT": 2,
                "MEM_INFO": {"effective_available_ram_gb": 16.0},
                "cfg": types.SimpleNamespace(**{**ns["CONFIG"], "require_cuda_for_full_training": False, "effective_batch_size": 4, "preflight_min_vram_headroom_mb": 1024.0}),
            }
            exec(compile(c36_defs, "c36_defs_t3", "exec"), pf_ns3)
            t3_peaks = iter([14600.0, 14500.0, 9000.0, 4000.0])

            def _t3_mem_stats():
                pk = next(t3_peaks)
                return [
                    {"gpu": 0, "name": "Tesla T4", "alloc_mb": 7500.0, "reserved_mb": 8500.0, "peak_mb": pk, "free_mb": 14911.0 - pk, "total_mb": 14911.0},
                    {"gpu": 1, "name": "Tesla T4", "alloc_mb": 6500.0, "reserved_mb": 7500.0, "peak_mb": pk - 500.0, "free_mb": 14911.0 - (pk - 500.0), "total_mb": 14911.0},
                ]

            pf_ns3["get_gpu_mem_stats"] = _t3_mem_stats
            with mock.patch("torch.cuda.is_available", return_value=True), mock.patch("torch.cuda.device_count", return_value=2), mock.patch("torch.cuda.reset_peak_memory_stats"), mock.patch("torch.cuda.empty_cache"):
                pf_t3 = pf_ns3["run_b2_memory_and_disk_preflight"]()
            assert pf_t3["all_checks_passed"] is True
            assert pf_t3["selected_tier"] == "Tier3_DP_CPUOffloadAdamW"
            assert pf_t3["selected_optimizer_offload"] is True
            assert pf_t3["train_probes"][2]["per_gpu_batch_size"] == 2
            assert pf_t3["selected_micro_batch_size"] == 4
            del pf_ns3, pf_t3
            gc.collect()

            # Supply synthetic batches + mock successful preflight report to test Cells 38, 40, 42
            def _syn_train_ldr(dset, micro_batch_size=2, total_micro_batches=2, seed=0, num_workers=0):
                bs = [
                    (None, torch.randn(micro_batch_size, 3, 224, 224), torch.zeros(micro_batch_size), [f"tr_{i}_{j}.png" for j in range(micro_batch_size)], ["NORMAL"] * micro_batch_size)
                    for i in range(total_micro_batches)
                ]
                return bs, None

            ns["ACTIVE_DATASETS"] = {"train": [0] * 10, "calibration": [0] * 4, "test": [0] * 4}
            ns["build_resumable_train_loader"] = _syn_train_ldr
            ns["get_eval_loader"] = lambda dset, batch_size=64: ("ev", len(dset), batch_size)
            ns["ENCODER_WEIGHT_REPORT"] = {"coverage": 1.0}
            ns["B2_PREFLIGHT_REPORT"] = {"all_checks_passed": True, "failures": []}

            # Run Cell 38 (Forward smoke test)
            exec(compile("".join(cells[38]["source"]), "c38", "exec"), ns)
            assert ns["FORWARD_SMOKE_REPORT"]["status"] == "PASS"
            assert ns["FORWARD_SMOKE_REPORT"]["loss_total_requires_grad"] is True

            # Run Cell 40 (Direct TCCL backward + all-10-group 2-step gradient verification)
            exec(compile("".join(cells[40]["source"]), "c40", "exec"), ns)
            gr = ns["GRAD_VERIFY_REPORT"]
            assert gr["status"] == "PASS" and gr["tccl_requires_grad"] is True and gr["tccl_e4_grad_norm"] > 0.0
            assert gr["unused_tail_grads"] == 0
            assert len(gr["step1_norms"]) == 10 and all(v > 0.0 for v in gr["step1_norms"].values())
            for mn in ("sa1", "sa2", "sa3", "sa4"):
                for proj in ("q", "k", "v", "qkv"):
                    assert gr["step2_norms"][f"{mn}_{proj}"] > 0.0

            # Run Cell 42 (6-step warmup parameter update across E1..E4, Dec1..2, SA1..4 & Two-Stage Gate)
            exec(compile("".join(cells[42]["source"]), "c42", "exec"), ns)
            sr = ns["STEP_VERIFY_REPORT"]
            assert sr["status"] == "PASS" and sr["tail_unchanged"] is True and sr["steps_completed"] == 6
            for wk in (
                "e1", "e2", "e3", "e4", "dec1", "dec2",
                "sa1_gamma_step1", "sa2_gamma_step1", "sa3_gamma_step1", "sa4_gamma_step1",
                "sa1_q_step2to6", "sa2_q_step2to6", "sa3_q_step2to6", "sa4_q_step2to6",
                "sa1_k_step2to6", "sa2_k_step2to6", "sa3_k_step2to6", "sa4_k_step2to6",
            ):
                assert sr["weight_l2_deltas"][wk] > 0.0
            assert ns["PREFLIGHT_PASSED"] is True and ns["RUN_TRAINING"] is True

            # Verify gate FAILS CLOSED when CUDA required on CPU or any check fails
            gate_only = "".join(cells[42]["source"]).split("# Enforce Two-Stage Execution Gate\n")[1]
            bad_ns = {
                **ns,
                "RUN_TRAINING": False,
                "PREFLIGHT_PASSED": False,
                "cfg": types.SimpleNamespace(require_cuda_for_full_training=True, micro_batch_size=16, grad_accum_steps=2, eval_batch_size=32),
            }
            try:
                exec(compile(gate_only, "c42_fail", "exec"), bad_ns)
                raise AssertionError("Gate should fail closed when CUDA required on CPU")
            except RuntimeError as exc:
                assert "LOCKED" in str(exc)
            assert bad_ns["PREFLIGHT_PASSED"] is False and bad_ns["RUN_TRAINING"] is False

    print("[PASS] Test 5: All-stage DaViT grads, TCCL grad, 8x ckpt spy, 7-group LRs, warmup-cosine & gate verified")


def test_6_compact_checkpoint_roundtrip_and_auto_resume(cells: list[dict]) -> None:
    with tempfile.TemporaryDirectory(prefix="e2ad_b2_ckpt_") as td:
        snap = _build_synthetic_snapshot(Path(td) / "snap")
        _, fake_st = _make_synthetic_safetensors_pkg(snap)
        out_root = Path(td) / "ISIC2018_B2_MedImageInsight_Trainable"
        for sub in ("checkpoints", "logs", "metrics"):
            (out_root / sub).mkdir(parents=True, exist_ok=True)

        with mock.patch.dict(sys.modules, {"safetensors": fake_st}), mock.patch.dict(os.environ, {"HF_HUB_CACHE": td}):
            c8_cfg = "".join(cells[8]["source"]).split("def save_b2_configuration(")[0]
            ns = {
                "__builtins__": __builtins__,
                "os": os,
                "sys": sys,
                "traceback": __import__("traceback"),
                "gc": gc,
                "csv": __import__("csv"),
                "json": json,
                "math": math,
                "shutil": __import__("shutil"),
                "datetime": __import__("datetime").datetime,
                "timezone": __import__("datetime").timezone,
                "torch": torch,
                "nn": nn,
                "F": F,
                "LambdaLR": torch.optim.lr_scheduler.LambdaLR,
                "tqdm": lambda it, **kw: it,
                "pd": __import__("pandas"),
                "DataLoader": torch.utils.data.DataLoader,
                "nullcontext": nullcontext,
                "SimpleNamespace": types.SimpleNamespace,
                "Any": __import__("typing").Any,
                "Dict": __import__("typing").Dict,
                "List": __import__("typing").List,
                "Optional": __import__("typing").Optional,
                "Tuple": __import__("typing").Tuple,
                "Type": __import__("typing").Type,
                "E2AD": E2AD,
                "SA": SA,
                "ResNetDecoder_SC": ResNetDecoder_SC,
                "WORKING_BASE": td,
                "HF_CACHE_DIR": td,
                "HF_REPO_ID": HF_REPO_ID,
                "HF_REVISION": HF_REVISION,
                "HF_CHECKPOINT_REVISION": HF_CHECKPOINT_REVISION,
                "HF_CHECKPOINT_SHA256": HF_CHECKPOINT_SHA256,
                "HF_CHECKPOINT_SIZE_BYTES": HF_CHECKPOINT_SIZE_BYTES,
                "EXPECTED_REPO_URL": "https://github.com/gnanadeep256/E2AD.git",
                "GPU_COUNT": 0,
                "GPU_DEVICES": [],
                "DISK_FREE_GB": 20.0,
                "MII_SNAPSHOT_ROOT": str(snap),
                "GIT_PROVENANCE": {"branch": "research/e1-medimageinsight", "head_commit": "4fb8606", "pinned_anchor_commit": "4fb8606"},
                "MEM_INFO": {"effective_available_ram_gb": 16.0},
                "SPLIT_COUNTS": {"train_normal_95pct": 38, "calibration_normal_5pct": 2},
                "get_rng_states": lambda gen=None: {"loader_generator": gen.get_state() if gen is not None else None},
            }
            exec(compile(c8_cfg, "c8_cfg", "exec"), ns)
            ns["CONFIG"]["micro_batch_size"] = 16
            ns["CONFIG"]["grad_accum_steps"] = 2
            ns["cfg"].micro_batch_size = 16
            ns["cfg"].grad_accum_steps = 2

            c26 = "".join(cells[26]["source"]).replace("verify_hash=True", "verify_hash=False")
            exec(compile(c26, "c26", "exec"), ns)
            assert all(type(getattr(ns["_audit_m"], f"sa{k}")) is ns["_FP32AutocastSafeSA"] for k in range(1, 5))
            rep_sa2 = ns["_audit_m"].sa2._replicate_for_data_parallel()
            assert type(rep_sa2) is ns["_FP32AutocastSafeSA"] and isinstance(rep_sa2, SA)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                assert ns["_audit_m"].sa2(torch.randn(1, 512, 28, 28, dtype=torch.float16)).dtype == torch.float32
            del rep_sa2
            ns["MODEL_PARAM_AUDIT"] = {
                "total_trainable_params": sum(p.numel() for p in ns["_audit_m"].parameters() if p.requires_grad)
            }
            exec(compile("".join(cells[30]["source"]), "c30", "exec"), ns)
            del ns["_audit_m"]
            # Execute Cell 44 defs, then verify roundtrip (using BytesIO backing if host C: has <1.0 GB free)
            import io
            import shutil as _sh6
            low_disk6 = _sh6.disk_usage(td).free < 1.0 * (1024 ** 3)
            c44_defs = "".join(cells[44]["source"]).split("B2_CKPT_ROUNDTRIP = verify_b2_checkpoint_roundtrip()")[0]
            exec(compile(c44_defs, "c44_defs", "exec"), ns)

            mem_blobs6 = {}
            orig_atomic6 = ns["_atomic_torch_save"]
            orig_load6 = torch.load
            orig_getsize6 = os.path.getsize

            def _t6_save(payload, path):
                if low_disk6:
                    ap = os.path.abspath(str(path))
                    if ap in mem_blobs6:
                        mem_blobs6[ap].free()
                    buf = _ChunkMemFile()
                    torch.save(payload, buf)
                    buf.seek(0)
                    mem_blobs6[ap] = buf
                    Path(path).write_bytes(b"mem_backed_t6")
                else:
                    orig_atomic6(payload, path)

            def _t6_load(f, *a, **kw):
                ap = os.path.abspath(str(f)) if isinstance(f, (str, os.PathLike)) else None
                if ap and ap in mem_blobs6:
                    buf = mem_blobs6[ap]
                    buf.seek(0)
                    return orig_load6(buf, *a, **kw)
                return orig_load6(f, *a, **kw)

            def _t6_size(p):
                ap = os.path.abspath(str(p))
                return mem_blobs6[ap].nbytes if ap in mem_blobs6 else orig_getsize6(p)

            ns["_atomic_torch_save"] = _t6_save
            with mock.patch("torch.load", side_effect=_t6_load), mock.patch("os.path.getsize", side_effect=_t6_size):
                ns["B2_CKPT_ROUNDTRIP"] = ns["verify_b2_checkpoint_roundtrip"]()
                for _b in mem_blobs6.values():
                    _b.free()
                mem_blobs6.clear()
                gc.collect()

                # Verify compatibility mismatch rejection across critical B2 keys
                m_tmp = ns["build_e2ad_b2_model"](pretrained_encoder=False, verify_hash=False)
                opt_tmp = ns["get_b2_optimizer"](m_tmp)
                sch_tmp = ns["get_b2_warmup_cosine_scheduler"](opt_tmp, 20, 400, 0.10)
                gen = torch.Generator().manual_seed(0)
                latest_p = str(out_root / "checkpoints" / "latest_recovery.pth")
                final_p = str(out_root / "checkpoints" / "final_inference.pth")

                assert ns["resolve_existing_experiment_action"](str(out_root), "auto", ns["CONFIG"], expected_seed=0)[0] == "fresh"
                ns["save_b2_recovery_checkpoint"](
                    latest_p, m_tmp, opt_tmp, sch_tmp, None, 50, 100, {"loss_total": 1.0}, 0, gen, 5.0, [], [], [], [], ns["SPLIT_COUNTS"]
                )
                act_res, _ = ns["resolve_existing_experiment_action"](str(out_root), "auto", ns["CONFIG"], expected_seed=0)
                assert act_res == "resume"

                for bad_k, bad_v in (("lr_encoder_e1", 9e-5), ("include_aux_in_loss", False), ("micro_batch_size", 8)):
                    bad_cfg = dict(ns["CONFIG"], **{bad_k: bad_v})
                    try:
                        ns["resolve_existing_experiment_action"](str(out_root), "auto", bad_cfg, expected_seed=0)
                        raise AssertionError(f"Expected ValueError for mismatch on {bad_k}")
                    except ValueError as exc:
                        assert bad_k in str(exc)

                os.remove(latest_p)
                mem_blobs6.pop(os.path.abspath(latest_p), None)
                ns["save_b2_final_inference_checkpoint"](final_p, m_tmp, 400, {"loss_total": 0.9}, 0, 10.0)
                (out_root / "logs" / "training_log.csv").write_text("update,loss_total\n400,0.9\n", encoding="utf-8")
                act_done, _ = ns["resolve_existing_experiment_action"](str(out_root), "auto", ns["CONFIG"], expected_seed=0, target_num_iter=400)
                assert act_done == "completed"

                orphan_dir = Path(td) / "orphan"
                (orphan_dir / "logs").mkdir(parents=True, exist_ok=True)
                (orphan_dir / "logs" / "training_log.csv").write_text("orphan\n", encoding="utf-8")
                act_arch, arch_ctx = ns["resolve_existing_experiment_action"](str(orphan_dir), "auto", ns["CONFIG"], expected_seed=0)
                assert act_arch == "fresh_archived" and Path(arch_ctx["archived_to"]).is_dir()

                for _b in mem_blobs6.values():
                    _b.free()
                mem_blobs6.clear()
                del m_tmp, opt_tmp, sch_tmp
                gc.collect()

    print("[PASS] Test 6: FP16-model/FP32-opt recovery roundtrip, FP32 inference roundtrip & auto-resume verified")


def test_7_end_to_end_synthetic_grad_accum_and_resume_pipeline(cells: list[dict]) -> None:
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

        with tempfile.TemporaryDirectory(prefix="e2ad_b2_e2e_") as td:
            root = Path(td)
            ds_root = root / "isic-2k18"
            for sub in ("train/NORMAL", "test/NORMAL", "test/ABNORMAL"):
                (ds_root / sub).mkdir(parents=True, exist_ok=True)
            for i in range(40):
                _write_syn_rgb(ds_root / "train/NORMAL" / f"ISIC_TR_{i:04d}.png", 80 + (i % 15), i)
            for i in range(6):
                _write_syn_rgb(ds_root / "test/NORMAL" / f"ISIC_TN_{i:04d}.png", 85 + i * 2, i)
                _write_syn_rgb(ds_root / "test/ABNORMAL" / f"ISIC_TA_{i:04d}.png", 170 + i * 5, i + 2)

            snap = _build_synthetic_snapshot(root / "snap")
            _, fake_st = _make_synthetic_safetensors_pkg(snap)
            hf_hub = root / "_hf_cache_medimageinsight" / "hub"
            hf_hub.mkdir(parents=True, exist_ok=True)
            (hf_hub / "medimageinsigt-v1.0.0.pt").write_bytes(b"0" * 64)
            (root / "_hf_cache_medimageinsight" / "medimageinsight_cache_manifest.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(sys.modules, {"safetensors": fake_st}), mock.patch.dict(os.environ, {"HF_HUB_CACHE": td}):
                c44_code = "".join(cells[44]["source"]).split("B2_CKPT_ROUNDTRIP = verify_b2_checkpoint_roundtrip()")[0]
                c46_code = "".join(cells[46]["source"]).split("\nassert PREFLIGHT_PASSED and RUN_TRAINING")[0]

                ns = {
                    "__builtins__": __builtins__,
                    "os": os,
                    "sys": sys,
                    "csv": __import__("csv"),
                    "gc": gc,
                    "hashlib": __import__("hashlib"),
                    "json": json,
                    "math": math,
                    "platform": __import__("platform"),
                    "random": __import__("random"),
                    "shutil": __import__("shutil"),
                    "time": __import__("time"),
                    "traceback": __import__("traceback"),
                    "zipfile": zipfile,
                    "Counter": __import__("collections").Counter,
                    "nullcontext": nullcontext,
                    "datetime": __import__("datetime").datetime,
                    "timezone": __import__("datetime").timezone,
                    "SimpleNamespace": types.SimpleNamespace,
                    "Any": __import__("typing").Any,
                    "Callable": __import__("typing").Callable,
                    "Dict": __import__("typing").Dict,
                    "List": __import__("typing").List,
                    "Optional": __import__("typing").Optional,
                    "Tuple": __import__("typing").Tuple,
                    "Type": __import__("typing").Type,
                    "Union": __import__("typing").Union,
                    "np": np,
                    "pd": pd,
                    "PIL": PIL if "PIL" in globals() else __import__("PIL"),
                    "Image": Image,
                    "A": A,
                    "ToTensorV2": ToTensorV2,
                    "plt": plt,
                    "matplotlib": matplotlib,
                    "torch": torch,
                    "torchvision": __import__("torchvision"),
                    "sklearn": sklearn,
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
                    "ResNetDecoder_SC": ResNetDecoder_SC,
                    "inspect_davit_training_and_droppath": inspect_davit_training_and_droppath,
                    "EXPECTED_REPO_URL": "https://github.com/gnanadeep256/E2AD.git",
                    "EXPECTED_PINNED_COMMIT": "4fb8606121e866db4a9f00f5af5ab9752d3a8601",
                    "HF_REPO_ID": HF_REPO_ID,
                    "HF_REVISION": HF_REVISION,
                    "HF_CHECKPOINT_REVISION": HF_CHECKPOINT_REVISION,
                    "HF_CHECKPOINT_SHA256": HF_CHECKPOINT_SHA256,
                    "HF_CHECKPOINT_SIZE_BYTES": HF_CHECKPOINT_SIZE_BYTES,
                    "WEIGHTS_RELATIVE_PATH": WEIGHTS_RELATIVE_PATH,
                    "WORKING_BASE": str(root),
                    "HF_CACHE_DIR": str(root / "_hf_cache_medimageinsight"),
                    "PACKAGE_VERSIONS": {"torch": torch.__version__, "albumentations": "stub", "pillow": Image.__version__},
                    "GIT_PROVENANCE": {
                        "repo_dir": str(REPO_ROOT),
                        "branch": "research/e1-medimageinsight",
                        "head_commit": "4fb8606121e866db4a9f00f5af5ab9752d3a8601",
                        "pinned_anchor_commit": "4fb8606121e866db4a9f00f5af5ab9752d3a8601",
                    },
                    "MII_SNAPSHOT_ROOT": str(snap),
                    "MII_CACHE_REPORT": {
                        "revision": HF_REVISION,
                        "checkpoint_revision": HF_CHECKPOINT_REVISION,
                        "actual_sha256": HF_CHECKPOINT_SHA256,
                        "actual_size_bytes": HF_CHECKPOINT_SIZE_BYTES,
                        "digest_verified": True,
                    },
                    "ENCODER_WEIGHT_REPORT": {"coverage": 1.0},
                    "GRAD_CKPT_AUDIT": {"train": 8, "eval": 0},
                    "GRAD_VERIFY_REPORT": {"tccl_e4_grad_norm": 1.23e-2},
                    "B2_CKPT_ROUNDTRIP": {"recovery_mb": 100.0, "final_fp32_mb": 98.0},
                    "B2_PREFLIGHT_REPORT": {"all_checks_passed": True},
                }

                with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}):
                    exec(compile("".join(cells[6]["source"]), "c6", "exec"), ns)
                    exec(compile("".join(cells[8]["source"]), "c8", "exec"), ns)

                    # Patch for fast synthetic 2-update (accum=2 x micro=2 = eff_BS 4) + mid-run resume test
                    ns["DATASET_ROOT"] = str(ds_root)
                    out_root = Path(ns["OUTPUT_ROOT"])
                    ns["cfg"].num_train_iter = 2
                    ns["cfg"].num_eval_iter = 1
                    ns["cfg"].checkpoint_freq = 1
                    ns["cfg"].effective_batch_size = 4
                    ns["cfg"].batch_size = 4
                    ns["cfg"].micro_batch_size = 2
                    ns["cfg"].grad_accum_steps = 2
                    ns["cfg"].eval_batch_size = 4
                    ns["cfg"].num_workers = 0
                    ns["cfg"].pin_memory = False
                    ns["cfg"].require_cuda_for_full_training = False
                    ns["cfg"].expected_counts = {"train_normal": 40, "test_normal": 6, "test_abnormal": 6, "total": 52}
                    for k, v in (
                        ("num_train_iter", 2), ("num_eval_iter", 1), ("checkpoint_freq", 1),
                        ("effective_batch_size", 4), ("batch_size", 4), ("micro_batch_size", 2),
                        ("grad_accum_steps", 2), ("eval_batch_size", 4), ("num_workers", 0), ("pin_memory", False),
                    ):
                        ns["CONFIG"][k] = v
                    ns["save_b2_configuration"]()

                    exec(compile("".join(cells[10]["source"]), "c10", "exec"), ns)
                    exec(compile("".join(cells[12]["source"]), "c12", "exec"), ns)
                    exec(compile("".join(cells[14]["source"]), "c14", "exec"), ns)
                    exec(compile("".join(cells[16]["source"]), "c16", "exec"), ns)
                    exec(compile("".join(cells[18]["source"]), "c18", "exec"), ns)

                    c26 = "".join(cells[26]["source"]).replace("verify_hash=True", "verify_hash=False")
                    exec(compile(c26, "c26", "exec"), ns)
                    exec(compile("".join(cells[28]["source"]), "c28", "exec"), ns)
                    exec(compile("".join(cells[30]["source"]), "c30", "exec"), ns)
                    exec(compile("".join(cells[34]["source"]), "c34", "exec"), ns)
                    exec(compile(c44_code, "c44", "exec"), ns)
                    exec(compile(c46_code, "c46", "exec"), ns)

                    ns["PREFLIGHT_PASSED"] = True
                    ns["RUN_TRAINING"] = True
                    ns["CAL_LOADER"] = ns["get_eval_loader"](ns["ACTIVE_DATASETS"]["calibration"], batch_size=4)
                    ns["TEST_LOADER"] = ns["get_eval_loader"](ns["ACTIVE_DATASETS"]["test"], batch_size=4)

                    # Part A: Simulate interruption right after update 1 checkpoint save (+ orphan post-ckpt CSV row)
                    import contextlib
                    import io
                    import shutil as _shutil
                    disk_free7 = _shutil.disk_usage(root).free
                    low_disk = disk_free7 < 1.2 * (1024 ** 3)
                    very_low_disk = disk_free7 < 0.70 * (1024 ** 3)
                    if low_disk:
                        print(f"[INFO] Test 7 BytesIO backing active (disk_free={disk_free7 / 1024**3:.3f} GiB, very_low_disk={very_low_disk})")
                    mem_rec_blobs = {}
                    mem_final_blobs = {}
                    mem_final_sizes = {}
                    zip_mem_blobs = {}
                    orig_atomic_save = ns["_atomic_torch_save"]
                    orig_torch_load = torch.load
                    orig_getsize7 = os.path.getsize
                    orig_replace7 = os.replace
                    orig_zipfile7 = zipfile.ZipFile
                    crash_ctrl = {"armed": True}

                    def _test7_atomic_save(payload, path):
                        ap = os.path.abspath(str(path))
                        if low_disk and str(path).endswith("latest_recovery.pth"):
                            for _b in mem_rec_blobs.values():
                                _b.free()
                            mem_rec_blobs.clear()
                            gc.collect()
                            buf = _ChunkMemFile()
                            torch.save(payload, buf)
                            buf.seek(0)
                            mem_rec_blobs[ap] = buf
                            Path(path).write_bytes(b"mem_backed_recovery_ckpt")
                        elif very_low_disk and str(path).endswith("final_inference.pth"):
                            for _b in mem_rec_blobs.values():
                                _b.free()
                            mem_rec_blobs.clear()
                            for _b in mem_final_blobs.values():
                                _b.free()
                            mem_final_blobs.clear()
                            gc.collect()
                            buf = _ChunkMemFile()
                            torch.save(payload, buf)
                            buf.seek(0)
                            mem_final_blobs[ap] = buf
                            mem_final_sizes[ap] = buf.nbytes
                            Path(path).write_bytes(b"mem_backed_final_ckpt")
                        else:
                            orig_atomic_save(payload, path)
                        if crash_ctrl["armed"] and str(path).endswith("latest_recovery.pth"):
                            crash_ctrl["armed"] = False
                            raise RuntimeError("Simulated Kaggle interruption right after update 1 ckpt")

                    def _test7_torch_load(f, *a, **kw):
                        ap = os.path.abspath(str(f)) if isinstance(f, (str, os.PathLike)) else None
                        if ap and ap in mem_rec_blobs and str(f).endswith("latest_recovery.pth"):
                            buf = mem_rec_blobs.pop(ap)
                            buf.seek(0)
                            res = orig_torch_load(buf, *a, **kw)
                            buf.free()
                            del buf
                            gc.collect()
                            return res
                        if ap and ap in mem_final_blobs and str(f).endswith("final_inference.pth"):
                            buf = mem_final_blobs[ap]
                            buf.seek(0)
                            return orig_torch_load(buf, *a, **kw)
                        return orig_torch_load(f, *a, **kw)

                    def _test7_getsize(p):
                        ap = os.path.abspath(str(p))
                        if ap in mem_rec_blobs:
                            return mem_rec_blobs[ap].nbytes
                        if ap in mem_final_sizes:
                            return mem_final_sizes[ap]
                        if ap in zip_mem_blobs:
                            return zip_mem_blobs[ap].nbytes
                        return orig_getsize7(p)

                    def _test7_replace(src, dst):
                        aps = os.path.abspath(str(src))
                        apd = os.path.abspath(str(dst))
                        if aps in zip_mem_blobs:
                            if apd in zip_mem_blobs:
                                zip_mem_blobs[apd].free()
                            zip_mem_blobs[apd] = zip_mem_blobs.pop(aps)
                            Path(dst).write_bytes(b"mem_backed_zip")
                            if os.path.exists(src):
                                os.remove(src)
                            return
                        orig_replace7(src, dst)

                    class _MemZipProxy7:
                        def __init__(self, target_path, buf, zf_obj):
                            self._target = os.path.abspath(str(target_path))
                            self._buf = buf
                            self._zf = zf_obj

                        def __enter__(self):
                            self._zf.__enter__()
                            return self

                        def __exit__(self, exc_type, exc, tb):
                            ret = self._zf.__exit__(exc_type, exc, tb)
                            self._buf.seek(0)
                            zip_mem_blobs[self._target] = self._buf
                            Path(self._target).write_bytes(b"mem_backed_zip")
                            return ret

                        def write(self, filename, arcname=None, compress_type=None, compresslevel=None):
                            ap = os.path.abspath(str(filename))
                            if ap in mem_final_blobs:
                                m_buf = mem_final_blobs.pop(ap)
                                member = arcname if arcname is not None else os.path.basename(ap)
                                mem_final_sizes[ap] = m_buf.nbytes
                                with self._zf.open(member, "w") as dst_z:
                                    rem = m_buf.size
                                    for chunk in m_buf.chunks:
                                        if rem <= 0:
                                            break
                                        take = min(rem, len(chunk))
                                        dst_z.write(memoryview(chunk)[:take])
                                        rem -= take
                                m_buf.free()
                                del m_buf
                                gc.collect()
                            else:
                                self._zf.write(filename, arcname=arcname, compress_type=compress_type, compresslevel=compresslevel)

                        def __getattr__(self, name):
                            return getattr(self._zf, name)

                    def _test7_zipfile(file, mode="r", *a, **kw):
                        if very_low_disk and isinstance(file, (str, os.PathLike)) and (str(file).endswith(".zip") or str(file).endswith(".zip.tmp")):
                            ap = os.path.abspath(str(file))
                            if "w" in mode:
                                zbuf = _ChunkMemFile()
                                return _MemZipProxy7(ap, zbuf, orig_zipfile7(zbuf, mode=mode, *a, **kw))
                            if "r" in mode and ap in zip_mem_blobs:
                                zbuf = zip_mem_blobs[ap]
                                zbuf.seek(0)
                                return orig_zipfile7(zbuf, mode=mode, *a, **kw)
                        return orig_zipfile7(file, mode=mode, *a, **kw)

                    @contextlib.contextmanager
                    def _cleanup_mem_stores7():
                        try:
                            yield
                        finally:
                            for _store in (mem_rec_blobs, mem_final_blobs, zip_mem_blobs):
                                for _b in _store.values():
                                    _b.free()
                                _store.clear()
                            gc.collect()

                    ns["_atomic_torch_save"] = _test7_atomic_save
                    ns["TRAINING_STARTED"] = True
                    with (
                        mock.patch("torch.load", side_effect=_test7_torch_load),
                        mock.patch("os.path.getsize", side_effect=_test7_getsize),
                        mock.patch("os.replace", side_effect=_test7_replace),
                        mock.patch("zipfile.ZipFile", side_effect=_test7_zipfile),
                        _cleanup_mem_stores7(),
                    ):
                        try:
                            ns["run_isic_b2_training"](seed=0, run_dir=str(out_root), num_train_iter=2, policy="auto")
                            raise AssertionError("Expected simulated interruption at update 1")
                        except RuntimeError as exc:
                            assert "Simulated Kaggle interruption" in str(exc)

                        assert (out_root / "checkpoints" / "latest_recovery.pth").is_file()
                        assert not (out_root / "checkpoints" / "final_inference.pth").is_file()
                        # Inject orphaned partial update row to verify CSV rollback on resume
                        with open(out_root / "logs" / "training_log.csv", "a", encoding="utf-8") as f_orph:
                            row1 = pd.read_csv(out_root / "logs" / "training_log.csv").iloc[0].to_dict()
                            row1["update"] = 999
                            f_orph.write(",".join(str(row1[c]) for c in pd.read_csv(out_root / "logs" / "training_log.csv").columns) + "\n")

                        # Part B: Resume from update 1 -> update 2 cleanly (4 total micro-batches, 2 optimizer updates)
                        ns["TRAIN_SUMMARY"] = ns["run_isic_b2_training"](seed=0, run_dir=str(out_root), num_train_iter=2, policy="auto")
                        for _b in mem_rec_blobs.values():
                            _b.free()
                        mem_rec_blobs.clear()
                        gc.collect()

                        ns["TRAINING_COMPLETED"] = True
                        assert ns["TRAIN_SUMMARY"]["completed_updates"] == 2
                        assert ns["TRAIN_SUMMARY"]["micro_batches_consumed"] == 4
                        assert ns["TRAIN_SUMMARY"]["resumed_or_completed_action"] == "resumed"

                        tr_rows = pd.read_csv(out_root / "logs" / "training_log.csv")
                        lr_rows = pd.read_csv(out_root / "logs" / "learning_rates.csv")
                        assert len(tr_rows) == 2 and list(tr_rows["update"]) == [1, 2], f"CSV rollback failed: {list(tr_rows['update'])}"
                        # Warmup step 1 = 1/20, step 2 (after 1 scheduler.step) = 2/20 -> verify scheduler stepped ONCE per update!
                        assert abs(lr_rows.iloc[1]["davit_e1"] / lr_rows.iloc[0]["davit_e1"] - 2.0) < 1e-6

                        (out_root / "logs" / "b2_preflight.json").write_text(json.dumps(ns["B2_PREFLIGHT_REPORT"]), encoding="utf-8")

                        # Execute Calibration -> Test Eval -> Metrics -> Plots -> Comparison -> Report -> ZIP -> Links -> Summary
                        for cell_i in (48, 50, 52, 54, 56, 58, 60, 62, 64):
                            exec(compile("".join(cells[cell_i]["source"]), f"c{cell_i}", "exec"), ns)

                        assert len(ns["CAL_DF"]) == 2
                        assert len(ns["TEST_PREDS_DF"]) == 12
                        assert (out_root / "reports" / "B2_experiment_report.md").is_file()
                        assert (out_root / "reports" / "B2_experiment_summary.txt").is_file()

                        zip_path = Path(ns["ZIP_PATH"])
                        assert zip_path == root / "ISIC2018_B2_MedImageInsight_Trainable.zip"
                        assert zip_path.is_file() and zip_path.stat().st_size > 0
                        with zipfile.ZipFile(zip_path, "r") as zfv:
                            assert zfv.testzip() is None
                            znames = set(zfv.namelist())
                            assert set(ns["EXPECTED_B2_ARTIFACTS"]).issubset(znames)
                            assert "checkpoints/final_inference.pth" in znames
                            assert "checkpoints/latest_recovery.pth" not in znames
                            assert not any(n.endswith((".tmp", ".safetensors", ".jpg", ".jpeg", ".dat")) for n in znames)

    print("[PASS] Test 7: Full synthetic CPU B2 pipeline (accum=2, resume 1->2, cal -> eval -> plots -> report -> ZIP) verified")


def test_8_immutability_and_no_novelty() -> None:
    protected = [
        "baselines/",
        "basee/",
        "notebooks/OCT2017_E1_MedImageInsight.ipynb",
        "notebooks/OCT2017_E1_MedImageInsight_RunAll.ipynb",
        "notebooks/APTOS_E1_MedImageInsight.ipynb",
        "notebooks/ISIC2018_E1_MedImageInsight.ipynb",
        "notebooks/BR35H_E1_MedImageInsight.ipynb",
        "notebooks/B1_MedImageInsight_Frozen_ISIC.ipynb",
    ]
    status = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *protected],
        text=True,
    ).strip()
    assert not status, f"Protected baselines/notebooks modified:\n{status}"
    main_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "main"], text=True).strip()
    assert main_sha == "b4cd89d25d467e52d37210c19dde537becc8504b"
    print("[PASS] Test 8: `main`, `basee/`, `baselines/`, and all E1/B1 notebooks verified untouched")


def main() -> None:
    cells = test_1_and_2_schema_compile_and_no_input()
    test_3_execution_order_hf_env_and_bootstrap(cells)
    test_4_b2_config_and_references(cells)
    gc.collect()
    test_5_live_cpu_architecture_grads_step_and_gate(cells)
    gc.collect()
    test_6_compact_checkpoint_roundtrip_and_auto_resume(cells)
    gc.collect()
    test_7_end_to_end_synthetic_grad_accum_and_resume_pipeline(cells)
    gc.collect()
    test_8_immutability_and_no_novelty()
    print("[ALL ISIC2018 B2 TRAINABLE NOTEBOOK TESTS PASSED]")


if __name__ == "__main__":
    main()
