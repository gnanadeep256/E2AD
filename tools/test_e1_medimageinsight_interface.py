#!/usr/bin/env python
"""
Automated Offline Syntax, Interface, and Safety Test Suite for E1 (MedImageInsight DaViT in E2AD).

Runs completely offline (no dataset, GPU, or Hugging Face network required) and optionally
also validates against an already-downloaded MedImageInsight snapshot when `--snapshot-root`
or `E2AD_MII_SNAPSHOT_ROOT` is provided and upstream dependencies (`timm`, `einops`, `mup`,
`safetensors`) are installed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.edc import E2AD, SA  # noqa: E402
from models.medimageinsight_e2ad import (  # noqa: E402
    CONFIG_RELATIVE_PATH,
    EXPECTED_CHANNELS,
    HF_CHECKPOINT_BLOB_OID,
    HF_CHECKPOINT_REVISION,
    HF_CHECKPOINT_SHA256,
    HF_REVISION,
    UPSTREAM_DAVIT_RELATIVE_PATH,
    UPSTREAM_REGISTRY_RELATIVE_PATH,
    WEIGHTS_RELATIVE_PATH,
    audit_medimageinsight_e2ad_encoder,
    build_medimageinsight_e2ad_encoder,
    load_vision_weights_into_davit,
    verify_checkpoint_digest,
)
from tools.preflight_medimageinsight_e2ad import (  # noqa: E402
    _verify_gradient_coverage,
    run_e1_notebook_preflight,
)


SYNTHETIC_DAVIT_SOURCE = '''
import torch
import torch.nn as nn

class _DummyConvEmbed(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        k = 7 if stride == 4 else 3
        p = 3 if stride == 4 else 1
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=p)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x, size):
        if x.ndim == 3:
            b, n, c = x.shape
            h, w = size
            x = x.transpose(1, 2).reshape(b, c, h, w)
        y = self.proj(x)
        nh, nw = y.shape[-2], y.shape[-1]
        tokens = y.flatten(2).transpose(1, 2)
        tokens = self.norm(tokens)
        return tokens, (nh, nw)


class _DummyDropPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_training_during_forward = None

    def forward(self, x):
        self.last_training_during_forward = bool(self.training)
        return x


class _DummyBlockStage(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        self.drop_path = _DummyDropPath()

    def forward(self, tokens, size):
        out = self.proj(self.norm1(tokens))
        out = tokens + self.drop_path(out)
        return out, size


class DaViT(nn.Module):
    def __init__(self, embed_dims=(256, 512, 1024, 2048), num_classes=0):
        super().__init__()
        self.embed_dims = list(embed_dims)
        self.convs = nn.ModuleList([
            _DummyConvEmbed(3, embed_dims[0], 4),
            _DummyConvEmbed(embed_dims[0], embed_dims[1], 2),
            _DummyConvEmbed(embed_dims[1], embed_dims[2], 2),
            _DummyConvEmbed(embed_dims[2], embed_dims[3], 2),
        ])
        self.blocks = nn.ModuleList([_DummyBlockStage(d) for d in embed_dims])
        self.norms = nn.LayerNorm(embed_dims[-1])
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(embed_dims[-1], num_classes) if num_classes > 0 else nn.Identity()
        self.head_extra = nn.Linear(embed_dims[-1], 8)
        self.device = torch.device("cpu")

    def custom_init_weights(self, use_original_init=True):
        return None

    def _try_remap_keys(self, state_dict):
        mapped = {}
        for k in state_dict.keys():
            if k.startswith("image_encoder."):
                mapped[k] = k[len("image_encoder."):]
            elif k.startswith("visual."):
                mapped[k] = k[len("visual."):]
            else:
                mapped[k] = k
        return mapped

    def from_state_dict(self, state_dict, prefixes, verbose=False):
        remapped = self._try_remap_keys(state_dict)
        clean = {v: state_dict[k] for k, v in remapped.items() if v in self.state_dict()}
        self.load_state_dict(clean, strict=False)


def create_encoder(config: dict) -> DaViT:
    dims = tuple(config["SPEC"]["EMBED_DIMS"])
    return DaViT(embed_dims=dims, num_classes=int(config.get("NUM_CLASSES", 0)))
'''


SYNTHETIC_CONFIG_YAML = """IMAGE_ENCODER:
  NAME: davit
  IMAGE_SIZE: [256, 256]
  SPEC:
    EMBED_DIMS: [256, 512, 1024, 2048]
    DEPTHS: [1, 1, 9, 1]
    NUM_HEADS: [8, 16, 32, 64]
"""


def _make_fake_safetensors_module(tensor_map: dict):
    mod = types.ModuleType("safetensors")

    class _FakeSafeOpen:
        def __init__(self, path, framework="pt", device="cpu"):
            self._path = path

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def keys(self):
            return list(tensor_map.keys())

        def get_tensor(self, k):
            return tensor_map[k]

    mod.safe_open = _FakeSafeOpen
    return mod


def _build_synthetic_snapshot(tmp_dir: Path) -> Path:
    cfg_path = tmp_dir / CONFIG_RELATIVE_PATH
    davit_path = tmp_dir / UPSTREAM_DAVIT_RELATIVE_PATH
    reg_path = tmp_dir / UPSTREAM_REGISTRY_RELATIVE_PATH
    weights_path = tmp_dir / WEIGHTS_RELATIVE_PATH

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    davit_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_path.write_text(SYNTHETIC_CONFIG_YAML, encoding="utf-8")
    davit_path.write_text(SYNTHETIC_DAVIT_SOURCE, encoding="utf-8")
    reg_path.write_text("# stub registry\n", encoding="utf-8")
    weights_path.write_bytes(b"placeholder-safetensors-for-stub-loader")
    return tmp_dir


def test_python_syntax() -> list:
    py_files = sorted(
        p for p in REPO_ROOT.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    assert py_files, "Expected Python files in repository."
    with tempfile.TemporaryDirectory() as tmp_compile:
        for idx, py_file in enumerate(py_files):
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_file))
            cfile = os.path.join(tmp_compile, f"mod_{idx}.pyc")
            py_compile.compile(str(py_file), cfile=cfile, doraise=True)
    print(f"[PASS] Python syntax & py_compile checked ({len(py_files)} files)")
    return py_files


def test_e1_notebooks_structure() -> dict:
    expected = {
        "OCT2017_E1_MedImageInsight.ipynb": {
            "img_size": 256,
            "encoder_input_size": 256,
            "bn_pretrain": True,
            "stale": ("E2AD_OCT2017",),
        },
        "APTOS_E1_MedImageInsight.ipynb": {
            "img_size": 256,
            "encoder_input_size": 256,
            "bn_pretrain": False,
            "stale": ("aptos_ea2d_artifacts",),
        },
        "ISIC2018_E1_MedImageInsight.ipynb": {
            "img_size": 256,
            "encoder_input_size": 224,
            "bn_pretrain": False,
            "stale": ("ISIC2018_E2AD_Results",),
        },
        "BR35H_E1_MedImageInsight.ipynb": {
            "img_size": 256,
            "encoder_input_size": 256,
            "bn_pretrain": False,
            "stale": ("BR35H_E2AD_Results",),
        },
    }
    required_resume_keys = (
        "experiment_variant",
        "backbone",
        "encoder_revision",
        "encoder_checkpoint_revision",
        "encoder_checkpoint_sha256",
        "encoder_freeze_first_stages",
        "encoder_gradient_checkpointing",
        "encoder_input_size",
    )

    stats = {}
    for nb_name, spec in expected.items():
        nb_path = REPO_ROOT / "notebooks" / nb_name
        assert nb_path.is_file(), f"Missing E1 notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        all_text = "\n".join("".join(c["source"]) for c in nb["cells"])

        for c in code_cells:
            src = "".join(c["source"])
            if src.strip():
                compile(src, f"{nb_name}", "exec")
            assert c.get("execution_count") is None, f"{nb_name} has stale execution_count"
            assert not c.get("outputs"), f"{nb_name} has un-cleared outputs"

        assert "RUN_TRAINING = False" in all_code, f"{nb_name} missing RUN_TRAINING = False"
        assert not re.search(r"RUN_TRAINING\s*=\s*True", all_code), f"{nb_name} has RUN_TRAINING = True in code"
        assert '"backbone": "medimageinsight_davit"' in all_code, f"{nb_name} missing medimageinsight_davit backbone"
        assert '"encoder_freeze_first_stages": 0' in all_code, f"{nb_name} freeze_first_stages != 0"
        assert "run_e1_notebook_preflight(" in all_code, f"{nb_name} missing run_e1_notebook_preflight"
        assert "requires_grad" in all_code, f"{nb_name} optimizer must filter requires_grad"

        if nb_name == "APTOS_E1_MedImageInsight.ipynb":
            assert "best_train_ckpt_p" not in all_code, "APTOS E1 must omit per-improvement best_train_objective.pth writes"
            assert '"checkpoints/best_train_objective.pth"' not in all_code, "APTOS E1 expected_artifacts must not require best_train_objective.pth"
            assert "best_train_objective_loss" in all_code and "best_train_loss" in all_code and "best_it" in all_code

        for k in required_resume_keys:
            assert f'"{k}"' in all_code, f"{nb_name} missing CRITICAL_RESUME_KEYS entry {k}"

        if spec["encoder_input_size"] == 224:
            assert 'CROP_SIZE = 224' in all_code and '"encoder_input_size": int(CROP_SIZE)' in all_code, (
                f"{nb_name} must preserve crop_size=224"
            )
        else:
            assert '"encoder_input_size": 256' in all_code, f"{nb_name} must preserve encoder_input_size=256"

        for bad in spec["stale"]:
            assert bad not in all_text, f"{nb_name} retains stale E0 artifact name {bad!r}"

        stats[nb_name] = {"total_cells": len(nb["cells"]), "code_cells": len(code_cells)}

    print(f"[PASS] E1 notebooks verified ({len(stats)} notebooks): {stats}")
    return stats


def test_resnet50_backwards_compatibility() -> None:
    m_oct = E2AD(img_size=256, bn_pretrain=True, encoder_name="resnet50", pretrained_encoder=False)
    assert m_oct.encoder_has_batchnorm is True
    n_params = sum(p.numel() for p in m_oct.parameters() if p.requires_grad)
    assert n_params == 51_107_116, f"Expected 51,107,116 ResNet50 E2AD params, got {n_params}"

    m_oct.train()
    x = torch.randn(2, 3, 256, 256)
    out = m_oct(x)
    assert m_oct.edc_encoder.training is False, "ResNet50 bn_pretrain=True must keep encoder eval() in forward"
    assert torch.isfinite(out["loss"]).all()

    try:
        E2AD(encoder_name="nonexistent_encoder", pretrained_encoder=False)
        raise AssertionError("Invalid encoder_name should raise ValueError")
    except ValueError:
        pass
    print(f"[PASS] ResNet-50 backwards compatibility (params={n_params:,}, bn_pretrain eval preserved)")


def test_medimageinsight_interface_on_snapshot(snapshot_root: Path, use_fake_safetensors: bool) -> None:
    orig_st = sys.modules.get("safetensors")
    # Clear vendor module cache so snapshot_root changes work cleanly across calls.
    for k in [name for name in sys.modules if name.startswith("_e2ad_medimageinsight_vendor")]:
        sys.modules.pop(k, None)

    try:
        # 1. Verify SafeTensors coverage validation (>=99% pass, <99% failure) when using fake/stubbed SafeTensors.
        if use_fake_safetensors:
            from models.medimageinsight_e2ad import _import_upstream_davit, _load_encoder_config
            davit_mod = _import_upstream_davit(snapshot_root)
            tmp_cfg = _load_encoder_config(snapshot_root / CONFIG_RELATIVE_PATH, (256, 256))
            ref_davit = davit_mod.create_encoder(tmp_cfg)
            full_tensors = {f"visual.{k}": v.clone() for k, v in ref_davit.state_dict().items()}

            sys.modules["safetensors"] = _make_fake_safetensors_module(full_tensors)
            rep = load_vision_weights_into_davit(ref_davit, snapshot_root / WEIGHTS_RELATIVE_PATH, min_coverage=0.99)
            assert rep["coverage"] == 1.0, f"Expected 100% mapped coverage, got {rep}"

            partial_tensors = {"lang_encoder.foo": torch.zeros(2), "visual.norms.weight": torch.ones(2048)}
            sys.modules["safetensors"] = _make_fake_safetensors_module(partial_tensors)
            try:
                load_vision_weights_into_davit(ref_davit, snapshot_root / WEIGHTS_RELATIVE_PATH, min_coverage=0.99)
                raise AssertionError("Partial SafeTensors coverage (<99%) must fail loudly")
            except RuntimeError:
                pass

            # Restore full map for pretrained=True build test below.
            sys.modules["safetensors"] = _make_fake_safetensors_module(full_tensors)

        # 2. Verify encoder construction with pretrained=True + zero unused trainable params at all freeze levels.
        enc_pretrained = build_medimageinsight_e2ad_encoder(
            input_size=256,
            pretrained=True,
            freeze_first_stages=0,
            gradient_checkpointing=True,
            snapshot_root=str(snapshot_root),
        )
        rep256 = audit_medimageinsight_e2ad_encoder(enc_pretrained, input_size=256, batch_size=2)
        assert rep256["feature_shapes"] == [(2, 256, 64, 64), (2, 512, 32, 32), (2, 1024, 16, 16), (2, 2048, 8, 8)]
        assert rep256["param_report"]["unused_norms_trainable"] == 0
        assert rep256["param_report"]["unused_head_trainable"] == 0

        for freeze_k in (0, 1, 2, 3, 4):
            enc_k = build_medimageinsight_e2ad_encoder(
                input_size=224,
                pretrained=False,
                freeze_first_stages=freeze_k,
                gradient_checkpointing=False,
                snapshot_root=str(snapshot_root),
            )
            enc_k.train()
            p_rep = enc_k.stage_parameter_report()
            assert p_rep["unused_norms_trainable"] == 0 and p_rep["unused_head_trainable"] == 0
            for idx, st in enumerate(p_rep["stages"]):
                assert st["frozen"] == (idx < freeze_k)
                if idx < freeze_k:
                    assert enc_k.davit.blocks[idx].training is False
                else:
                    assert enc_k.davit.blocks[idx].training is True
            if hasattr(enc_k.davit, "norms") and enc_k.davit.norms is not None:
                assert enc_k.davit.norms.training is False
            if hasattr(enc_k.davit, "head") and enc_k.davit.head is not None:
                assert enc_k.davit.head.training is False

        # 3. Verify E2AD wiring + bn_pretrain DropPath preservation + 256 & 224 gradients + optimizer step.
        for inp_size, bn_flag in ((256, True), (224, False)):
            m = E2AD(
                img_size=inp_size,
                train_encoder=True,
                bn_pretrain=bn_flag,
                encoder_name="medimageinsight_davit",
                pretrained_encoder=True,
                encoder_kwargs={
                    "input_size": inp_size,
                    "freeze_first_stages": 0,
                    "gradient_checkpointing": True,
                    "snapshot_root": str(snapshot_root),
                },
            )
            assert m.encoder_has_batchnorm is False
            m.train()
            x = torch.randn(2, 3, inp_size, inp_size)
            out = m(x)

            # DaViT must stay in training mode even when bn_pretrain=True (OCT2017 parity!).
            assert m.edc_encoder.training is True
            for blk in m.edc_encoder.davit.blocks:
                assert blk.training is True
                dp = getattr(blk, "drop_path", None)
                if dp is not None and hasattr(dp, "last_training_during_forward"):
                    assert dp.last_training_during_forward is True, "DropPath must remain in training mode!"

            expected_amap_hw = (inp_size + 3) // 4
            assert out["p_all_1"].shape == (2, 1, expected_amap_hw, expected_amap_hw)
            assert out["p_all_2"].shape == (2, 1, expected_amap_hw, expected_amap_hw)
            for k in ("loss", "loss_O", "loss_T", "loss_aux"):
                assert torch.isfinite(out[k]).all()

            p_before = m.edc_encoder.first_trainable_parameter().detach().clone()
            d_before = m.edc_decoder_1.layer1[0].conv1.weight.detach().clone()
            opt = torch.optim.AdamW(
                [
                    {"params": [p for p in m.edc_encoder.parameters() if p.requires_grad], "lr": 1e-5},
                    {"params": [p for p in m.parameters() if p.requires_grad and id(p) not in {id(q) for q in m.edc_encoder.parameters()}], "lr": 5e-4},
                ],
                weight_decay=1e-4,
            )
            opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
            for attr in ("norms", "head"):
                mod = getattr(m.edc_encoder.davit, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        assert id(p) not in opt_ids, f"Frozen `davit.{attr}` parameter leaked into optimizer!"
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            stage_grads, mod_grads = _verify_gradient_coverage(m, freeze_first_stages=0)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

            assert not torch.equal(p_before, m.edc_encoder.first_trainable_parameter().detach())
            assert not torch.equal(d_before, m.edc_decoder_1.layer1[0].conv1.weight.detach())

            with tempfile.TemporaryDirectory() as tmp_json_dir:
                json_out = Path(tmp_json_dir) / "oct2017_e1_preflight.json"
                real_sample = torch.randn(2, 3, inp_size, inp_size)
                preflight_res = run_e1_notebook_preflight(
                    input_size=inp_size,
                    bn_pretrain=bn_flag,
                    lr_decoder=5e-4,
                    lr_encoder=1e-5,
                    weight_decay=1e-4,
                    grad_clip=1.0,
                    snapshot_root=str(snapshot_root),
                    pretrained=True,
                    freeze_first_stages=0,
                    gradient_checkpointing=True,
                    target_global_bs=32,
                    use_amp=False,
                    sample_batch_fn=lambda bs: real_sample[:bs],
                    git_provenance={"branch": "research/e1-medimageinsight", "head_commit": "7f70556a418e02f64da096cb98b9ca60785ff928"},
                    gate_audit={"run_training_flag_before_preflight": False, "e1_isolated_output_dir": True},
                    output_json_paths=[str(json_out)],
                )
                assert preflight_res["passed_micro"] is True
                assert preflight_res["stage_audit"]["real_orig"]["all_finite"] is True
                assert preflight_res["stage_audit"]["real_rot180"]["all_finite"] is True
                assert preflight_res["forward_losses"]["p1_to_p6_finite"] is True
                assert preflight_res["forward_losses"]["equation_abs_diff"] < 1e-5
                dp = preflight_res["droppath_training_checks"]
                assert dp["droppath_active_in_trainable_stages"] == dp["droppath_total_in_trainable_stages"] > 0
                assert dp["norms_training"] is False and dp["head_training"] is False
                assert preflight_res["optimizer_coverage"]["frozen_tail_in_optimizer"] == 0
                assert preflight_res["optimizer_step_weight_changes"]["encoder_updated"] is True
                assert preflight_res["optimizer_step_weight_changes"]["decoder_updated"] is True
                assert json_out.is_file() and json.loads(json_out.read_text(encoding="utf-8"))["checkpoint_sha256"] == HF_CHECKPOINT_SHA256
            print(
                f"[PASS] E1 E2AD Interface ({inp_size}x{inp_size}, bn_pretrain={bn_flag}) | "
                f"amap={tuple(out['p_all_1'].shape)} | stages={len(stage_grads)} | dec/sa={len(mod_grads)}"
            )
    finally:
        if orig_st is None:
            sys.modules.pop("safetensors", None)
        else:
            sys.modules["safetensors"] = orig_st
        for k in [name for name in sys.modules if name.startswith("_e2ad_medimageinsight_vendor")]:
            sys.modules.pop(k, None)


def test_immutable_revisions_and_digest() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION), f"HF_REVISION must be 40-char commit SHA, got {HF_REVISION!r}"
    assert HF_CHECKPOINT_REVISION == f"sha256:{HF_CHECKPOINT_SHA256}"
    assert len(HF_CHECKPOINT_SHA256) == 64 and len(HF_CHECKPOINT_BLOB_OID) == 40
    with tempfile.TemporaryDirectory() as tmp:
        payload = b"medimageinsight-digest-unit-test"
        p = Path(tmp) / "dummy.pt"
        p.write_bytes(payload)
        good_sha = hashlib.sha256(payload).hexdigest()
        res = verify_checkpoint_digest(p, expected_sha256=good_sha, expected_size=len(payload))
        assert res["checkpoint_revision"] == f"sha256:{good_sha}"
        try:
            verify_checkpoint_digest(p, expected_sha256="0" * 64, expected_size=len(payload))
            raise AssertionError("Digest mismatch should raise RuntimeError")
        except RuntimeError:
            pass
    print(f"[PASS] Immutable HF repo rev ({HF_REVISION}) & checkpoint digest checks")


def test_e0_baselines_and_provenance() -> None:
    bdir = REPO_ROOT / "baselines" / "E0"
    prov_path = bdir / "BASELINE_PROVENANCE.md"
    assert prov_path.is_file(), f"Missing {prov_path}"
    prov_text = prov_path.read_text(encoding="utf-8")

    expected_e0 = {
        "OCT2017.ipynb": ("OCT2017_E1_MedImageInsight.ipynb", 35),
        "APTOS.ipynb": ("APTOS_E1_MedImageInsight.ipynb", 45),
        "ea2d-isic.ipynb": ("ISIC2018_E1_MedImageInsight.ipynb", 53),
        "BR35H.ipynb": ("BR35H_E1_MedImageInsight.ipynb", 34),
    }
    for e0_name, (e1_name, cell_count) in expected_e0.items():
        e0_p = bdir / e0_name
        e1_p = REPO_ROOT / "notebooks" / e1_name
        assert e0_p.is_file(), f"Missing stripped E0 baseline: {e0_p}"
        nb = json.loads(e0_p.read_text(encoding="utf-8"))
        assert len(nb["cells"]) == cell_count, f"{e0_name}: expected {cell_count} cells, got {len(nb['cells'])}"
        for c in nb["cells"]:
            assert not c.get("outputs"), f"{e0_name} retains cell outputs"
            assert not c.get("attachments"), f"{e0_name} retains attachments"
            if c.get("cell_type") == "code":
                assert c.get("execution_count") is None, f"{e0_name} retains execution_count"
                src = "".join(c.get("source", []))
                if src.strip():
                    compile(src, e0_name, "exec")

        e0_sha = hashlib.sha256(e0_p.read_bytes()).hexdigest()
        e1_sha = hashlib.sha256(e1_p.read_bytes()).hexdigest()
        assert e0_sha in prov_text, f"{e0_name} SHA-256 missing in BASELINE_PROVENANCE.md"
        assert e1_sha in prov_text, f"{e1_name} SHA-256 missing in BASELINE_PROVENANCE.md"

    metrics_dir = bdir / "metrics"
    assert metrics_dir.is_dir()
    for p in metrics_dir.rglob("*"):
        if p.is_file():
            assert p.suffix.lower() not in (".pth", ".pt", ".safetensors", ".zip", ".png", ".jpg", ".jpeg"), (
                f"Disallowed binary/checkpoint file in baselines/E0/metrics: {p}"
            )

    print(f"[PASS] baselines/E0 stripped copies (4 notebooks) & BASELINE_PROVENANCE.md verified")


def test_gitignore_and_baseline_preservation() -> None:
    protected_samples = [
        "weights.safetensors",
        "checkpoint.pt",
        "model.pth",
        "run.ckpt",
        "weights.bin",
        "model.h5",
        ".env",
        ".env.production",
        "kaggle.json",
        "my_token.txt",
        "service_credentials.json",
        "OCT2017_E1_MedImageInsight_Results/model.pth",
        ".hf_cache/model.safetensors",
        "2024.09.27/medimageinsigt-v1.0.0.pt",
        "aptos_e1_medimageinsight_artifacts/final.pth",
        "aptos_e1_medimageinsight_artifacts/report.json",
        "E1_MedImageInsight_OCT2017/final.pth",
        "E1_MedImageInsight_OCT2017/report.json",
        "data/sample.jpg",
        "datasets/kermany/img.jpeg",
        "datasets/custom/sample.jpg",
        "OCT2017/train/img.jpg",
        "hf_cache/token",
        "bundle.zip",
    ]
    unignored = []
    for rel in protected_samples:
        cp = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=str(REPO_ROOT),
            check=False,
        )
        if cp.returncode != 0:
            unignored.append(rel)
    assert not unignored, f"Sensitive/artifact paths NOT ignored by .gitignore: {unignored}"

    # Verify datasets/ Python code, baselines/E0/metrics/*, and repo image assets outside dataset dirs are NOT ignored!
    for code_rel in (
        "datasets/dataset.py",
        "datasets/data_utils.py",
        "datasets/new_e1_module.py",
        "baselines/E0/metrics/oct2017/metrics_evaluation_metrics.json",
        "baselines/E0/metrics/aptos/evaluation_metrics.json",
        "baselines/E0/metrics/isic2018/metrics_final_metrics.json",
        "baselines/E0/metrics/br35h/evaluation_metrics.json",
        "figures/architecture_diagram.jpg",
        "research/e1_medimageinsight/preview.jpeg",
    ):
        cp = subprocess.run(
            ["git", "check-ignore", "-q", code_rel],
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert cp.returncode != 0, f".gitignore must NOT ignore tracked source/reference path {code_rel}"

    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=str(REPO_ROOT), text=True).strip()
    assert branch == "research/e1-medimageinsight", f"Unexpected branch: {branch!r}"
    main_sha = subprocess.check_output(["git", "rev-parse", "main"], cwd=str(REPO_ROOT), text=True).strip()
    assert main_sha == "b4cd89d25d467e52d37210c19dde537becc8504b", f"main moved unexpectedly: {main_sha}"

    status_out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True)
    for line in status_out.splitlines():
        path = line[3:].strip()
        assert not path.startswith("notebooks/E2AD_"), f"Baseline notebook touched: {line}"

    print(f"[PASS] .gitignore ({len(protected_samples)} ignored + datasets/*.py trackable) & baseline safety checks")


def test_bootstrap_provenance_guards() -> None:
    """Execute Cell 4's _verify_and_sync_e1_git_repo directly to confirm stale/wrong repos fail loudly."""
    oct_nb = json.loads((REPO_ROOT / "notebooks" / "OCT2017_E1_MedImageInsight.ipynb").read_text(encoding="utf-8"))
    cell4_src = "".join(oct_nb["cells"][4]["source"])
    assert "oct2017_e1_preflight.json" in "".join(oct_nb["cells"][26]["source"])
    assert "verify_checkpoint_hash" in "".join(oct_nb["cells"][17]["source"])

    start = cell4_src.index("EXPECTED_E1_REMOTE_SLUG =")
    end = cell4_src.index("def _bootstrap_e2ad_e1_repo")
    ns = {"os": os}
    exec(cell4_src[start:end], ns)
    verify_fn = ns["_verify_and_sync_e1_git_repo"]

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        # 1. Missing .git must fail
        non_git = tdir / "non_git"
        non_git.mkdir()
        try:
            verify_fn(str(non_git), try_fetch=False)
            raise AssertionError("Non-git repo must fail")
        except RuntimeError:
            pass

        # 2. Wrong origin remote must fail
        bad_remote = tdir / "bad_remote"
        subprocess.run(["git", "init", str(bad_remote)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(bad_remote), "remote", "add", "origin", "https://github.com/other/wrong.git"], check=True)
        (bad_remote / "models").mkdir()
        (bad_remote / "models" / "medimageinsight_e2ad.py").write_text("# stub", encoding="utf-8")
        try:
            verify_fn(str(bad_remote), try_fetch=False)
            raise AssertionError("Wrong remote origin must fail")
        except RuntimeError:
            pass

        # 3. Matching origin remote but dirty tree / wrong ancestor must fail
        subprocess.run(["git", "-C", str(bad_remote), "remote", "set-url", "origin", "https://github.com/gnanadeep256/E2AD.git"], check=True)
        try:
            verify_fn(str(bad_remote), try_fetch=False)
            raise AssertionError("Dirty repo must fail")
        except RuntimeError:
            pass

        subprocess.run(["git", "-C", str(bad_remote), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(bad_remote), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(bad_remote), "checkout", "-b", "research/e1-medimageinsight"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(bad_remote), "add", "."], check=True)
        subprocess.run(["git", "-C", str(bad_remote), "commit", "-m", "unrelated history"], check=True, capture_output=True)
        try:
            verify_fn(str(bad_remote), try_fetch=False)
            raise AssertionError("Commit lacking anchor ancestor must fail")
        except RuntimeError:
            pass

        # 4. Isolated copy of REPO_ROOT .git (clean tree, real anchor commit present) must pass!
        import shutil
        good_clone = tdir / "good_e2ad"
        good_clone.mkdir()
        shutil.copytree(REPO_ROOT / ".git", good_clone / ".git")
        subprocess.run(["git", "-C", str(good_clone), "reset", "--hard", "research/e1-medimageinsight"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(good_clone), "remote", "set-url", "origin", "https://github.com/gnanadeep256/E2AD.git"], check=True)
        prov = verify_fn(str(good_clone), try_fetch=False)
        assert prov["provenance_verified"] is True and prov["branch"] == "research/e1-medimageinsight"

    print("[PASS] Hardened _bootstrap_e2ad_e1_repo provenance checks (rejects non-git/wrong-remote/dirty/stale, accepts verified descendant)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-root", type=str, default=os.environ.get("E2AD_MII_SNAPSHOT_ROOT"))
    args = parser.parse_args()

    test_python_syntax()
    test_immutable_revisions_and_digest()
    test_e1_notebooks_structure()
    test_bootstrap_provenance_guards()
    test_e0_baselines_and_provenance()
    test_resnet50_backwards_compatibility()

    with tempfile.TemporaryDirectory() as tmp:
        syn_root = _build_synthetic_snapshot(Path(tmp))
        test_medimageinsight_interface_on_snapshot(syn_root, use_fake_safetensors=True)

    if args.snapshot_root:
        real_root = Path(args.snapshot_root)
        test_medimageinsight_interface_on_snapshot(real_root, use_fake_safetensors=False)
        print(f"[PASS] Verified against supplied MedImageInsight snapshot: {real_root}")

    test_gitignore_and_baseline_preservation()
    print("[ALL E1 INTERFACE TESTS PASSED]")


if __name__ == "__main__":
    main()
