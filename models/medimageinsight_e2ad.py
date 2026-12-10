"""
Shared MedImageInsight DaViT encoder adapter for the E2AD four-stage interface.

This module replaces only the ResNet-50 encoder (`self.edc_encoder`) while
preserving the exact E2AD four-stage spatial NCHW contract:
    _, E1, E2, E3, E4 = encoder(images)
    pooled_e4 = encoder.avgpool(E4)

For the published MedImageInsight configuration (`davit_v1`, `2024.09.27/config.yaml`),
the genuine spatial stages before global pooling already produce channels:
    [256, 512, 1024, 2048]
at strides [4, 8, 16, 32], matching ResNet-50 layers 1..4 without projection
adapters or spatial interpolation:
    - Input 256x256 (OCT2017, APTOS2019, BR35H): 64x64, 32x32, 16x16, 8x8
    - Input 224x224 (ISIC2018):                  56x56, 28x28, 14x14, 7x7

Unused upstream modules (`davit.norms` and `davit.head`) are explicitly frozen
(`requires_grad=False`, `.eval()`) so zero unused trainable parameters remain.

Upstream references:
    - Model hub / weights: https://huggingface.co/lion-ai/MedImageInsights
    - DaViT implementation: MedImageInsight/ImageEncoder/davit_v1.py
    - Published config:     2024.09.27/config.yaml
    - SafeTensors vision:   2024.09.27/vision_model/medimageinsigt-v1.0.0.pt
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

LOGGER = logging.getLogger(__name__)

HF_REPO_ID = "lion-ai/MedImageInsights"
# Pinned immutable Hugging Face repository commit SHA and LFS checkpoint SHA-256/OID.
HF_REVISION = "8b332dbcc542ca6b84b955269e547533960ab197"
HF_CHECKPOINT_SHA256 = "5eeda63bf616a61664bc95b2c09d3b3d7125209e635678bd3f5f324e9bdb1414"
HF_CHECKPOINT_BLOB_OID = "7f0cbb233d8517b706d752e66ca50320812a9313"
HF_CHECKPOINT_SIZE_BYTES = 2464060700
HF_CHECKPOINT_REVISION = f"sha256:{HF_CHECKPOINT_SHA256}"
CONFIG_RELATIVE_PATH = "2024.09.27/config.yaml"
WEIGHTS_RELATIVE_PATH = "2024.09.27/vision_model/medimageinsigt-v1.0.0.pt"
UPSTREAM_DAVIT_RELATIVE_PATH = "MedImageInsight/ImageEncoder/davit_v1.py"
UPSTREAM_REGISTRY_RELATIVE_PATH = "MedImageInsight/ImageEncoder/registry.py"

EXPECTED_CHANNELS: Tuple[int, int, int, int] = (256, 512, 1024, 2048)
_UNSET = object()


def verify_checkpoint_digest(
    checkpoint_path: Union[str, Path],
    expected_sha256: Any = _UNSET,
    expected_size: Any = _UNSET,
) -> dict:
    """Verify exact size and SHA-256 digest of the SafeTensors vision checkpoint."""
    exp_sha = HF_CHECKPOINT_SHA256 if expected_sha256 is _UNSET else expected_sha256
    exp_sz = HF_CHECKPOINT_SIZE_BYTES if expected_size is _UNSET else expected_size
    p = Path(checkpoint_path)
    if not p.is_file():
        raise FileNotFoundError(f"MedImageInsight checkpoint missing: {p}")
    actual_size = p.stat().st_size
    if exp_sz is not None and actual_size != int(exp_sz):
        raise RuntimeError(
            f"MedImageInsight checkpoint size mismatch at {p}: "
            f"actual={actual_size} != expected={exp_sz}."
        )
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    actual_sha256 = h.hexdigest()
    if exp_sha and actual_sha256.lower() != str(exp_sha).lower():
        raise RuntimeError(
            f"MedImageInsight checkpoint SHA-256 mismatch at {p}: "
            f"actual={actual_sha256} != expected={exp_sha}."
        )
    return {
        "checkpoint": str(p),
        "size_bytes": actual_size,
        "sha256": actual_sha256,
        "blob_oid": HF_CHECKPOINT_BLOB_OID,
        "checkpoint_revision": f"sha256:{actual_sha256}",
    }


def _find_cached_snapshot_dir(cache_dir: Optional[str], revision: str) -> Optional[Path]:
    """Locate an existing local Hugging Face snapshot directory without network access."""
    hub_sub = Path("models--" + HF_REPO_ID.replace("/", "--")) / "snapshots" / str(revision)
    roots = [
        cache_dir,
        os.environ.get("HF_HUB_CACHE"),
        os.environ.get("HUGGINGFACE_HUB_CACHE"),
        os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
    ]
    seen: set[str] = set()
    for root in roots:
        if not root:
            continue
        for candidate in (Path(root) / hub_sub, Path(root) / "hub" / hub_sub):
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_dir():
                return candidate
    return None


def _required_snapshot_paths(snapshot_root: Union[str, Path]) -> list[Path]:
    base = Path(snapshot_root)
    return [
        base / CONFIG_RELATIVE_PATH,
        base / WEIGHTS_RELATIVE_PATH,
        base / UPSTREAM_DAVIT_RELATIVE_PATH,
        base / UPSTREAM_REGISTRY_RELATIVE_PATH,
    ]


def _prepare_medimageinsight_assets_impl(
    cache_dir: Optional[str] = None,
    revision: str = HF_REVISION,
    force_download: bool = False,
    verify_checkpoint_hash: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Reuse or download config, DaViT source, registry, and SafeTensors weights at pinned revision."""
    if not revision or len(str(revision)) < 40:
        raise ValueError(
            f"MedImageInsight HF revision must be an immutable 40-char commit SHA, got {revision!r}."
        )

    cache_status = "DOWNLOADED_FRESH"
    local_dir: Optional[str] = None
    digest_info: Optional[dict[str, Any]] = None

    if not force_download:
        cached_snap = _find_cached_snapshot_dir(cache_dir, revision)
        if cached_snap is not None:
            weights_p = cached_snap / WEIGHTS_RELATIVE_PATH
            if weights_p.is_file() and verify_checkpoint_hash:
                # Reject corrupt or mismatched cached checkpoints immediately rather than masking them.
                digest_info = verify_checkpoint_digest(weights_p)
            if all(p.is_file() for p in _required_snapshot_paths(cached_snap)):
                local_dir = str(cached_snap)
                cache_status = "REUSED_EXISTING_CACHE"

    if local_dir is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required. Install requirements_e1_medimageinsight.txt first."
            ) from exc

        allow_patterns = [
            CONFIG_RELATIVE_PATH,
            WEIGHTS_RELATIVE_PATH,
            UPSTREAM_DAVIT_RELATIVE_PATH,
            UPSTREAM_REGISTRY_RELATIVE_PATH,
        ]
        kwargs: dict[str, Any] = {
            "repo_id": HF_REPO_ID,
            "revision": revision,
            "allow_patterns": allow_patterns,
            "force_download": force_download,
        }
        if cache_dir:
            kwargs["cache_dir"] = cache_dir

        if not force_download:
            try:
                offline_dir = snapshot_download(**kwargs, local_files_only=True)
                offline_weights = Path(offline_dir) / WEIGHTS_RELATIVE_PATH
                if offline_weights.is_file() and verify_checkpoint_hash:
                    digest_info = verify_checkpoint_digest(offline_weights)
                if all(p.is_file() for p in _required_snapshot_paths(offline_dir)):
                    local_dir = offline_dir
                    cache_status = "REUSED_EXISTING_CACHE"
            except RuntimeError:
                raise
            except Exception:
                local_dir = None

        if local_dir is None:
            local_dir = snapshot_download(**kwargs, local_files_only=False)
            cache_status = "DOWNLOADED_FRESH"

    required = _required_snapshot_paths(local_dir)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "MedImageInsight snapshot is incomplete. Missing: " + ", ".join(missing)
        )

    weights_path = Path(local_dir) / WEIGHTS_RELATIVE_PATH
    if verify_checkpoint_hash and digest_info is None:
        digest_info = verify_checkpoint_digest(weights_path)

    resolved_rev = resolve_snapshot_revision(local_dir)
    if resolved_rev != str(revision):
        raise RuntimeError(
            f"MedImageInsight snapshot revision mismatch: expected={revision}, actual={resolved_rev} ({local_dir})."
        )

    actual_size = int(weights_path.stat().st_size)
    report: dict[str, Any] = {
        "repo_id": HF_REPO_ID,
        "revision": str(revision),
        "resolved_snapshot_revision": resolved_rev,
        "checkpoint_relative_path": WEIGHTS_RELATIVE_PATH,
        "checkpoint_path": str(weights_path),
        "snapshot_root": str(local_dir),
        "cache_status": cache_status,
        "expected_size_bytes": HF_CHECKPOINT_SIZE_BYTES,
        "actual_size_bytes": actual_size,
        "expected_sha256": HF_CHECKPOINT_SHA256,
        "actual_sha256": digest_info["sha256"] if digest_info else None,
        "checkpoint_revision": digest_info["checkpoint_revision"] if digest_info else HF_CHECKPOINT_REVISION,
        "blob_oid": HF_CHECKPOINT_BLOB_OID,
        "digest_verified": bool(digest_info is not None),
        "requires_hf_token": False,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    LOGGER.info("MedImageInsight assets ready (%s) under %s (rev=%s)", cache_status, local_dir, revision)
    return local_dir, report


def prepare_medimageinsight_assets(
    cache_dir: Optional[str] = None,
    revision: str = HF_REVISION,
    force_download: bool = False,
    verify_checkpoint_hash: bool = True,
) -> str:
    """Download or reuse config, DaViT source, registry, and SafeTensors vision weights at pinned revision."""
    local_dir, _ = _prepare_medimageinsight_assets_impl(
        cache_dir=cache_dir,
        revision=revision,
        force_download=force_download,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )
    return local_dir


def prepare_verified_medimageinsight_cache(
    cache_dir: Optional[str] = None,
    revision: str = HF_REVISION,
    force_download: bool = False,
    verify_checkpoint_hash: bool = True,
    manifest_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Reuse or download verified MedImageInsight assets and atomically persist a cache manifest JSON."""
    local_dir, report = _prepare_medimageinsight_assets_impl(
        cache_dir=cache_dir,
        revision=revision,
        force_download=force_download,
        verify_checkpoint_hash=verify_checkpoint_hash,
    )
    if manifest_path is not None:
        mpath = Path(manifest_path)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        report["manifest_path"] = str(mpath)
        tmp_p = Path(str(mpath) + ".tmp")
        tmp_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_p, mpath)
    return report


def resolve_snapshot_revision(snapshot_root: Union[str, Path]) -> str:
    """Resolve immutable Hugging Face commit SHA from a local snapshot directory if available."""
    p = Path(snapshot_root).resolve()
    if p.parent.name == "snapshots" and len(p.name) >= 40:
        return p.name
    return HF_REVISION


def _import_upstream_davit(snapshot_root: Union[str, Path]):
    """
    Import upstream MedImageInsight/ImageEncoder/davit_v1.py without executing
    MedImageInsight/__init__.py (which imports UniCLModel and language stack).
    """
    image_encoder_dir = Path(snapshot_root) / "MedImageInsight" / "ImageEncoder"
    if not (image_encoder_dir / "davit_v1.py").is_file():
        raise FileNotFoundError(f"Missing upstream DaViT source in {image_encoder_dir}")

    package_name = "_e2ad_medimageinsight_vendor"
    image_package_name = package_name + ".ImageEncoder"

    root_pkg = sys.modules.get(package_name)
    if root_pkg is None:
        root_pkg = types.ModuleType(package_name)
        root_pkg.__path__ = [str(image_encoder_dir.parent)]
        root_pkg.__package__ = package_name
        sys.modules[package_name] = root_pkg
    else:
        root_pkg.__path__ = [str(image_encoder_dir.parent)]

    image_pkg = sys.modules.get(image_package_name)
    if image_pkg is None:
        image_pkg = types.ModuleType(image_package_name)
        image_pkg.__path__ = [str(image_encoder_dir)]
        image_pkg.__package__ = image_package_name
        sys.modules[image_package_name] = image_pkg
    else:
        image_pkg.__path__ = [str(image_encoder_dir)]

    module_name = image_package_name + ".davit_v1"
    if module_name in sys.modules:
        return sys.modules[module_name]
    importlib.invalidate_caches()
    return importlib.import_module(module_name)


def _load_encoder_config(config_path: Path, input_size: Tuple[int, int]) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to read 2024.09.27/config.yaml.") from exc

    with config_path.open("r", encoding="utf-8") as handle:
        full_config = yaml.safe_load(handle)

    if "IMAGE_ENCODER" not in full_config:
        raise KeyError("MedImageInsight config has no IMAGE_ENCODER section.")

    encoder_config = dict(full_config["IMAGE_ENCODER"])
    encoder_config["IMAGE_SIZE"] = [int(input_size[0]), int(input_size[1])]
    encoder_config["NUM_CLASSES"] = 0

    spec = dict(encoder_config["SPEC"])
    spec.setdefault("STANDPARAM", True)
    encoder_config["SPEC"] = spec
    return encoder_config


def load_vision_weights_into_davit(
    davit: nn.Module,
    checkpoint_path: Path,
    min_coverage: float = 0.99,
) -> dict:
    """
    Selectively load image-encoder weights from SafeTensors (.pt) into DaViT on CPU.

    Although the checkpoint file has a `.pt` extension, upstream UniCLModel loads
    it as a SafeTensors archive and remaps `visual.` prefixes -> `image_encoder.`
    followed by DaViT._try_remap_keys.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("safetensors is required to read MedImageInsight weights.") from exc

    image_state: dict[str, torch.Tensor] = {}
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as safe_file:
        all_keys = list(safe_file.keys())
        for key in all_keys:
            if key.startswith("image_encoder."):
                image_state[key] = safe_file.get_tensor(key)
            elif key.startswith("visual."):
                image_state["image_encoder." + key[len("visual."):]] = safe_file.get_tensor(key)

    if not image_state:
        raise RuntimeError(
            "No `image_encoder.*` or `visual.*` tensors found in SafeTensors archive: "
            f"{checkpoint_path}"
        )

    if not hasattr(davit, "from_state_dict") or not hasattr(davit, "_try_remap_keys"):
        raise TypeError("Upstream DaViT object lacks `from_state_dict` / `_try_remap_keys`.")

    # Place DaViT on CPU while loading; caller wraps/moves final E2AD model to CUDA.
    davit.device = torch.device("cpu")

    remapped = davit._try_remap_keys(image_state)
    model_keys = set(davit.state_dict().keys())
    matched_keys = set()
    for mapped_key in remapped.values():
        stripped = (
            mapped_key[len("image_encoder."):]
            if mapped_key.startswith("image_encoder.")
            else mapped_key
        )
        if stripped in model_keys:
            matched_keys.add(stripped)

    missing_keys = sorted(model_keys - matched_keys)
    coverage = len(matched_keys) / max(1, len(model_keys))
    if coverage < min_coverage:
        raise RuntimeError(
            f"MedImageInsight weight mapping coverage is {coverage:.2%} (< {min_coverage:.2%}). "
            f"Missing keys (first 25): {missing_keys[:25]}"
        )

    davit.from_state_dict(image_state, ["*"], verbose=False)
    return {
        "checkpoint": str(checkpoint_path),
        "safetensors_keys_total": len(all_keys),
        "image_encoder_tensors": len(image_state),
        "model_state_keys": len(model_keys),
        "matched_model_keys": len(matched_keys),
        "coverage": float(coverage),
        "missing_keys": missing_keys,
    }


class MedImageInsightE2ADEncoder(nn.Module):
    """
    E2AD-compatible MedImageInsight DaViT encoder exposing four native spatial stages.

    Interface contract:
        _, E1, E2, E3, E4 = encoder(images)
        pooled = encoder.avgpool(E4).view(B, -1)

    Stage channels:
        E1: 256, E2: 512, E3: 1024, E4: 2048
    """

    def __init__(
        self,
        davit: nn.Module,
        input_size: Tuple[int, int] = (256, 256),
        freeze_first_stages: int = 0,
        gradient_checkpointing: bool = True,
        weight_report: Optional[dict] = None,
        resolved_revision: str = HF_REVISION,
        resolved_checkpoint_revision: str = HF_CHECKPOINT_REVISION,
    ):
        super().__init__()
        if len(getattr(davit, "convs", [])) != 4 or len(getattr(davit, "blocks", [])) != 4:
            raise ValueError("Expected four native DaViT stages (`convs` and `blocks`).")

        dims = tuple(int(x) for x in davit.embed_dims)
        if dims != EXPECTED_CHANNELS:
            raise ValueError(
                f"Unexpected DaViT stage channels {dims}; E2AD requires {EXPECTED_CHANNELS}."
            )

        if not 0 <= int(freeze_first_stages) <= 4:
            raise ValueError("freeze_first_stages must be in [0, 4].")

        self.davit = davit
        self.backbone_name = "medimageinsight_davit"
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.freeze_first_stages = int(freeze_first_stages)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.weight_report = dict(weight_report or {})
        self.resolved_revision = resolved_revision
        self.resolved_checkpoint_revision = resolved_checkpoint_revision
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self._apply_stage_freezing()

    def _freeze_unused_modules(self) -> None:
        """Freeze DaViT post-pool LayerNorm (`norms`) and `head`, unused by spatial E1..E4 extraction."""
        for attr in ("norms", "head"):
            mod = getattr(self.davit, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = False
                mod.eval()

    def _apply_stage_freezing(self) -> None:
        # Freeze everything on self.davit first so no unused attribute stays trainable.
        for p in self.davit.parameters():
            p.requires_grad = False

        # Enable gradients strictly on trainable spatial stages >= freeze_first_stages.
        for stage_idx, (conv, block) in enumerate(zip(self.davit.convs, self.davit.blocks)):
            trainable = stage_idx >= self.freeze_first_stages
            for p in conv.parameters():
                p.requires_grad = trainable
            for p in block.parameters():
                p.requires_grad = trainable

        self._freeze_unused_modules()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen stages deterministically in eval() so DropPath is disabled on frozen layers.
        for stage_idx in range(self.freeze_first_stages):
            self.davit.convs[stage_idx].eval()
            self.davit.blocks[stage_idx].eval()
        # Keep unused tail modules in eval() always.
        for attr in ("norms", "head"):
            mod = getattr(self.davit, attr, None)
            if mod is not None:
                mod.eval()
        return self

    def first_trainable_parameter(self) -> Optional[nn.Parameter]:
        """Return first active trainable stage parameter (used for smoke/gradient probes)."""
        for stage_idx in range(self.freeze_first_stages, 4):
            for mod in (self.davit.blocks[stage_idx], self.davit.convs[stage_idx]):
                for p in mod.parameters():
                    if p.requires_grad:
                        return p
        return None

    def stage_parameter_report(self) -> dict:
        stages = []
        for idx, (conv, block) in enumerate(zip(self.davit.convs, self.davit.blocks)):
            params = list(conv.parameters()) + list(block.parameters())
            tot = sum(p.numel() for p in params)
            trn = sum(p.numel() for p in params if p.requires_grad)
            stages.append({
                "stage": idx + 1,
                "channels": EXPECTED_CHANNELS[idx],
                "total_params": tot,
                "trainable_params": trn,
                "frozen": trn == 0,
            })
        norms_mod = getattr(self.davit, "norms", None)
        head_mod = getattr(self.davit, "head", None)
        norms_params = list(norms_mod.parameters()) if norms_mod is not None else []
        head_params = list(head_mod.parameters()) if head_mod is not None else []
        return {
            "stages": stages,
            "unused_norms_total": sum(p.numel() for p in norms_params),
            "unused_norms_trainable": sum(p.numel() for p in norms_params if p.requires_grad),
            "unused_head_total": sum(p.numel() for p in head_params),
            "unused_head_trainable": sum(p.numel() for p in head_params if p.requires_grad),
            "total_params": sum(p.numel() for p in self.parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def forward(self, images: torch.Tensor, train_again: bool = False):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected RGB NCHW input tensor, received shape={tuple(images.shape)}")

        tokens = images
        spatial_size = (int(images.shape[-2]), int(images.shape[-1]))
        stage_maps = []

        for stage_idx, (conv, block) in enumerate(zip(self.davit.convs, self.davit.blocks)):
            tokens, spatial_size = conv(tokens, spatial_size)

            use_ckpt = (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and any(p.requires_grad for p in block.parameters())
            )
            if use_ckpt:
                tokens, spatial_size = torch_checkpoint.checkpoint(
                    block, tokens, spatial_size, use_reentrant=False
                )
            else:
                tokens, spatial_size = block(tokens, spatial_size)

            batch_size, num_tokens, channels = tokens.shape
            height, width = int(spatial_size[0]), int(spatial_size[1])
            if num_tokens != height * width:
                raise RuntimeError(
                    f"DaViT stage {stage_idx + 1}: num_tokens={num_tokens} != H*W={height * width}."
                )
            if channels != EXPECTED_CHANNELS[stage_idx]:
                raise RuntimeError(
                    f"DaViT stage {stage_idx + 1}: channels={channels}, expected={EXPECTED_CHANNELS[stage_idx]}."
                )

            feat = tokens.transpose(1, 2).reshape(batch_size, channels, height, width).contiguous()
            stage_maps.append(feat)

        # First tuple slot is ignored by E2AD (`_, E1, E2, E3, E4 = self.edc_encoder(x)`).
        return stage_maps[0], stage_maps[0], stage_maps[1], stage_maps[2], stage_maps[3]


# Preserve backwards-compatible alias if any script references double-E spelling.
MedImageInsightE2ADEEncoder = MedImageInsightE2ADEncoder


def build_medimageinsight_e2ad_encoder(
    input_size: Union[int, Sequence[int]] = 256,
    pretrained: bool = True,
    freeze_first_stages: int = 0,
    gradient_checkpointing: bool = True,
    revision: str = HF_REVISION,
    snapshot_root: Optional[str] = None,
    cache_dir: Optional[str] = None,
    verify_checkpoint_hash: bool = False,
) -> MedImageInsightE2ADEncoder:
    """
    Construct E2AD-compatible MedImageInsight DaViT encoder on CPU.

    Note:
        `pretrained=False` initializes the identical DaViT geometry cleanly and is
        intended only for unit tests or immediate strict checkpoint restoration.
    """
    if isinstance(input_size, int):
        input_hw = (int(input_size), int(input_size))
    else:
        if len(input_size) != 2:
            raise ValueError(f"input_size must be int or (H, W), got {input_size}")
        input_hw = (int(input_size[0]), int(input_size[1]))

    if snapshot_root is None:
        snapshot_root = prepare_medimageinsight_assets(
            cache_dir=cache_dir, revision=revision, verify_checkpoint_hash=bool(pretrained or verify_checkpoint_hash)
        )

    snapshot_path = Path(snapshot_root)
    config_path = snapshot_path / CONFIG_RELATIVE_PATH
    checkpoint_path = snapshot_path / WEIGHTS_RELATIVE_PATH

    davit_module = _import_upstream_davit(snapshot_path)
    encoder_config = _load_encoder_config(config_path, input_hw)
    davit = davit_module.create_encoder(encoder_config)
    davit.custom_init_weights(use_original_init=True)

    weight_report: dict[str, Any] = {}
    ckpt_revision = HF_CHECKPOINT_REVISION
    if pretrained:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"MedImageInsight SafeTensors checkpoint not found at {checkpoint_path}; "
                "refusing random initialization fallback."
            )
        if verify_checkpoint_hash:
            digest_info = verify_checkpoint_digest(checkpoint_path)
            ckpt_revision = digest_info["checkpoint_revision"]
        weight_report = load_vision_weights_into_davit(davit, checkpoint_path)
        weight_report["checkpoint_revision"] = ckpt_revision
        weight_report["checkpoint_blob_oid"] = HF_CHECKPOINT_BLOB_OID

    davit.device = torch.device("cpu")
    return MedImageInsightE2ADEncoder(
        davit=davit,
        input_size=input_hw,
        freeze_first_stages=freeze_first_stages,
        gradient_checkpointing=gradient_checkpointing,
        weight_report=weight_report,
        resolved_revision=resolve_snapshot_revision(snapshot_path),
        resolved_checkpoint_revision=ckpt_revision,
    )


def inspect_davit_training_and_droppath(encoder: MedImageInsightE2ADEncoder) -> dict:
    """Inspect training mode across DaViT stages, DropPath submodules, and frozen tail modules."""
    stages = []
    droppath_modules = []
    for stage_idx, (conv, block) in enumerate(zip(encoder.davit.convs, encoder.davit.blocks)):
        expected_train = (stage_idx >= encoder.freeze_first_stages) and bool(encoder.training)
        dp_in_stage = []
        for mod_name, submod in block.named_modules():
            cls_name = type(submod).__name__
            if "droppath" in cls_name.lower() or "stochasticdepth" in cls_name.lower():
                entry = {
                    "stage": stage_idx + 1,
                    "module": mod_name,
                    "class": cls_name,
                    "training": bool(submod.training),
                    "drop_prob": getattr(submod, "drop_prob", getattr(submod, "p", None)),
                }
                dp_in_stage.append(entry)
                droppath_modules.append(entry)
        stages.append({
            "stage": stage_idx + 1,
            "frozen": stage_idx < encoder.freeze_first_stages,
            "conv_training": bool(conv.training),
            "block_training": bool(block.training),
            "expected_training": expected_train,
            "droppath_count": len(dp_in_stage),
            "droppath_active_count": sum(1 for d in dp_in_stage if d["training"]),
        })

    norms_mod = getattr(encoder.davit, "norms", None)
    head_mod = getattr(encoder.davit, "head", None)
    return {
        "encoder_training": bool(encoder.training),
        "freeze_first_stages": int(encoder.freeze_first_stages),
        "stages": stages,
        "droppath_modules_total": len(droppath_modules),
        "droppath_active_in_trainable_stages": sum(
            d["droppath_active_count"] for d in stages if not d["frozen"]
        ),
        "droppath_total_in_trainable_stages": sum(
            d["droppath_count"] for d in stages if not d["frozen"]
        ),
        "norms_training": bool(norms_mod.training) if norms_mod is not None else False,
        "head_training": bool(head_mod.training) if head_mod is not None else False,
        "droppath_samples": droppath_modules[:12],
    }


@torch.no_grad()
def audit_medimageinsight_e2ad_encoder(
    encoder: MedImageInsightE2ADEncoder,
    input_size: Union[int, Sequence[int]] = 256,
    batch_size: int = 2,
    device: Optional[torch.device] = None,
    sample_tensor: Optional[torch.Tensor] = None,
) -> dict:
    """Verify genuine 4-stage NCHW shapes (orig + rot180), finite values, pooled E4, and frozen tail."""
    if isinstance(input_size, int):
        input_hw = (int(input_size), int(input_size))
    else:
        input_hw = (int(input_size[0]), int(input_size[1]))

    if device is None:
        device = next(encoder.parameters()).device

    expected = [
        (batch_size, 256, (input_hw[0] + 3) // 4, (input_hw[1] + 3) // 4),
        (batch_size, 512, (input_hw[0] + 7) // 8, (input_hw[1] + 7) // 8),
        (batch_size, 1024, (input_hw[0] + 15) // 16, (input_hw[1] + 15) // 16),
        (batch_size, 2048, (input_hw[0] + 31) // 32, (input_hw[1] + 31) // 32),
    ]

    def _run_one(x_in: torch.Tensor) -> dict:
        fired_stages: dict[int, tuple] = {}
        hooks = []
        for s_idx, blk in enumerate(encoder.davit.blocks):
            def _make_hook(idx: int):
                def _hook(_mod, _inp, outp):
                    tok, hw = outp
                    fired_stages[idx] = (tuple(tok.shape), (int(hw[0]), int(hw[1])))
                return _hook
            hooks.append(blk.register_forward_hook(_make_hook(s_idx)))
        try:
            _, e1, e2, e3, e4 = encoder(x_in)
        finally:
            for h in hooks:
                h.remove()

        if len(fired_stages) != 4:
            raise AssertionError(f"Expected all 4 DaViT blocks to execute, fired={sorted(fired_stages)}")

        actual = [tuple(t.shape) for t in (e1, e2, e3, e4)]
        if actual != expected:
            raise AssertionError(f"Unexpected stage shapes: expected={expected}, actual={actual}")

        for idx, t in enumerate((e1, e2, e3, e4)):
            if not torch.isfinite(t).all():
                raise AssertionError(f"Non-finite values detected in stage E{idx + 1}")
            exp_hw = (expected[idx][2], expected[idx][3])
            if fired_stages[idx][1] != exp_hw:
                raise AssertionError(
                    f"DaViT block {idx + 1} native spatial size {fired_stages[idx][1]} != {exp_hw}"
                )

        pooled = encoder.avgpool(e4).flatten(1)
        if pooled.shape != (batch_size, 2048) or not torch.isfinite(pooled).all():
            raise AssertionError(f"Invalid pooled E4 shape/values: {tuple(pooled.shape)}")

        return {
            "input_shape": tuple(x_in.shape),
            "feature_shapes": actual,
            "pooled_e4_shape": tuple(pooled.shape),
            "all_finite": True,
            "native_block_spatial_sizes": [fired_stages[i][1] for i in range(4)],
        }

    was_training = encoder.training
    encoder.eval()
    try:
        x_syn = torch.zeros(batch_size, 3, input_hw[0], input_hw[1], device=device)
        syn_orig = _run_one(x_syn)
        syn_rot = _run_one(torch.rot90(x_syn, 2, (2, 3)))
        real_orig = real_rot = None
        if sample_tensor is not None:
            x_real = sample_tensor[:batch_size].to(device)
            real_orig = _run_one(x_real)
            real_rot = _run_one(torch.rot90(x_real, 2, (2, 3)))
    finally:
        if was_training:
            encoder.train()

    param_report = encoder.stage_parameter_report()
    if param_report["unused_norms_trainable"] != 0 or param_report["unused_head_trainable"] != 0:
        raise AssertionError(f"Unused DaViT modules remained trainable: {param_report}")

    return {
        "input_shape": syn_orig["input_shape"],
        "feature_shapes": syn_orig["feature_shapes"],
        "pooled_e4_shape": syn_orig["pooled_e4_shape"],
        "synthetic_orig": syn_orig,
        "synthetic_rot180": syn_rot,
        "real_orig": real_orig,
        "real_rot180": real_rot,
        "resolved_revision": encoder.resolved_revision,
        "resolved_checkpoint_revision": getattr(encoder, "resolved_checkpoint_revision", HF_CHECKPOINT_REVISION),
        "param_report": param_report,
        "weight_report": encoder.weight_report,
    }


__all__ = [
    "HF_REPO_ID",
    "HF_REVISION",
    "HF_CHECKPOINT_SHA256",
    "HF_CHECKPOINT_BLOB_OID",
    "HF_CHECKPOINT_SIZE_BYTES",
    "HF_CHECKPOINT_REVISION",
    "EXPECTED_CHANNELS",
    "MedImageInsightE2ADEncoder",
    "MedImageInsightE2ADEEncoder",
    "verify_checkpoint_digest",
    "prepare_medimageinsight_assets",
    "prepare_verified_medimageinsight_cache",
    "resolve_snapshot_revision",
    "load_vision_weights_into_davit",
    "build_medimageinsight_e2ad_encoder",
    "inspect_davit_training_and_droppath",
    "audit_medimageinsight_e2ad_encoder",
]
