#!/usr/bin/env python
"""
MedImageInsight E1 Preflight Verification for E2AD (No Full Training).

Verifies on target hardware (single-GPU and dual-GPU DataParallel when available):
  1. SafeTensors vision checkpoint loading and key-coverage check (>= 99%).
  2. Four genuine spatial DaViT stages [256, 512, 1024, 2048] at target resolution (256 or 224).
  3. Complete E2AD forward pass across original and 180-degree rotated views.
  4. Finite loss components (total loss, loss_O, loss_T, loss_aux) and bn_pretrain DropPath parity.
  5. Backward gradient flow across all 4 trainable DaViT stages, both decoders, and all 4 SASC modules,
     plus confirmation that unused `davit.norms` and `davit.head` stay frozen (grad is None).
  6. Actual optimizer-step parameter update and per-GPU VRAM telemetry across candidate batch sizes.
  7. Largest safe micro-batch probe + explicit gradient accumulation recommendation if BS=32 OOMs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.edc import E2AD  # noqa: E402
from models.medimageinsight_e2ad import (  # noqa: E402
    HF_CHECKPOINT_REVISION,
    HF_CHECKPOINT_SHA256,
    HF_CHECKPOINT_SIZE_BYTES,
    HF_REPO_ID,
    HF_REVISION,
    audit_medimageinsight_e2ad_encoder,
    inspect_davit_training_and_droppath,
    prepare_medimageinsight_assets,
)


def per_gpu_vram_report() -> list:
    """Return separate allocated/reserved/peak/free/total VRAM stats for every visible CUDA GPU."""
    if not torch.cuda.is_available():
        return []
    rows = []
    for idx in range(torch.cuda.device_count()):
        free_b, total_b = torch.cuda.mem_get_info(idx)
        rows.append({
            "gpu": idx,
            "name": torch.cuda.get_device_name(idx),
            "free_mb": round(free_b / (1024 ** 2), 1),
            "total_mb": round(total_b / (1024 ** 2), 1),
            "allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 ** 2), 1),
            "reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024 ** 2), 1),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / (1024 ** 2), 1),
        })
    return rows


def reset_cuda_peak_and_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
        torch.cuda.empty_cache()


def _check_cuda_healthy() -> tuple[bool, str]:
    """Verify CUDA devices remain usable (detect unrecoverable sticky CUDA errors)."""
    if not torch.cuda.is_available():
        return True, ""
    try:
        torch.cuda.synchronize()
        for idx in range(torch.cuda.device_count()):
            _ = torch.zeros(1, device=f"cuda:{idx}")
        return True, ""
    except Exception as exc:
        return False, f"CUDA device in unrecoverable error state: {exc}"


def _wrap_for_mode(model: nn.Module, dual_gpu: bool):
    if not torch.cuda.is_available():
        return model.to("cpu"), torch.device("cpu"), []
    primary = torch.device("cuda:0")
    torch.cuda.set_device(primary)
    model = model.to(primary)
    n_gpus = torch.cuda.device_count()
    if dual_gpu and n_gpus >= 2:
        gpu_ids = [0, 1] if n_gpus == 2 else list(range(n_gpus))
        return nn.DataParallel(model, device_ids=gpu_ids, output_device=0), primary, gpu_ids
    return model, primary, [0]


def _unwrap(m: nn.Module) -> nn.Module:
    return m.module if isinstance(m, nn.DataParallel) else m


def _verify_gradient_coverage(ref: nn.Module, freeze_first_stages: int, train_encoder: bool = True) -> tuple:
    stage_grads = []
    for s_idx, (conv, block) in enumerate(zip(ref.edc_encoder.davit.convs, ref.edc_encoder.davit.blocks)):
        all_stage_grads = [
            p.grad for p in list(conv.parameters()) + list(block.parameters())
            if p.grad is not None
        ]
        if (not train_encoder or s_idx < freeze_first_stages) and all_stage_grads:
            raise AssertionError(f"Frozen encoder stage {s_idx + 1} unexpectedly received gradients.")
        grads = [
            p.grad for p in list(conv.parameters()) + list(block.parameters())
            if p.requires_grad and p.grad is not None
        ]
        norm = float(torch.sqrt(sum(g.detach().float().pow(2).sum() for g in grads)).item()) if grads else 0.0
        stage_grads.append({"stage": s_idx + 1, "grad_norm": norm, "nonzero": norm > 0.0})
    if train_encoder and not all(item["nonzero"] for item in stage_grads[freeze_first_stages:]):
        raise RuntimeError(f"Zero or missing gradients in trainable DaViT stages: {stage_grads}")

    if not train_encoder:
        for p in ref.edc_encoder.parameters():
            if p.grad is not None:
                raise AssertionError("Frozen `edc_encoder` parameter unexpectedly received a gradient.")

    for attr in ("norms", "head"):
        mod = getattr(ref.edc_encoder.davit, attr, None)
        if mod is not None:
            for p in mod.parameters():
                if p.grad is not None:
                    raise AssertionError(f"Unused module `davit.{attr}` received a gradient.")

    module_checks = {
        "edc_decoder_1": ref.edc_decoder_1,
        "edc_decoder_2": ref.edc_decoder_2,
        "sa1": ref.sa1,
        "sa2": ref.sa2,
        "sa3": ref.sa3,
        "sa4": ref.sa4,
    }
    module_grad_norms = {}
    for mname, mod in module_checks.items():
        mgrads = [p.grad for p in mod.parameters() if p.grad is not None]
        mnorm = float(torch.sqrt(sum(g.detach().float().pow(2).sum() for g in mgrads)).item()) if mgrads else 0.0
        if mnorm <= 0.0:
            raise RuntimeError(f"Missing or zero gradient in `{mname}`.")
        module_grad_norms[mname] = mnorm
    return stage_grads, module_grad_norms


def run_e2ad_step_probe(
    input_size: int,
    batch_size: int,
    dual_gpu: bool,
    bn_pretrain: bool,
    freeze_first_stages: int,
    gradient_checkpointing: bool,
    snapshot_root: str,
    lr_decoder: float,
    lr_encoder: float,
    weight_decay: float,
    grad_clip: float,
    pretrained: bool = True,
    x_cpu: torch.Tensor = None,
    use_amp: bool = False,
    verify_checkpoint_hash: bool = False,
    run_stage_audit: bool = False,
    train_encoder: bool = True,
    include_aux_in_loss: bool = True,
) -> dict:
    """Build full E2AD(MedImageInsight), run forward + backward + single optimizer step, and measure VRAM."""
    from contextlib import nullcontext
    healthy, cuda_err = _check_cuda_healthy()
    if not healthy:
        return {
            "status": "CUDA_ERROR",
            "batch_size": batch_size,
            "dual_gpu": dual_gpu,
            "error": cuda_err,
            "vram_at_error": [],
        }

    reset_cuda_peak_and_cache()
    vram_before = per_gpu_vram_report()

    base_model = model = optimizer = x = out = loss = enc_before = dec_before = scaler = None
    try:
        base_model = E2AD(
            img_size=input_size,
            train_encoder=bool(train_encoder),
            bn_pretrain=bn_pretrain,
            encoder_name="medimageinsight_davit",
            pretrained_encoder=pretrained,
            include_aux_in_loss=bool(include_aux_in_loss),
            encoder_kwargs={
                "input_size": input_size,
                "freeze_first_stages": freeze_first_stages,
                "gradient_checkpointing": gradient_checkpointing,
                "snapshot_root": snapshot_root,
                "verify_checkpoint_hash": bool(pretrained and verify_checkpoint_hash),
            },
        )
        model, device, gpu_ids = _wrap_for_mode(base_model, dual_gpu=dual_gpu)
        ref = _unwrap(model)

        param_report = ref.edc_encoder.stage_parameter_report()
        if param_report["unused_norms_trainable"] != 0 or param_report["unused_head_trainable"] != 0:
            raise AssertionError(f"Unused DaViT modules remained trainable: {param_report}")
        if not train_encoder:
            if any(p.requires_grad for p in ref.edc_encoder.parameters()):
                raise AssertionError("Frozen encoder (`train_encoder=False`) still has requires_grad=True params.")

        enc_params = [p for p in ref.edc_encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        other_params = [p for p in ref.parameters() if p.requires_grad and id(p) not in enc_ids]
        param_groups = []
        if enc_params:
            param_groups.append({"params": enc_params, "lr": lr_encoder, "weight_decay": weight_decay})
        param_groups.append({"params": other_params, "lr": lr_decoder, "weight_decay": weight_decay})
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=lr_decoder,
            weight_decay=weight_decay,
        )
        opt_param_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
        trainable_ids = {id(p) for p in ref.parameters() if p.requires_grad}
        if opt_param_ids != trainable_ids:
            raise AssertionError(
                f"Optimizer parameter mismatch: covered={len(opt_param_ids)} vs expected_trainable={len(trainable_ids)}"
            )
        frozen_in_opt = 0
        for attr in ("norms", "head"):
            mod = getattr(ref.edc_encoder.davit, attr, None)
            if mod is not None:
                frozen_in_opt += sum(1 for p in mod.parameters() if id(p) in opt_param_ids)
        if frozen_in_opt != 0:
            raise AssertionError(f"Frozen unused DaViT tail params entered optimizer: {frozen_in_opt}")
        opt_cov = {
            "optimizer_trainable_tensors": len(opt_param_ids),
            "expected_trainable_tensors": len(trainable_ids),
            "optimizer_trainable_params": sum(p.numel() for g in optimizer.param_groups for p in g["params"]),
            "encoder_trainable_params": sum(p.numel() for p in enc_params),
            "decoder_sasc_trainable_params": sum(p.numel() for p in other_params),
            "frozen_tail_in_optimizer": frozen_in_opt,
        }

        if x_cpu is not None:
            x = x_cpu[:batch_size].to(device)
        else:
            x = torch.randn(batch_size, 3, input_size, input_size, device=device)

        stage_audit = None
        if run_stage_audit:
            stage_audit = audit_medimageinsight_e2ad_encoder(
                ref.edc_encoder,
                input_size=input_size,
                batch_size=min(2, int(x.shape[0])),
                device=device,
                sample_tensor=x,
            )

        if use_amp and device.type == "cuda":
            scaler = torch.amp.GradScaler("cuda") if hasattr(torch, "amp") else torch.cuda.amp.GradScaler()
            amp_cm = (lambda: torch.amp.autocast("cuda")) if hasattr(torch, "amp") else torch.cuda.amp.autocast
        else:
            amp_cm = nullcontext

        model.train()
        t0 = time.time()
        with amp_cm():
            out = model(x)
            dp_checks = inspect_davit_training_and_droppath(ref.edc_encoder)
            if train_encoder and freeze_first_stages < 4:
                if not dp_checks["encoder_training"]:
                    raise AssertionError("DaViT encoder entered eval() during training forward (bn_pretrain bug).")
                for st in dp_checks["stages"]:
                    if not st["frozen"] and (not st["block_training"] or st["droppath_active_count"] < st["droppath_count"]):
                        raise AssertionError(f"Trainable DaViT block/DropPath disabled during training forward: {st}")
            elif not train_encoder:
                if dp_checks["encoder_training"]:
                    raise AssertionError("Frozen encoder (`train_encoder=False`) must remain in eval() mode during training.")
            loss = out["loss"].mean()

        for key in ("loss", "loss_O", "loss_T", "loss_aux"):
            if key not in out or not torch.isfinite(out[key]).all():
                raise RuntimeError(f"Non-finite or missing output scalar `{key}`.")
        for pkey in ("p1", "p2", "p3", "p4", "p5", "p6"):
            if pkey not in out or not torch.isfinite(out[pkey]).all():
                raise RuntimeError(f"Non-finite or missing reconstruction anomaly map `{pkey}`.")

        expected_amap_h = (input_size + 3) // 4
        for amap_k in ("p_all_1", "p_all_2"):
            if tuple(out[amap_k].shape) != (int(x.shape[0]), 1, expected_amap_h, expected_amap_h):
                raise AssertionError(f"Unexpected anomaly map `{amap_k}` shape: {tuple(out[amap_k].shape)}")
            if not torch.isfinite(out[amap_k]).all():
                raise RuntimeError(f"Non-finite values in `{amap_k}`.")

        loss_o_val = float(out["loss_O"].mean().detach().item())
        loss_t_val = float(out["loss_T"].mean().detach().item())
        loss_aux_val = float(out["loss_aux"].mean().detach().item())
        loss_tot_val = float(loss.detach().item())
        expected_eq = 0.5 * loss_o_val + 0.5 * loss_t_val + (float(ref.alpha_aux) * loss_aux_val if include_aux_in_loss else 0.0)
        eq_diff = abs(loss_tot_val - expected_eq)
        tol = 5e-3 if use_amp else 1e-5
        if eq_diff > tol:
            raise AssertionError(f"Total loss mismatch vs expected formula: diff={eq_diff}")

        enc_probe = ref.edc_encoder.first_trainable_parameter()
        frozen_probe = next(ref.edc_encoder.parameters()).detach().clone()
        dec_probe = ref.edc_decoder_1.layer1[0].conv1.weight
        enc_before = enc_probe.detach().clone() if enc_probe is not None else None
        dec_before = dec_probe.detach().clone()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            stage_grads, module_grad_norms = _verify_gradient_coverage(ref, freeze_first_stages, train_encoder=bool(train_encoder))
            torch.nn.utils.clip_grad_norm_(ref.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            stage_grads, module_grad_norms = _verify_gradient_coverage(ref, freeze_first_stages, train_encoder=bool(train_encoder))
            torch.nn.utils.clip_grad_norm_(ref.parameters(), grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        enc_delta = float(torch.norm(enc_probe.detach().float() - enc_before.float()).item()) if enc_before is not None else 0.0
        frozen_first_delta = float(torch.norm(next(ref.edc_encoder.parameters()).detach().float() - frozen_probe.float()).item())
        dec_delta = float(torch.norm(dec_probe.detach().float() - dec_before.float()).item())
        if enc_before is not None and enc_delta <= 0.0:
            raise RuntimeError("Trainable MedImageInsight parameter did not update on optimizer.step().")
        if (not train_encoder or freeze_first_stages == 4) and frozen_first_delta != 0.0:
            raise RuntimeError("Frozen MedImageInsight parameter changed on optimizer.step().")
        if dec_delta <= 0.0:
            raise RuntimeError("Decoder parameter did not update on optimizer.step().")

        model_checks_probe = {
            "decoders_independent": {p.data_ptr() for p in ref.edc_decoder_1.parameters()}.isdisjoint(
                {p.data_ptr() for p in ref.edc_decoder_2.parameters()}
            ),
            "four_sasc_present": all(hasattr(ref, f"sa{i}") for i in range(1, 5)),
            "unused_norms_head_frozen": (
                param_report["unused_norms_trainable"] == 0 and param_report["unused_head_trainable"] == 0
            ),
        }
        if not model_checks_probe["decoders_independent"]:
            raise AssertionError("Decoder 1 and Decoder 2 must not share parameters.")
        if not model_checks_probe["four_sasc_present"]:
            raise AssertionError("Expected all four SASC modules (sa1..sa4).")

        elapsed = time.time() - t0
        return {
            "status": "PASS",
            "batch_size": int(x.shape[0]),
            "per_gpu_batch_size": (int(x.shape[0]) // len(gpu_ids)) if len(gpu_ids) > 1 else int(x.shape[0]),
            "gpu_ids": gpu_ids,
            "data_parallel": isinstance(model, nn.DataParallel),
            "train_encoder": bool(train_encoder),
            "include_aux_in_loss": bool(include_aux_in_loss),
            "bn_pretrain_tested": bn_pretrain,
            "encoder_training_mode_preserved": bool(ref.edc_encoder.training),
            "droppath_training_checks": dp_checks,
            "model_checks_probe": model_checks_probe,
            "loss": loss_tot_val,
            "forward_losses": {
                "loss": loss_tot_val,
                "loss_reconstruction": float(out.get("loss_reconstruction", out["loss"]).mean().detach().item()),
                "loss_O": loss_o_val,
                "loss_T": loss_t_val,
                "loss_aux": loss_aux_val,
                "expected_equation": expected_eq,
                "equation_abs_diff": eq_diff,
                "p1_to_p6_finite": True,
                "p_all_shapes": [tuple(out["p_all_1"].shape), tuple(out["p_all_2"].shape)],
            },
            "step_sec": round(elapsed, 2),
            "stage_grads": stage_grads,
            "module_grad_norms": module_grad_norms,
            "optimizer_coverage": opt_cov,
            "optimizer_step_weight_changes": {
                "encoder_probe_l2_delta": enc_delta,
                "frozen_encoder_probe_l2_delta": frozen_first_delta,
                "decoder_probe_l2_delta": dec_delta,
                "encoder_updated": bool(enc_delta > 0.0),
                "frozen_encoder_unchanged": bool(frozen_first_delta == 0.0),
                "decoder_updated": bool(dec_delta > 0.0),
            },
            "vram_before": vram_before,
            "vram_after_step": per_gpu_vram_report(),
            "stage_audit": stage_audit,
            "weight_report": ref.edc_encoder.weight_report,
            "param_report": param_report,
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {
            "status": "OOM",
            "batch_size": batch_size,
            "dual_gpu": dual_gpu,
            "error": str(exc),
            "vram_at_oom": per_gpu_vram_report(),
        }
    except Exception as exc:
        healthy_after, _ = _check_cuda_healthy()
        if not healthy_after:
            return {
                "status": "CUDA_ERROR",
                "batch_size": batch_size,
                "dual_gpu": dual_gpu,
                "error": str(exc),
                "vram_at_error": [],
            }
        raise
    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        loss = out = x = enc_before = frozen_probe = dec_before = scaler = optimizer = model = base_model = None
        try:
            reset_cuda_peak_and_cache()
        except Exception:
            pass


@torch.no_grad()
def run_e2ad_eval_probe(
    input_size: int,
    batch_size: int,
    dual_gpu: bool,
    bn_pretrain: bool,
    freeze_first_stages: int,
    gradient_checkpointing: bool,
    snapshot_root: str,
    amap_reduction: str = "max",
    pretrained: bool = True,
    x_cpu: torch.Tensor = None,
    use_amp: bool = False,
    verify_checkpoint_hash: bool = False,
    train_encoder: bool = True,
    include_aux_in_loss: bool = True,
) -> dict:
    """Probe the exact two-view E2AD evaluation inference path and anomaly-map aggregation."""
    from contextlib import nullcontext
    healthy, cuda_err = _check_cuda_healthy()
    if not healthy:
        return {
            "status": "CUDA_ERROR",
            "batch_size": batch_size,
            "dual_gpu": dual_gpu,
            "error": cuda_err,
            "vram_at_error": [],
        }

    reset_cuda_peak_and_cache()
    vram_before = per_gpu_vram_report()

    base_model = model = x = out = p_img = p_img_1 = p_img_2 = None
    try:
        base_model = E2AD(
            img_size=input_size,
            train_encoder=bool(train_encoder),
            bn_pretrain=bn_pretrain,
            encoder_name="medimageinsight_davit",
            pretrained_encoder=pretrained,
            include_aux_in_loss=bool(include_aux_in_loss),
            encoder_kwargs={
                "input_size": input_size,
                "freeze_first_stages": freeze_first_stages,
                "gradient_checkpointing": gradient_checkpointing,
                "snapshot_root": snapshot_root,
                "verify_checkpoint_hash": bool(pretrained and verify_checkpoint_hash),
            },
        )
        model, device, gpu_ids = _wrap_for_mode(base_model, dual_gpu=dual_gpu)
        model.eval()

        if x_cpu is not None:
            x = x_cpu[:batch_size].to(device)
        else:
            x = torch.randn(batch_size, 3, input_size, input_size, device=device)

        if use_amp and device.type == "cuda":
            amp_cm = (lambda: torch.amp.autocast("cuda")) if hasattr(torch, "amp") else torch.cuda.amp.autocast
        else:
            amp_cm = nullcontext

        t0 = time.time()
        with amp_cm():
            out = model(x)
            if amap_reduction == "mean":
                p_img_1 = out["p_all_1"].flatten(1).mean(1)
                p_img_2 = out["p_all_2"].flatten(1).mean(1)
            else:
                p_img_1 = out["p_all_1"].flatten(1).max(1)[0]
                p_img_2 = out["p_all_2"].flatten(1).max(1)[0]
            p_img = (p_img_1 + p_img_2) / 2.0

        expected_amap_h = (input_size + 3) // 4
        for amap_k in ("p_all_1", "p_all_2"):
            if tuple(out[amap_k].shape) != (int(x.shape[0]), 1, expected_amap_h, expected_amap_h):
                raise AssertionError(f"Unexpected eval `{amap_k}` shape: {tuple(out[amap_k].shape)}")
            if not torch.isfinite(out[amap_k]).all():
                raise RuntimeError(f"Non-finite values in eval `{amap_k}`.")
        if tuple(p_img.shape) != (int(x.shape[0]),) or not torch.isfinite(p_img).all():
            raise RuntimeError("Invalid or non-finite eval anomaly scores `p_img`.")

        eval_loss = float(out["loss"].mean().item())
        if not torch.isfinite(torch.tensor(eval_loss)):
            raise RuntimeError(f"Non-finite eval loss: {eval_loss}")

        elapsed = time.time() - t0
        return {
            "status": "PASS",
            "batch_size": int(x.shape[0]),
            "per_gpu_batch_size": (int(x.shape[0]) // len(gpu_ids)) if len(gpu_ids) > 1 else int(x.shape[0]),
            "gpu_ids": gpu_ids,
            "data_parallel": isinstance(model, nn.DataParallel),
            "amap_reduction": amap_reduction,
            "eval_loss": eval_loss,
            "eval_score_shape": tuple(p_img.shape),
            "p_all_shapes": [tuple(out["p_all_1"].shape), tuple(out["p_all_2"].shape)],
            "all_finite": True,
            "probe_sec": round(elapsed, 2),
            "vram_before": vram_before,
            "vram_after_eval": per_gpu_vram_report(),
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {
            "status": "OOM",
            "batch_size": batch_size,
            "dual_gpu": dual_gpu,
            "error": str(exc),
            "vram_at_oom": per_gpu_vram_report(),
        }
    except Exception as exc:
        healthy_after, _ = _check_cuda_healthy()
        if not healthy_after:
            return {
                "status": "CUDA_ERROR",
                "batch_size": batch_size,
                "dual_gpu": dual_gpu,
                "error": str(exc),
                "vram_at_error": [],
            }
        raise
    finally:
        p_img = p_img_1 = p_img_2 = out = x = model = base_model = None
        try:
            reset_cuda_peak_and_cache()
        except Exception:
            pass


def run_e1_notebook_preflight(
    input_size: int,
    bn_pretrain: bool,
    lr_decoder: float,
    lr_encoder: float,
    weight_decay: float,
    grad_clip: float,
    snapshot_root: str,
    pretrained: bool = True,
    freeze_first_stages: int = 0,
    gradient_checkpointing: bool = True,
    target_global_bs: int = 32,
    use_amp: bool = False,
    sample_batch_fn=None,
    verify_checkpoint_hash: bool = False,
    git_provenance: dict = None,
    gate_audit: dict = None,
    output_json_paths: list = None,
    train_candidate_batches: tuple = (32, 16, 8, 4, 2),
    eval_candidate_batches: tuple = None,
    amap_reduction: str = "max",
    eval_sample_batch_fn=None,
    train_encoder: bool = True,
    include_aux_in_loss: bool = True,
) -> dict:
    """Shared E1/B1 preflight entrypoint invoked by Kaggle notebooks (training + optional eval probes)."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_details = per_gpu_vram_report()
    train_candidates = [int(b) for b in (train_candidate_batches or (32, 16, 8, 4, 2)) if int(b) > 0]
    eval_candidates = [int(b) for b in eval_candidate_batches if int(b) > 0] if eval_candidate_batches else None
    x_micro = sample_batch_fn(2) if sample_batch_fn is not None else None
    micro_res = run_e2ad_step_probe(
        input_size=input_size,
        batch_size=2,
        dual_gpu=False,
        bn_pretrain=bn_pretrain,
        freeze_first_stages=freeze_first_stages,
        gradient_checkpointing=gradient_checkpointing,
        snapshot_root=snapshot_root,
        lr_decoder=lr_decoder,
        lr_encoder=lr_encoder,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        pretrained=pretrained,
        x_cpu=x_micro,
        use_amp=use_amp,
        verify_checkpoint_hash=verify_checkpoint_hash,
        run_stage_audit=True,
        train_encoder=bool(train_encoder),
        include_aux_in_loss=bool(include_aux_in_loss),
    )
    if micro_res["status"] != "PASS":
        raise RuntimeError(f"E1 micro-batch preflight failed: {micro_res}")

    print(
        f"[PASS] Single-Device Smoke (BS=2, train_encoder={train_encoder}, bn_pretrain={bn_pretrain}, enc_train_kept={micro_res['encoder_training_mode_preserved']}, "
        f"droppath_active={micro_res['droppath_training_checks']['droppath_active_in_trainable_stages']}/"
        f"{micro_res['droppath_training_checks']['droppath_total_in_trainable_stages']}) "
        f"| loss={micro_res['loss']:.4f} | VRAM={micro_res['vram_after_step']}"
    )

    probes = []
    largest_safe_bs = None
    warnings = []
    failures = []

    if n_gpus == 0:
        rec = {
            "largest_safe_microbatch": None,
            "recommended_grad_accum_steps": None,
            "strict_fp32_bs32_feasible": None,
            "note": "CPU runtime: full multi-GPU VRAM training probe deferred until Kaggle GPU session.",
        }
        cuda_avail = False
    else:
        cuda_avail = True
        use_dual = n_gpus >= 2
        for cand_bs in train_candidates:
            healthy_now, health_msg = _check_cuda_healthy()
            if not healthy_now:
                failures.append(health_msg)
                warnings.append(f"Stopped training probes before BS={cand_bs}: {health_msg}")
                break
            x_cand = sample_batch_fn(cand_bs) if sample_batch_fn is not None else None
            res = run_e2ad_step_probe(
                input_size=input_size,
                batch_size=cand_bs,
                dual_gpu=use_dual,
                bn_pretrain=bn_pretrain,
                freeze_first_stages=freeze_first_stages,
                gradient_checkpointing=gradient_checkpointing,
                snapshot_root=snapshot_root,
                lr_decoder=lr_decoder,
                lr_encoder=lr_encoder,
                weight_decay=weight_decay,
                grad_clip=grad_clip,
                pretrained=pretrained,
                x_cpu=x_cand,
                use_amp=use_amp,
                verify_checkpoint_hash=False,
                run_stage_audit=False,
                train_encoder=bool(train_encoder),
                include_aux_in_loss=bool(include_aux_in_loss),
            )
            probes.append(res)
            per_gpu_txt = f" (~{res['per_gpu_batch_size']}/GPU)" if (use_dual and res["status"] == "PASS") else ""
            print(f"  [TRAIN PROBE global_bs={cand_bs:>2} dual_gpu={use_dual}{per_gpu_txt}] status={res['status']}")
            if res["status"] == "PASS":
                largest_safe_bs = cand_bs
                for g in res["vram_after_step"]:
                    print(
                        f"    GPU {g['gpu']} ({g['name']}): alloc={g['allocated_mb']} MB | reserved={g['reserved_mb']} MB | "
                        f"peak={g['peak_allocated_mb']} MB | free={g['free_mb']}/{g['total_mb']} MB"
                    )
                break
            if res["status"] == "CUDA_ERROR":
                failures.append(res.get("error", "CUDA unrecoverable error"))
                print(f"    [CUDA ERROR] Stopping candidate probes: {res.get('error')}")
                break
            for g in res.get("vram_at_oom", []):
                print(f"    OOM GPU {g['gpu']}: peak={g['peak_allocated_mb']} MB | free={g['free_mb']}/{g['total_mb']} MB")

        if largest_safe_bs is None:
            rec = {
                "largest_safe_microbatch": None,
                "recommended_grad_accum_steps": None,
                "effective_global_batch_size": None,
                "strict_fp32_bs32_feasible": False,
                "note": "All candidate training micro-batches OOMed or errored in FP32 with freeze_first_stages=0.",
            }
            failures.append(rec["note"])
        elif largest_safe_bs < target_global_bs:
            accum = (
                (target_global_bs // largest_safe_bs)
                if (target_global_bs % largest_safe_bs == 0)
                else ((target_global_bs + largest_safe_bs - 1) // largest_safe_bs)
            )
            eff_bs = largest_safe_bs * accum
            per_gpu_tr = (largest_safe_bs // n_gpus) if (use_dual and n_gpus > 1) else largest_safe_bs
            rec = {
                "largest_safe_microbatch": largest_safe_bs,
                "selected_per_gpu_train_batch": per_gpu_tr,
                "recommended_grad_accum_steps": accum,
                "effective_global_batch_size": eff_bs,
                "strict_fp32_bs32_feasible": False,
                "note": (
                    f"Using global micro_batch_size={largest_safe_bs} ({per_gpu_tr}/GPU across {n_gpus} GPUs) "
                    f"with grad_accum_steps={accum} -> exact effective global batch_size={eff_bs} in FP32 "
                    "(without freezing stages or switching to AMP)."
                ),
            }
            if eff_bs != target_global_bs:
                failures.append(f"Selected micro-batch {largest_safe_bs} does not divide target batch_size={target_global_bs} evenly.")
        else:
            per_gpu_tr = (largest_safe_bs // n_gpus) if (use_dual and n_gpus > 1) else largest_safe_bs
            rec = {
                "largest_safe_microbatch": largest_safe_bs,
                "selected_per_gpu_train_batch": per_gpu_tr,
                "recommended_grad_accum_steps": 1,
                "effective_global_batch_size": largest_safe_bs,
                "strict_fp32_bs32_feasible": not bool(use_amp),
                "note": f"FP32 global BS={target_global_bs} fits cleanly.",
            }
        print("[E1 TRAINING PREFLIGHT]", json.dumps(rec, indent=2))

    # Optional descending evaluation probe (dual-GPU first, then single-GPU fallback if dual OOMs)
    eval_probes = []
    eval_winning_probe = None
    eval_rec = None
    if eval_candidates:
        ev_fn = eval_sample_batch_fn or sample_batch_fn
        if n_gpus == 0:
            ev_bs_cpu = min(2, eval_candidates[-1])
            x_ev = ev_fn(ev_bs_cpu) if ev_fn is not None else None
            ev_cpu_res = run_e2ad_eval_probe(
                input_size=input_size,
                batch_size=ev_bs_cpu,
                dual_gpu=False,
                bn_pretrain=bn_pretrain,
                freeze_first_stages=freeze_first_stages,
                gradient_checkpointing=gradient_checkpointing,
                snapshot_root=snapshot_root,
                amap_reduction=amap_reduction,
                pretrained=pretrained,
                x_cpu=x_ev,
                use_amp=use_amp,
                verify_checkpoint_hash=False,
                train_encoder=bool(train_encoder),
                include_aux_in_loss=bool(include_aux_in_loss),
            )
            eval_probes.append(ev_cpu_res)
            if ev_cpu_res["status"] != "PASS":
                failures.append(f"CPU evaluation probe failed: {ev_cpu_res}")
            eval_rec = {
                "eval_probe_requested": True,
                "eval_cuda_probed": False,
                "eval_probe_passed": ev_cpu_res["status"] == "PASS",
                "selected_eval_batch_size": None,
                "selected_eval_use_data_parallel": None,
                "selected_per_gpu_eval_batch": None,
                "tested_eval_batches": eval_candidates,
                "eval_peak_vram_per_gpu": [],
                "note": "CPU runtime: two-view eval inference verified on CPU; Kaggle GPU eval VRAM probe runs on GPU.",
            }
        else:
            eval_modes = [(n_gpus >= 2)]
            if n_gpus >= 2:
                eval_modes.append(False)

            selected_eval_bs = None
            selected_eval_dp = None
            for ev_dp in eval_modes:
                if selected_eval_bs is not None or failures:
                    break
                for ev_bs in eval_candidates:
                    healthy_now, health_msg = _check_cuda_healthy()
                    if not healthy_now:
                        failures.append(health_msg)
                        warnings.append(f"Stopped eval probes before eval_bs={ev_bs}: {health_msg}")
                        break
                    x_ev = ev_fn(ev_bs) if ev_fn is not None else None
                    ev_res = run_e2ad_eval_probe(
                        input_size=input_size,
                        batch_size=ev_bs,
                        dual_gpu=ev_dp,
                        bn_pretrain=bn_pretrain,
                        freeze_first_stages=freeze_first_stages,
                        gradient_checkpointing=gradient_checkpointing,
                        snapshot_root=snapshot_root,
                        amap_reduction=amap_reduction,
                        pretrained=pretrained,
                        x_cpu=x_ev,
                        use_amp=use_amp,
                        verify_checkpoint_hash=False,
                        train_encoder=bool(train_encoder),
                        include_aux_in_loss=bool(include_aux_in_loss),
                    )
                    eval_probes.append(ev_res)
                    per_gpu_ev_txt = f" (~{ev_res['per_gpu_batch_size']}/GPU)" if (ev_dp and ev_res["status"] == "PASS") else ""
                    print(f"  [EVAL PROBE global_bs={ev_bs:>2} dual_gpu={ev_dp}{per_gpu_ev_txt}] status={ev_res['status']}")
                    if ev_res["status"] == "PASS":
                        selected_eval_bs = ev_bs
                        selected_eval_dp = bool(ev_dp)
                        eval_winning_probe = ev_res
                        for g in ev_res["vram_after_eval"]:
                            print(
                                f"    GPU {g['gpu']} ({g['name']}): alloc={g['allocated_mb']} MB | reserved={g['reserved_mb']} MB | "
                                f"peak={g['peak_allocated_mb']} MB | free={g['free_mb']}/{g['total_mb']} MB"
                            )
                        break
                    if ev_res["status"] == "CUDA_ERROR":
                        failures.append(ev_res.get("error", "CUDA unrecoverable error during eval probe"))
                        print(f"    [CUDA ERROR] Stopping eval probes: {ev_res.get('error')}")
                        break
                    for g in ev_res.get("vram_at_oom", []):
                        print(f"    OOM EVAL GPU {g['gpu']}: peak={g['peak_allocated_mb']} MB | free={g['free_mb']}/{g['total_mb']} MB")

            if selected_eval_bs is None:
                eval_rec = {
                    "eval_probe_requested": True,
                    "eval_cuda_probed": True,
                    "eval_probe_passed": False,
                    "selected_eval_batch_size": None,
                    "selected_eval_use_data_parallel": None,
                    "selected_per_gpu_eval_batch": None,
                    "tested_eval_batches": eval_candidates,
                    "eval_peak_vram_per_gpu": [],
                    "note": f"All evaluation batch candidates {eval_candidates} OOMed or errored (dual-GPU and single-GPU).",
                }
                failures.append(eval_rec["note"])
            else:
                per_gpu_ev = (selected_eval_bs // n_gpus) if (selected_eval_dp and n_gpus > 1) else selected_eval_bs
                eval_rec = {
                    "eval_probe_requested": True,
                    "eval_cuda_probed": True,
                    "eval_probe_passed": True,
                    "selected_eval_batch_size": selected_eval_bs,
                    "selected_eval_use_data_parallel": selected_eval_dp,
                    "selected_per_gpu_eval_batch": per_gpu_ev,
                    "tested_eval_batches": eval_candidates,
                    "eval_peak_vram_per_gpu": eval_winning_probe.get("vram_after_eval", []),
                    "note": (
                        f"Selected eval_batch_size={selected_eval_bs} ({per_gpu_ev}/GPU, "
                        f"eval_use_data_parallel={selected_eval_dp})."
                    ),
                }
            print("[E1 EVALUATION PREFLIGHT]", json.dumps(eval_rec, indent=2))

    winning_probe = next((p for p in reversed(probes) if p.get("status") == "PASS"), micro_res)
    w_rep = micro_res.get("weight_report") or {}
    sa_rep = micro_res.get("stage_audit") or {}
    mc_probe = micro_res.get("model_checks_probe") or {}
    st_grads = micro_res.get("stage_grads") or []
    mod_grads = micro_res.get("module_grad_norms") or {}
    opt_steps = micro_res.get("optimizer_step_weight_changes") or {}

    expected_shapes = [
        [2, 256, (input_size + 3) // 4, (input_size + 3) // 4],
        [2, 512, (input_size + 7) // 8, (input_size + 7) // 8],
        [2, 1024, (input_size + 15) // 16, (input_size + 15) // 16],
        [2, 2048, (input_size + 31) // 32, (input_size + 31) // 32],
    ]
    is_frozen_b1 = (not train_encoder) or (freeze_first_stages == 4)
    model_checks = {
        "checkpoint_loaded": bool((not pretrained) or (w_rep.get("coverage", 0.0) >= 0.99)),
        "checkpoint_sha256_verified": bool(
            (not pretrained) or (not verify_checkpoint_hash) or (w_rep.get("checkpoint_revision") == HF_CHECKPOINT_REVISION)
        ),
        "four_stage_dims_correct": [list(s) for s in sa_rep.get("feature_shapes", [])] == expected_shapes,
        "decoders_independent": bool(mc_probe.get("decoders_independent", False)),
        "four_sasc_present": bool(mc_probe.get("four_sasc_present", False)),
        "unused_norms_head_frozen": bool(mc_probe.get("unused_norms_head_frozen", False)),
        "frozen_stages_have_zero_grads": all(not bool(g.get("nonzero")) for g in st_grads[:freeze_first_stages]),
        "all_intended_stages_have_grads": (
            all(not bool(g.get("nonzero")) for g in st_grads)
            if is_frozen_b1
            else all(bool(g.get("nonzero")) for g in st_grads[freeze_first_stages:])
        ),
        "decoders_and_sasc_have_grads": all(
            float(mod_grads.get(k, 0.0)) > 0.0
            for k in ("edc_decoder_1", "edc_decoder_2", "sa1", "sa2", "sa3", "sa4")
        ),
        "losses_finite": bool((micro_res.get("forward_losses") or {}).get("p1_to_p6_finite", False)),
        "optimizer_update_succeeded": (
            bool(opt_steps.get("decoder_updated") and opt_steps.get("frozen_encoder_unchanged"))
            if is_frozen_b1
            else bool(opt_steps.get("encoder_updated") and opt_steps.get("decoder_updated"))
        ),
    }

    gpu_train_ok = True if n_gpus == 0 else (largest_safe_bs is not None and rec.get("effective_global_batch_size") == target_global_bs)
    gpu_eval_ok = True if (eval_rec is None) else bool(eval_rec.get("eval_probe_passed"))
    all_checks_passed = bool(all(model_checks.values()) and gpu_train_ok and gpu_eval_ok and not failures)

    payload = {
        "passed_micro": True,
        "all_checks_passed": all_checks_passed,
        "cuda_available": cuda_avail,
        "git_branch": (git_provenance or {}).get("branch"),
        "git_commit": (git_provenance or {}).get("head_commit"),
        "repo_provenance": git_provenance,
        "encoder_repo_id": HF_REPO_ID,
        "encoder_revision": HF_REVISION,
        "checkpoint_revision": HF_CHECKPOINT_REVISION,
        "checkpoint_sha256": HF_CHECKPOINT_SHA256,
        "checkpoint_size_bytes": HF_CHECKPOINT_SIZE_BYTES,
        "model_checks": model_checks,
        "weight_key_coverage": micro_res.get("weight_report"),
        "feature_shapes": (micro_res.get("stage_audit") or {}).get("feature_shapes"),
        "stage_audit": micro_res.get("stage_audit"),
        "forward_losses": micro_res.get("forward_losses"),
        "gradient_norms": {
            "encoder_stages": micro_res.get("stage_grads"),
            "decoder_and_sasc": micro_res.get("module_grad_norms"),
        },
        "optimizer_coverage": micro_res.get("optimizer_coverage"),
        "optimizer_step_weight_changes": micro_res.get("optimizer_step_weight_changes"),
        "droppath_training_checks": micro_res.get("droppath_training_checks"),
        "gpu_details": gpu_details,
        "single_gpu_probe": micro_res,
        "tested_train_batches": train_candidates,
        "probes": probes,
        "peak_vram_per_gpu": winning_probe.get("vram_after_step", []),
        "largest_safe_global_batch": largest_safe_bs,
        "selected_micro_batch_size": rec.get("largest_safe_microbatch"),
        "selected_grad_accum_steps": rec.get("recommended_grad_accum_steps"),
        "selected_per_gpu_train_batch": rec.get("selected_per_gpu_train_batch"),
        "effective_global_batch_size": rec.get("effective_global_batch_size"),
        "strict_fp32_bs32_feasible": rec.get("strict_fp32_bs32_feasible") if isinstance(rec, dict) else None,
        "recommendation": rec,
        "recommended_training_config": rec,
        "eval_probes": eval_probes,
        "eval_recommendation": eval_rec,
        "selected_eval_batch_size": (eval_rec or {}).get("selected_eval_batch_size"),
        "selected_eval_use_data_parallel": (eval_rec or {}).get("selected_eval_use_data_parallel"),
        "selected_per_gpu_eval_batch": (eval_rec or {}).get("selected_per_gpu_eval_batch"),
        "tested_eval_batches": eval_candidates,
        "eval_peak_vram_per_gpu": (eval_rec or {}).get("eval_peak_vram_per_gpu", []),
        "gate_audit": gate_audit,
        "warnings": warnings,
        "failures": failures,
    }
    if output_json_paths:
        for jp in output_json_paths:
            out_p = Path(jp)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = Path(str(out_p) + ".tmp")
            tmp_p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            os.replace(tmp_p, out_p)
            print(f"[PREFLIGHT JSON SAVED] {out_p}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-size", type=int, default=256, choices=[224, 256, 480])
    parser.add_argument("--target-global-bs", type=int, default=32)
    parser.add_argument("--candidate-batches", type=str, default="32,16,8,4,2")
    parser.add_argument("--freeze-first-stages", type=int, default=0)
    parser.add_argument("--bn-pretrain", action="store_true", help="Test OCT2017 bn_pretrain=True parity.")
    parser.add_argument("--revision", type=str, default=HF_REVISION)
    parser.add_argument("--snapshot-root", type=str, default=None)
    parser.add_argument("--lr-decoder", type=float, default=5e-4)
    parser.add_argument("--lr-encoder", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--skip-dual-gpu-check", action="store_true")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    snapshot = args.snapshot_root or prepare_medimageinsight_assets(revision=args.revision)
    print(f"[ASSETS] {snapshot}")

    import subprocess
    git_prov = None
    try:
        git_prov = {
            "branch": subprocess.check_output(["git", "-C", str(REPO_ROOT), "branch", "--show-current"], text=True).strip(),
            "head_commit": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "remote_url": subprocess.check_output(["git", "-C", str(REPO_ROOT), "remote", "get-url", "origin"], text=True).strip(),
        }
    except Exception:
        git_prov = {"repo_root": str(REPO_ROOT)}

    run_e1_notebook_preflight(
        input_size=args.input_size,
        bn_pretrain=args.bn_pretrain,
        lr_decoder=args.lr_decoder,
        lr_encoder=args.lr_encoder,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        snapshot_root=snapshot,
        pretrained=True,
        freeze_first_stages=args.freeze_first_stages,
        gradient_checkpointing=True,
        target_global_bs=args.target_global_bs,
        use_amp=False,
        verify_checkpoint_hash=True,
        git_provenance=git_prov,
        output_json_paths=[args.output_json] if args.output_json else None,
    )


if __name__ == "__main__":
    main()
