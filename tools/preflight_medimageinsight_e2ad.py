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


def _verify_gradient_coverage(ref: nn.Module, freeze_first_stages: int) -> tuple:
    stage_grads = []
    for s_idx, (conv, block) in enumerate(zip(ref.edc_encoder.davit.convs, ref.edc_encoder.davit.blocks)):
        grads = [
            p.grad for p in list(conv.parameters()) + list(block.parameters())
            if p.requires_grad and p.grad is not None
        ]
        norm = float(torch.sqrt(sum(g.detach().float().pow(2).sum() for g in grads)).item()) if grads else 0.0
        stage_grads.append({"stage": s_idx + 1, "grad_norm": norm, "nonzero": norm > 0.0})
    if not all(item["nonzero"] for item in stage_grads[freeze_first_stages:]):
        raise RuntimeError(f"Zero or missing gradients in trainable DaViT stages: {stage_grads}")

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
            train_encoder=True,
            bn_pretrain=bn_pretrain,
            encoder_name="medimageinsight_davit",
            pretrained_encoder=pretrained,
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

        enc_params = [p for p in ref.edc_encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        other_params = [p for p in ref.parameters() if p.requires_grad and id(p) not in enc_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": lr_encoder, "weight_decay": weight_decay},
                {"params": other_params, "lr": lr_decoder, "weight_decay": weight_decay},
            ],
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
            if freeze_first_stages < 4:
                if not dp_checks["encoder_training"]:
                    raise AssertionError("DaViT encoder entered eval() during training forward (bn_pretrain bug).")
                for st in dp_checks["stages"]:
                    if not st["frozen"] and (not st["block_training"] or st["droppath_active_count"] < st["droppath_count"]):
                        raise AssertionError(f"Trainable DaViT block/DropPath disabled during training forward: {st}")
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
        expected_eq = 0.5 * loss_o_val + 0.5 * loss_t_val + float(ref.alpha_aux) * loss_aux_val
        eq_diff = abs(loss_tot_val - expected_eq)
        tol = 5e-3 if use_amp else 1e-5
        if eq_diff > tol:
            raise AssertionError(f"Total loss mismatch vs 0.5*LO+0.5*LT+alpha*Laux: diff={eq_diff}")

        enc_probe = ref.edc_encoder.first_trainable_parameter()
        dec_probe = ref.edc_decoder_1.layer1[0].conv1.weight
        enc_before = enc_probe.detach().clone() if enc_probe is not None else None
        dec_before = dec_probe.detach().clone()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            stage_grads, module_grad_norms = _verify_gradient_coverage(ref, freeze_first_stages)
            torch.nn.utils.clip_grad_norm_(ref.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            stage_grads, module_grad_norms = _verify_gradient_coverage(ref, freeze_first_stages)
            torch.nn.utils.clip_grad_norm_(ref.parameters(), grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        enc_delta = float(torch.norm(enc_probe.detach().float() - enc_before.float()).item()) if enc_before is not None else 0.0
        dec_delta = float(torch.norm(dec_probe.detach().float() - dec_before.float()).item())
        if enc_before is not None and enc_delta <= 0.0:
            raise RuntimeError("Trainable MedImageInsight parameter did not update on optimizer.step().")
        if dec_delta <= 0.0:
            raise RuntimeError("Decoder parameter did not update on optimizer.step().")

        elapsed = time.time() - t0
        return {
            "status": "PASS",
            "batch_size": int(x.shape[0]),
            "gpu_ids": gpu_ids,
            "data_parallel": isinstance(model, nn.DataParallel),
            "bn_pretrain_tested": bn_pretrain,
            "encoder_training_mode_preserved": bool(ref.edc_encoder.training),
            "droppath_training_checks": dp_checks,
            "loss": loss_tot_val,
            "forward_losses": {
                "loss": loss_tot_val,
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
                "decoder_probe_l2_delta": dec_delta,
                "encoder_updated": bool(enc_delta > 0.0),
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
        for obj in (loss, out, x, enc_before, dec_before, scaler, optimizer, model, base_model):
            del obj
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
) -> dict:
    """Shared E1 preflight entrypoint invoked by all four E1 Kaggle notebooks (no training loop)."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_details = per_gpu_vram_report()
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
    )
    if micro_res["status"] != "PASS":
        raise RuntimeError(f"E1 micro-batch preflight failed: {micro_res}")

    print(
        f"[PASS] E1 Single-Device Smoke (BS=2, bn_pretrain={bn_pretrain}, enc_train_kept={micro_res['encoder_training_mode_preserved']}, "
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
            "note": "CPU runtime: full global BS=32 / 2x T4 VRAM probe skipped until Kaggle GPU session.",
        }
        cuda_avail = False
    else:
        cuda_avail = True
        use_dual = n_gpus >= 2
        for cand_bs in (32, 16, 8, 4, 2):
            healthy_now, health_msg = _check_cuda_healthy()
            if not healthy_now:
                failures.append(health_msg)
                warnings.append(f"Stopped probing before BS={cand_bs}: {health_msg}")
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
            )
            probes.append(res)
            print(f"  [PROBE BS={cand_bs:>2} dual_gpu={use_dual}] status={res['status']}")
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
                "strict_fp32_bs32_feasible": False,
                "note": "All candidate batch sizes OOMed or errored in FP32 with freeze_first_stages=0. Inspect failures/VRAM before proceeding.",
            }
        elif largest_safe_bs < target_global_bs:
            accum = (target_global_bs + largest_safe_bs - 1) // largest_safe_bs
            rec = {
                "largest_safe_microbatch": largest_safe_bs,
                "recommended_grad_accum_steps": accum,
                "effective_global_batch_size": largest_safe_bs * accum,
                "strict_fp32_bs32_feasible": False,
                "note": (
                    f"BS={target_global_bs} OOMed. Largest safe batch size={largest_safe_bs}; "
                    f"propose documented grad_accum_steps={accum} to preserve effective BS={target_global_bs} "
                    "without silently freezing stages or changing precision."
                ),
            }
        else:
            rec = {
                "largest_safe_microbatch": largest_safe_bs,
                "recommended_grad_accum_steps": 1,
                "effective_global_batch_size": largest_safe_bs,
                "strict_fp32_bs32_feasible": not bool(use_amp),
                "note": f"FP32 global BS={target_global_bs} fits cleanly.",
            }
        print("[E1 PREFLIGHT RECOMMENDATION]", json.dumps(rec, indent=2))

    winning_probe = next((p for p in reversed(probes) if p.get("status") == "PASS"), micro_res)
    payload = {
        "passed_micro": True,
        "cuda_available": cuda_avail,
        "git_branch": (git_provenance or {}).get("branch"),
        "git_commit": (git_provenance or {}).get("head_commit"),
        "repo_provenance": git_provenance,
        "encoder_repo_id": HF_REPO_ID,
        "encoder_revision": HF_REVISION,
        "checkpoint_revision": HF_CHECKPOINT_REVISION,
        "checkpoint_sha256": HF_CHECKPOINT_SHA256,
        "checkpoint_size_bytes": HF_CHECKPOINT_SIZE_BYTES,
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
        "probes": probes,
        "peak_vram_per_gpu": winning_probe.get("vram_after_step", []),
        "largest_safe_global_batch": largest_safe_bs,
        "strict_fp32_bs32_feasible": rec.get("strict_fp32_bs32_feasible") if isinstance(rec, dict) else None,
        "recommendation": rec,
        "recommended_training_config": rec,
        "gate_audit": gate_audit,
        "warnings": warnings,
        "failures": failures,
    }
    if output_json_paths:
        for jp in output_json_paths:
            out_p = Path(jp)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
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
