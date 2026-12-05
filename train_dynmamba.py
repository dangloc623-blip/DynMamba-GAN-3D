import argparse
import contextlib
import csv
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from dynmamba.data.mct_dataset import (
    MCTPhasePairDataset,
    MCTPhaseVolumeDataset,
    discover_and_split_patients,
    norm_to_hu,
    resolve_phase_list,
)
from dynmamba.models.builder import build_discriminator, build_generator, sliding_window_infer_3d
from dynmamba.models.losses import GANLoss3D, PhaseAwareLoss
from dynmamba.utils.metrics_q1 import (
    FULL_WINDOW_HU,
    SOFT_WINDOW_HU,
    build_clean_body_mask,
    compute_mae_hu,
    compute_psnr_db,
)
from dynmamba.utils.seed import make_torch_generator, make_worker_init_fn, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D DynMamba-GAN / Fair Baselines on MCT-LTDiag")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of MCT-LTDiag")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints & logs")
    parser.add_argument("--phase", type=str, default=None, help="Phase mode: ap | pvp | dp (single) or all (unified)")
    parser.add_argument("--max_patients", type=int, default=None, help="Max patients in TRAIN split (val & test kept intact)")
    parser.add_argument("--seed", type=int, default=None, help="Override global seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override per-GPU batch_size")
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="Override grad_accum_steps")
    parser.add_argument("--allow_fallback", action="store_true", help="Allow CPU/no-mamba_ssm fallback for debugging")
    return parser.parse_args()


def load_config(args) -> Dict:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.phase is not None:
        cfg["data"]["phase"] = str(args.phase).lower()
    if args.max_patients is not None:
        cfg["data"]["max_patients"] = int(args.max_patients)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.grad_accum_steps is not None:
        cfg["train"]["grad_accum_steps"] = int(args.grad_accum_steps)
    return cfg


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_ddp = world_size > 1
    if is_ddp:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
        else:
            backend = "gloo"
        dist.init_process_group(backend=backend)
    return is_ddp, rank, local_rank, world_size


def make_poly_lambda(total_steps: int, power: float = 0.9):
    total_steps = max(1, int(total_steps))

    def _fn(step: int) -> float:
        progress = min(1.0, max(0.0, float(step) / float(total_steps)))
        return max(1e-6, (1.0 - progress) ** power)

    return _fn


@torch.no_grad()
def evaluate_val(
    net_g: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    patch_size,
    hu_window,
    use_amp: bool,
    use_phase_cond: bool,
    active_phases: List[str],
) -> Dict[str, float]:
    """Validate using Clean Body Mask + Dual-Window (Full [-1000,1000] & Soft [-200,300] HU)."""
    net_g.eval()
    hu_min, hu_max = float(hu_window[0]), float(hu_window[1])
    full_maes: Dict[str, List[float]] = {p: [] for p in active_phases}
    full_psnrs: Dict[str, List[float]] = {p: [] for p in active_phases}
    soft_maes: Dict[str, List[float]] = {p: [] for p in active_phases}
    soft_psnrs: Dict[str, List[float]] = {p: [] for p in active_phases}

    l_full = FULL_WINDOW_HU[1] - FULL_WINDOW_HU[0]
    l_soft = SOFT_WINDOW_HU[1] - SOFT_WINDOW_HU[0]

    for batch in val_loader:
        ncct = batch["ncct"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        pname = str(batch["phase_name"][0]).lower()
        pid = int(batch["phase_id"][0]) if use_phase_cond else None

        pred = sliding_window_infer_3d(net_g, ncct, phase_id=pid, patch_size=patch_size, overlap=(8, 32, 32), use_amp=use_amp)

        pred_hu = norm_to_hu(pred.cpu().numpy()[0, 0], hu_min, hu_max)
        gt_hu = norm_to_hu(target.cpu().numpy()[0, 0], hu_min, hu_max)
        body_mask = build_clean_body_mask(gt_hu)

        p_full = np.clip(pred_hu, *FULL_WINDOW_HU)
        t_full = np.clip(gt_hu, *FULL_WINDOW_HU)
        full_maes[pname].append(compute_mae_hu(p_full, t_full, body_mask))
        full_psnrs[pname].append(compute_psnr_db(p_full, t_full, l_full, body_mask))

        p_soft = np.clip(pred_hu, *SOFT_WINDOW_HU)
        t_soft = np.clip(gt_hu, *SOFT_WINDOW_HU)
        soft_maes[pname].append(compute_mae_hu(p_soft, t_soft, body_mask))
        soft_psnrs[pname].append(compute_psnr_db(p_soft, t_soft, l_soft, body_mask))

    metrics: Dict[str, float] = {}
    for n in active_phases:
        metrics[f"val_full_mae_{n}"] = float(np.nanmean(full_maes[n]))
        metrics[f"val_full_psnr_{n}"] = float(np.nanmean(full_psnrs[n]))
        metrics[f"val_soft_mae_{n}"] = float(np.nanmean(soft_maes[n]))
        metrics[f"val_soft_psnr_{n}"] = float(np.nanmean(soft_psnrs[n]))
    metrics["val_full_mae_mean"] = float(np.mean([metrics[f"val_full_mae_{n}"] for n in active_phases]))
    metrics["val_full_psnr_mean"] = float(np.mean([metrics[f"val_full_psnr_{n}"] for n in active_phases]))
    metrics["val_soft_mae_mean"] = float(np.mean([metrics[f"val_soft_mae_{n}"] for n in active_phases]))
    metrics["val_soft_psnr_mean"] = float(np.mean([metrics[f"val_soft_psnr_{n}"] for n in active_phases]))
    return metrics


def main():
    args = parse_args()
    cfg = load_config(args)
    is_ddp, rank, local_rank, world_size = setup_distributed()
    is_main = (rank == 0)

    try:
        seed = int(cfg.get("seed", 42))
        seed_everything(seed + rank, deterministic=True)

        dcfg = cfg["data"]
        tcfg = cfg["train"]
        lcfg = cfg["loss"]
        mcfg = cfg["model"]

        phase_mode = str(dcfg.get("phase", "all")).lower()
        active_phases = resolve_phase_list(phase_mode)
        use_phase_cond = bool(mcfg.get("use_phase_cond", False))
        if phase_mode == "all" and not use_phase_cond:
            raise ValueError("phase='all' requires use_phase_cond=True (Unified model). For baselines, pass --phase ap|pvp|dp.")

        if is_main:
            os.makedirs(args.output_dir, exist_ok=True)
            with open(os.path.join(args.output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

        split_path = os.path.join(args.output_dir, f"split_seed{seed}_n{dcfg.get('max_patients', 'all')}.json") if is_main else None
        splits = discover_and_split_patients(
            data_root=args.data_root,
            max_patients=dcfg.get("max_patients"),
            max_val_patients=dcfg.get("max_val_patients", 20),
            max_test_patients=dcfg.get("max_test_patients", 20),
            train_ratio=float(dcfg.get("train_ratio", 0.70)),
            val_ratio=float(dcfg.get("val_ratio", 0.15)),
            seed=seed,
            save_split_path=split_path,
        )

        patch_size = tuple(int(x) for x in dcfg.get("patch_size", [32, 128, 128]))
        hu_window = tuple(float(x) for x in dcfg.get("hu_window", [-1000.0, 1000.0]))
        input_norm = bool(dcfg.get("input_is_normalized", True))

        train_ds = MCTPhasePairDataset(
            splits["train"],
            phase=phase_mode,
            patch_size=patch_size,
            patches_per_volume=int(dcfg.get("patches_per_volume", 16)),
            hu_window=hu_window,
            fg_sample_prob=float(dcfg.get("fg_sample_prob", 0.70)),
            augment=True,
            input_is_normalized=input_norm,
        )
        val_ds = MCTPhaseVolumeDataset(
            splits["val"],
            phase=phase_mode,
            hu_window=hu_window,
            input_is_normalized=input_norm,
        )

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=True)
            if is_ddp
            else None
        )
        num_workers = int(dcfg.get("num_workers", 2))
        train_loader = DataLoader(
            train_ds,
            batch_size=int(tcfg.get("batch_size", 4)),
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
            worker_init_fn=make_worker_init_fn(seed + rank * 1000),
            generator=None if is_ddp else make_torch_generator(seed),
            drop_last=True,
        )
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        raw_g = build_generator(cfg, allow_fallback=args.allow_fallback).to(device)
        raw_d = build_discriminator(cfg)
        if raw_d is not None:
            raw_d = raw_d.to(device)

        if is_ddp:
            net_g = DDP(raw_g, device_ids=[local_rank] if device.type == "cuda" else None)
            net_d = DDP(raw_d, device_ids=[local_rank] if device.type == "cuda" else None) if raw_d is not None else None
        else:
            net_g = raw_g
            net_d = raw_d

        n_params_g = sum(p.numel() for p in raw_g.parameters())
        n_params_d = sum(p.numel() for p in raw_d.parameters()) if raw_d is not None else 0
        if is_main:
            print(
                f"[{cfg['experiment_name']} | phase={phase_mode}] DDP={is_ddp} (world_size={world_size}) | "
                f"Train pairs={len(train_ds)//int(dcfg.get('patches_per_volume', 16))} | "
                f"G={n_params_g:,} ({n_params_g/1e6:.3f}M) | D={n_params_d:,}",
                flush=True,
            )

        lambda_sep = float(lcfg.get("lambda_sep", 0.0))
        focus_hu_window = tuple(float(x) for x in lcfg.get("focus_hu_window", [-50.0, 350.0]))
        criterion_g = PhaseAwareLoss(
            lambda_adv=float(lcfg.get("lambda_adv", 1.0)),
            lambda_pix=float(lcfg.get("lambda_pix", 100.0)),
            lambda_sparse=float(lcfg.get("lambda_sparse", 0.0)),
            lambda_sep=lambda_sep,
            sep_margin=float(lcfg.get("sep_margin", 0.20)),
            gan_mode=str(lcfg.get("gan_mode", "lsgan")),
            roi_weight=float(lcfg.get("roi_weight", 1.0)),
            focus_weight=float(lcfg.get("focus_weight", 1.0)),
            hu_window=hu_window,
            focus_hu_window=focus_hu_window,
            lambda_delta_hu=float(lcfg.get("lambda_delta_hu", 0.0)),
            lambda_edge=float(lcfg.get("lambda_edge", 0.0)),
            edge_alpha=float(lcfg.get("edge_alpha", 5.0)),
        )
        criterion_d = GANLoss3D(gan_mode=str(lcfg.get("gan_mode", "lsgan")))

        epochs = int(tcfg.get("epochs", 20))
        grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
        poly_power = float(tcfg.get("poly_power", 0.9))
        warmup_epochs = int(tcfg.get("gan_warmup_epochs", 2))
        grad_clip = float(tcfg.get("grad_clip_norm", 5.0))
        use_amp = bool(tcfg.get("amp", True)) and (device.type == "cuda")

        opt_g = torch.optim.Adam(
            net_g.parameters(),
            lr=float(tcfg.get("lr_g", 2e-4)),
            betas=(float(tcfg.get("beta1", 0.5)), float(tcfg.get("beta2", 0.999))),
        )
        steps_per_epoch = max(1, len(train_loader) // grad_accum)
        total_opt_steps = max(1, epochs * steps_per_epoch)
        sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda=make_poly_lambda(total_opt_steps, poly_power))
        scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)

        if net_d is not None:
            opt_d = torch.optim.Adam(
                net_d.parameters(),
                lr=float(tcfg.get("lr_d", 1e-4)),
                betas=(float(tcfg.get("beta1", 0.5)), float(tcfg.get("beta2", 0.999))),
            )
            sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda=make_poly_lambda(total_opt_steps, poly_power))
            scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
        else:
            opt_d = sched_d = scaler_d = None

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        best_val_mae = float("inf")
        history: List[Dict[str, float]] = []
        epoch_times: List[float] = []

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            net_g.train()
            if net_d is not None:
                net_d.train()

            use_adv_now = (net_d is not None) and (epoch > warmup_epochs)
            epoch_logs: Dict[str, List[float]] = {
                "g_total": [],
                "g_pix": [],
                "g_delta_hu": [],
                "g_edge": [],
                "g_sparse": [],
                "g_sep": [],
                "g_adv": [],
                "d_loss": [],
            }

            opt_g.zero_grad(set_to_none=True)
            if opt_d is not None:
                opt_d.zero_grad(set_to_none=True)

            for step_idx, batch in enumerate(train_loader, start=1):
                ncct = batch["ncct"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                roi_mask = batch["roi_mask"].to(device, non_blocking=True)
                phase_id = batch["phase_id"].to(device, non_blocking=True) if use_phase_cond else None
                is_sync_step = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))

                if net_d is not None:
                    for p in net_d.parameters():
                        p.requires_grad_(False)

                g_sync_ctx = contextlib.nullcontext() if (not is_ddp or is_sync_step) else net_g.no_sync()
                with g_sync_ctx:
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        pred_1p = net_g(ncct, phase_id=phase_id) if use_phase_cond else net_g(ncct)
                        pred_alt = None
                        if use_phase_cond and lambda_sep > 0.0:
                            shift = torch.randint(1, 3, phase_id.shape, device=device)
                            alt_phase_id = (phase_id + shift) % 3
                            pred_alt = net_g(ncct, phase_id=alt_phase_id)

                        if use_adv_now and net_d is not None:
                            disc_fake = net_d(ncct, pred_1p, phase_id=phase_id) if use_phase_cond else net_d(ncct, pred_1p)
                        else:
                            disc_fake = None

                        loss_g, g_stats = criterion_g(
                            pred_1p=pred_1p,
                            target_1p=target,
                            ncct=ncct,
                            disc_pred_fake=disc_fake,
                            pred_alt=pred_alt,
                            use_adv=use_adv_now,
                            roi_mask=roi_mask,
                        )
                        loss_g_scaled = loss_g / grad_accum
                    scaler_g.scale(loss_g_scaled).backward()

                if is_sync_step:
                    if grad_clip > 0:
                        scaler_g.unscale_(opt_g)
                        torch.nn.utils.clip_grad_norm_(net_g.parameters(), grad_clip)
                    scaler_g.step(opt_g)
                    scaler_g.update()
                    opt_g.zero_grad(set_to_none=True)
                    sched_g.step()

                for k in ("g_total", "g_pix", "g_delta_hu", "g_edge", "g_sparse", "g_sep", "g_adv"):
                    epoch_logs[k].append(g_stats[k])

                if use_adv_now and net_d is not None and opt_d is not None and scaler_d is not None:
                    for p in net_d.parameters():
                        p.requires_grad_(True)
                    d_sync_ctx = contextlib.nullcontext() if (not is_ddp or is_sync_step) else net_d.no_sync()
                    with d_sync_ctx:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            if use_phase_cond:
                                pred_real = net_d(ncct, target, phase_id=phase_id)
                                pred_fake = net_d(ncct, pred_1p.detach(), phase_id=phase_id)
                            else:
                                pred_real = net_d(ncct, target)
                                pred_fake = net_d(ncct, pred_1p.detach())
                            loss_d = 0.5 * (
                                criterion_d(pred_real, target_is_real=True)
                                + criterion_d(pred_fake, target_is_real=False)
                            )
                            loss_d_scaled = loss_d / grad_accum
                        scaler_d.scale(loss_d_scaled).backward()

                    if is_sync_step:
                        if grad_clip > 0:
                            scaler_d.unscale_(opt_d)
                            torch.nn.utils.clip_grad_norm_(net_d.parameters(), grad_clip)
                        scaler_d.step(opt_d)
                        scaler_d.update()
                        opt_d.zero_grad(set_to_none=True)
                        sched_d.step()

                    epoch_logs["d_loss"].append(float(loss_d.detach().item()))
                else:
                    epoch_logs["d_loss"].append(0.0)

                if is_main and (step_idx % 100 == 0 or step_idx == len(train_loader)):
                    print(
                        f"  [Epoch {epoch:02d}/{epochs}] Step {step_idx:04d}/{len(train_loader):04d} | "
                        f"G={g_stats['g_total']:.2f} (pix={g_stats['g_pix']:.4f}, dhu={g_stats['g_delta_hu']:.4f}, "
                        f"edge={g_stats['g_edge']:.4f}, sp={g_stats['g_sparse']:.4f}, "
                        f"sep={g_stats['g_sep']:.4f}, adv={g_stats['g_adv']:.4f}) | D={epoch_logs['d_loss'][-1]:.4f}",
                        flush=True,
                    )

            if is_ddp:
                dist.barrier()

            if is_main:
                val_metrics = evaluate_val(
                    raw_g, val_loader, device, patch_size, hu_window, use_amp, use_phase_cond, active_phases
                )
                dt = time.time() - t0
                epoch_times.append(dt)

                row = {
                    "epoch": epoch,
                    "lr_g": float(opt_g.param_groups[0]["lr"]),
                    "train_g_total": float(np.mean(epoch_logs["g_total"])),
                    "train_g_pix": float(np.mean(epoch_logs["g_pix"])),
                    "train_g_delta_hu": float(np.mean(epoch_logs["g_delta_hu"])),
                    "train_g_edge": float(np.mean(epoch_logs["g_edge"])),
                    "train_g_sparse": float(np.mean(epoch_logs["g_sparse"])),
                    "train_g_sep": float(np.mean(epoch_logs["g_sep"])),
                    "train_g_adv": float(np.mean(epoch_logs["g_adv"])),
                    "train_d_loss": float(np.mean(epoch_logs["d_loss"])),
                    **val_metrics,
                    "epoch_sec": dt,
                }
                history.append(row)
                print(
                    f"Epoch {epoch:02d}/{epochs} | G={row['train_g_total']:.2f} | "
                    f"Soft MAE={row['val_soft_mae_mean']:.2f} HU (PSNR={row['val_soft_psnr_mean']:.2f} dB) | "
                    f"Full MAE={row['val_full_mae_mean']:.2f} HU | {dt:.1f}s",
                    flush=True,
                )

                ckpt = {
                    "epoch": epoch,
                    "config": cfg,
                    "net_g": raw_g.state_dict(),
                    "net_d": raw_d.state_dict() if raw_d is not None else None,
                    "val_metrics": val_metrics,
                }
                torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
                if val_metrics["val_soft_mae_mean"] < best_val_mae:
                    best_val_mae = val_metrics["val_soft_mae_mean"]
                    torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))

            if is_ddp:
                dist.barrier()

        if is_main:
            hist_path = os.path.join(args.output_dir, "history.csv")
            with open(hist_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

            peak_vram_gb = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            )
            summary = {
                "experiment_name": cfg["experiment_name"],
                "phase_mode": phase_mode,
                "seed": seed,
                "world_size": world_size,
                "params_g": n_params_g,
                "params_g_m": round(n_params_g / 1e6, 4),
                "params_d": n_params_d,
                "best_val_soft_mae_hu": round(best_val_mae, 4),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "avg_epoch_sec": round(float(np.mean(epoch_times)), 2),
                "train_patients": len(splits["train"]),
                "val_patients": len(splits["val"]),
                "test_patients": len(splits["test"]),
            }
            with open(os.path.join(args.output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print("Training complete. Summary:", json.dumps(summary, indent=2))
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
