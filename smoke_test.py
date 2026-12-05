import argparse
import glob
import os

import torch
import yaml

from dynmamba.models.builder import build_discriminator, build_generator
from dynmamba.models.losses import GANLoss3D, PhaseAwareLoss
from dynmamba.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser(description="Smoke test all 5 fair baseline & unified configs")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--small", action="store_true", help="Use smaller patch (32x64x64) for fast smoke test")
    args = parser.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    shape = (1, 1, 32, 64, 64) if args.small else (1, 1, 32, 128, 128)
    config_paths = sorted(
        glob.glob(os.path.join(os.path.dirname(__file__), "configs", "baseline_*.yaml"))
        + glob.glob(os.path.join(os.path.dirname(__file__), "configs", "unified_*.yaml"))
    )
    assert len(config_paths) == 5, f"Expected 5 configs, found {len(config_paths)}"

    print(f"Running smoke test on device={device}, input_shape={shape}")

    for cfg_path in config_paths:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        seed = int(cfg.get("seed", 42))
        seed_everything(seed, deterministic=True)

        use_phase_cond = bool(cfg["model"].get("use_phase_cond", False))
        net_g = build_generator(cfg, allow_fallback=True).to(device)
        net_d = build_discriminator(cfg)
        if net_d is not None:
            net_d = net_d.to(device)

        x = torch.randn(shape, device=device)
        gt = torch.randn(shape, device=device).clamp(-1.0, 1.0)
        roi = (torch.rand(shape, device=device) > 0.5).float()
        phase_id = torch.tensor([1], dtype=torch.long, device=device) if use_phase_cond else None

        pred = net_g(x, phase_id=phase_id) if use_phase_cond else net_g(x)
        assert pred.shape == gt.shape, f"Shape mismatch: {pred.shape} vs {gt.shape}"

        lcfg = cfg["loss"]
        dcfg = cfg["data"]
        lambda_sep = float(lcfg.get("lambda_sep", 0.0))
        pred_alt = net_g(x, phase_id=(phase_id + 1) % 3) if (use_phase_cond and lambda_sep > 0) else None

        crit_g = PhaseAwareLoss(
            lambda_adv=float(lcfg["lambda_adv"]),
            lambda_pix=float(lcfg["lambda_pix"]),
            lambda_sparse=float(lcfg.get("lambda_sparse", 0.0)),
            lambda_sep=lambda_sep,
            sep_margin=float(lcfg.get("sep_margin", 0.20)),
            gan_mode=str(lcfg["gan_mode"]),
            roi_weight=float(lcfg.get("roi_weight", 1.0)),
            focus_weight=float(lcfg.get("focus_weight", 1.0)),
            hu_window=tuple(float(v) for v in dcfg.get("hu_window", [-1000.0, 1000.0])),
            focus_hu_window=tuple(float(v) for v in lcfg.get("focus_hu_window", [-50.0, 350.0])),
            lambda_delta_hu=float(lcfg.get("lambda_delta_hu", 0.0)),
            lambda_edge=float(lcfg.get("lambda_edge", 0.0)),
            edge_alpha=float(lcfg.get("edge_alpha", 5.0)),
        )
        if net_d is not None:
            disc_fake = net_d(x, pred, phase_id=phase_id) if use_phase_cond else net_d(x, pred)
        else:
            disc_fake = None

        loss_g, stats = crit_g(
            pred, gt, x, disc_pred_fake=disc_fake, pred_alt=pred_alt, use_adv=(net_d is not None), roi_mask=roi
        )
        loss_g.backward()

        if net_d is not None:
            crit_d = GANLoss3D(gan_mode=str(lcfg["gan_mode"]))
            pr = net_d(x, gt, phase_id=phase_id) if use_phase_cond else net_d(x, gt)
            pf = net_d(x, pred.detach(), phase_id=phase_id) if use_phase_cond else net_d(x, pred.detach())
            d_loss = 0.5 * (crit_d(pr, True) + crit_d(pf, False))
            d_loss.backward()

        n_g = sum(p.numel() for p in net_g.parameters())
        n_d = sum(p.numel() for p in net_d.parameters()) if net_d is not None else 0
        print(
            f"[PASS] {os.path.basename(cfg_path):32s} | cond={str(use_phase_cond):5s} | G={n_g/1e6:.3f}M | D={n_d/1e6:.3f}M | "
            f"g_total={stats['g_total']:.3f} | dhu={stats['g_delta_hu']:.4f} | edge={stats['g_edge']:.4f} | "
            f"sp={stats['g_sparse']:.4f} | sep={stats['g_sep']:.4f}"
        )

    with open(config_paths[-1], "r", encoding="utf-8") as f:
        cfg_full = yaml.safe_load(f)
    outs = []
    for _ in range(2):
        seed_everything(42, deterministic=True)
        g = build_generator(cfg_full, allow_fallback=True).to(device)
        inp = torch.randn(shape, device=device)
        p = torch.tensor([0], dtype=torch.long, device=device)
        with torch.no_grad():
            outs.append(g(inp, phase_id=p).cpu())
    max_diff = float((outs[0] - outs[1]).abs().max().item())
    assert max_diff == 0.0, f"Seed determinism failed: max_diff={max_diff}"
    print(f"[PASS] Seed determinism verified (max_diff={max_diff})")


if __name__ == "__main__":
    main()
