from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from nnMamba import DynMambaGenerator3D, UNet3DGenerator
from dynmamba.models.patchgan3d import PatchGAN3D, init_weights


def build_generator(cfg: Dict, allow_fallback: bool = False) -> nn.Module:
    """Build 3D Generator (baseline single-phase or unified phase-conditioned) from YAML config."""
    mcfg = cfg["model"]
    mtype = mcfg.get("model_type", "dynmamba3d").lower()
    common_kwargs = dict(
        in_ch=int(mcfg.get("in_ch", 1)),
        out_ch=int(mcfg.get("out_ch", 1)),
        channels=int(mcfg.get("channels", 16)),
        blocks=int(mcfg.get("blocks", 2)),
        residual_delta=bool(mcfg.get("residual_delta", True)),
        use_phase_cond=bool(mcfg.get("use_phase_cond", False)),
    )
    if mtype == "dynmamba3d":
        net_g = DynMambaGenerator3D(
            **common_kwargs,
            use_mamba=True,
            num_phases=int(mcfg.get("num_phases", 3)),
            phase_emb_dim=int(mcfg.get("phase_emb_dim", 32)),
            allow_fallback=allow_fallback,
            scan_mode=str(mcfg.get("scan_mode", "legacy")),
            use_mamba_dwconv=bool(mcfg.get("use_mamba_dwconv", False)),
        )
    elif mtype == "unet3d":
        net_g = UNet3DGenerator(**common_kwargs)
    else:
        raise ValueError(f"Unsupported model_type: {mtype}")
    init_weights(net_g, init_type="normal", init_gain=0.02)
    if hasattr(net_g, "reset_output_head"):
        net_g.reset_output_head()
    return net_g


def build_discriminator(cfg: Dict) -> Optional[nn.Module]:
    """Build 2-channel 3D PatchGAN Discriminator (with optional Phase Projection) when use_gan is enabled."""
    mcfg = cfg["model"]
    if not bool(mcfg.get("use_gan", True)):
        return None
    in_ch = int(mcfg.get("in_ch", 1)) + int(mcfg.get("out_ch", 1))
    net_d = PatchGAN3D(
        in_ch=in_ch,
        ndf=int(mcfg.get("disc_ndf", mcfg.get("ndf", 32))),
        n_layers=int(mcfg.get("disc_n_layers", mcfg.get("n_layers_d", 3))),
        use_phase_cond=bool(mcfg.get("use_phase_cond", False)),
        num_phases=int(mcfg.get("num_phases", 3)),
        use_spectral_norm=bool(mcfg.get("disc_spectral_norm", False)),
    )
    init_weights(net_d, init_type="normal", init_gain=0.02)
    return net_d


def _gaussian_window_3d(patch_size: Tuple[int, int, int], sigma_scale: float = 0.25) -> torch.Tensor:
    coords = []
    for s in patch_size:
        c = torch.linspace(-1.0, 1.0, s)
        coords.append(torch.exp(-0.5 * (c / sigma_scale) ** 2))
    wz, wy, wx = coords
    w3d = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    return torch.clamp(w3d, min=1e-3)


def _compute_starts(length: int, patch_len: int, step: int):
    if length <= patch_len:
        return [0]
    starts = list(range(0, length - patch_len + 1, step))
    if starts[-1] != length - patch_len:
        starts.append(length - patch_len)
    return starts


@torch.no_grad()
def sliding_window_infer_3d(
    model: nn.Module,
    ncct: torch.Tensor,
    phase_id: Optional[int] = None,
    patch_size: Tuple[int, int, int] = (32, 128, 128),
    overlap: Tuple[int, int, int] = (8, 32, 32),
    use_amp: bool = True,
) -> torch.Tensor:
    """
    3D Gaussian-weighted sliding-window inference for full NCCT volume.
    Args:
        ncct: (1, 1, D, H, W) tensor on target device
        phase_id: optional phase index (0: AP, 1: PVP, 2: DP) for phase-conditioned models
    Returns:
        pred: (1, out_ch, D, H, W) tensor in [-1, 1]
    """
    device = ncct.device
    _, _, d, h, w = ncct.shape
    pd, ph, pw = patch_size

    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        ncct_pad = torch.nn.functional.pad(ncct, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=-1.0)
    else:
        ncct_pad = ncct

    _, _, dp, hp, wp = ncct_pad.shape
    sd = max(1, pd - overlap[0])
    sh = max(1, ph - overlap[1])
    sw = max(1, pw - overlap[2])

    z_starts = _compute_starts(dp, pd, sd)
    y_starts = _compute_starts(hp, ph, sh)
    x_starts = _compute_starts(wp, pw, sw)

    p_tensor = torch.tensor([phase_id], dtype=torch.long, device=device) if phase_id is not None else None
    weight = _gaussian_window_3d(patch_size).to(device)[None, None, ...]
    acc: Optional[torch.Tensor] = None
    norm_acc = torch.zeros((1, 1, dp, hp, wp), dtype=torch.float32, device=device)

    amp_enabled = use_amp and (device.type == "cuda")
    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = ncct_pad[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = (model(patch, phase_id=p_tensor) if p_tensor is not None else model(patch)).float()
                if acc is None:
                    acc = torch.zeros((1, out.shape[1], dp, hp, wp), dtype=torch.float32, device=device)
                acc[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += out * weight
                norm_acc[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += weight

    assert acc is not None
    pred = acc / torch.clamp(norm_acc, min=1e-6)
    return pred[:, :, :d, :h, :w]
