from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss3D(nn.Module):
    """3D Adversarial loss supporting LSGAN (default, AMP-safe) and vanilla BCEWithLogits."""

    def __init__(self, gan_mode: str = "lsgan"):
        super().__init__()
        self.gan_mode = gan_mode.lower()
        if self.gan_mode == "lsgan":
            self.loss = nn.MSELoss()
        elif self.gan_mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported gan_mode: {gan_mode}")

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        pred_f32 = prediction.float()
        target = torch.ones_like(pred_f32) if target_is_real else torch.zeros_like(pred_f32)
        return self.loss(pred_f32, target)


class SobelEdgeWeightedL1Loss3D(nn.Module):
    """
    Parameter-free 3D Sobel Edge-Weighted L1 Loss for T4-friendly boundary sharpening:
        L_edge = mean( (1 + alpha * |grad_Sobel(Y_soft)| / (max(|grad_Sobel(Y_soft)|) + eps)) * |Y_hat - Y| )
    Computing 3D Sobel on soft-tissue clipped GT CECT ([-200, 400] HU) prevents air/bone jumps
    from dominating max normalization, focusing high weight on liver, kidney, aorta, and portal vein edges.
    """

    def __init__(
        self,
        alpha: float = 5.0,
        clip_lo: float = -0.2,
        clip_hi: float = 0.4,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.clip_lo = float(clip_lo)
        self.clip_hi = float(clip_hi)
        self.eps = float(eps)

        s = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        d = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
        kz = d[:, None, None] * s[None, :, None] * s[None, None, :]
        ky = s[:, None, None] * d[None, :, None] * s[None, None, :]
        kx = s[:, None, None] * s[None, :, None] * d[None, None, :]
        kernels = torch.stack([kz, ky, kx], dim=0).unsqueeze(1) / 16.0
        self.register_buffer("sobel_kernels", kernels, persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        t_soft = torch.clamp(t, self.clip_lo, self.clip_hi)
        kernels = self.sobel_kernels.to(device=t.device, dtype=torch.float32)
        t_pad = F.pad(t_soft, (1, 1, 1, 1, 1, 1), mode="replicate")
        grads = F.conv3d(t_pad, kernels, stride=1, padding=0)
        grad_mag = torch.sqrt((grads * grads).sum(dim=1, keepdim=True) + self.eps)
        grad_max = grad_mag.amax(dim=(1, 2, 3, 4), keepdim=True)
        edge_w = 1.0 + self.alpha * (grad_mag / (grad_max + self.eps))
        return (edge_w * torch.abs(p - t)).mean()


class PhaseAwareLoss(nn.Module):
    """
    Composite Generator objective for Single-Phase Baselines & Unified Phase-Conditioned 3D DynMamba-GAN:
        L_G = lambda_adv * L_adv + lambda_pix * L_L1_windowed
              + lambda_delta_hu * L_delta_HU + lambda_edge * L_sobel_edge
              + lambda_sparse * L_sparse + lambda_sep * L_sep
    - L_L1_windowed: GT-based soft-tissue/vessel window weighting W(Y) (e.g. [-50, 350] HU).
    - L_delta_HU: enhancement-weighted Delta-HU difference loss on contrast-enhancing regions.
    - L_sobel_edge: parameter-free 3D Sobel edge-weighted L1 loss for sharp anatomical boundaries.
    - L_sparse: data-driven static-region sparsity plus non-negative enhancement penalty.
    - L_sep: dimensionless, scale-invariant relative phase divergence on GT-enhancing regions.
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_pix: float = 100.0,
        lambda_sparse: float = 0.0,
        lambda_sep: float = 0.0,
        sep_margin: float = 0.20,
        gan_mode: str = "lsgan",
        roi_weight: float = 1.0,
        focus_weight: float = 1.0,
        hu_window: Tuple[float, float] = (-1000.0, 1000.0),
        focus_hu_window: Tuple[float, float] = (-50.0, 350.0),
        lambda_delta_hu: float = 0.0,
        lambda_edge: float = 0.0,
        edge_alpha: float = 5.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.lambda_adv = float(lambda_adv)
        self.lambda_pix = float(lambda_pix)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_sep = float(lambda_sep)
        self.sep_margin = float(sep_margin)
        self.roi_weight = float(roi_weight)
        self.focus_weight = float(focus_weight)
        self.lambda_delta_hu = float(lambda_delta_hu)
        self.lambda_edge = float(lambda_edge)
        self.eps = float(eps)

        hu_min, hu_max = float(hu_window[0]), float(hu_window[1])
        hu_span = max(hu_max - hu_min, 1e-6)
        f_min, f_max = float(focus_hu_window[0]), float(focus_hu_window[1])
        self.focus_lo = 2.0 * (f_min - hu_min) / hu_span - 1.0
        self.focus_hi = 2.0 * (f_max - hu_min) / hu_span - 1.0

        sobel_lo = 2.0 * (-200.0 - hu_min) / hu_span - 1.0
        sobel_hi = 2.0 * (400.0 - hu_min) / hu_span - 1.0

        self.gan_loss = GANLoss3D(gan_mode=gan_mode)
        self.edge_loss = (
            SobelEdgeWeightedL1Loss3D(alpha=edge_alpha, clip_lo=sobel_lo, clip_hi=sobel_hi, eps=self.eps)
            if self.lambda_edge > 0.0
            else None
        )

    def forward(
        self,
        pred_1p: torch.Tensor,
        target_1p: torch.Tensor,
        ncct: torch.Tensor,
        disc_pred_fake: Optional[torch.Tensor] = None,
        pred_alt: Optional[torch.Tensor] = None,
        use_adv: bool = True,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_f = pred_1p.float()
        target_f = target_1p.float()
        ncct_f = ncct.float()

        # 1. Windowed Weighted L1 reconstruction based on GT CECT soft-tissue/vessel window W(Y)
        err_pix = torch.abs(pred_f - target_f)
        weight_map = None
        if self.focus_weight > 1.0:
            in_focus = (target_f >= self.focus_lo) & (target_f <= self.focus_hi)
            weight_map = 1.0 + (self.focus_weight - 1.0) * in_focus.float()
        if roi_mask is not None and self.roi_weight > 1.0:
            fg = (roi_mask.float() > 0).float()
            roi_w = 1.0 + (self.roi_weight - 1.0) * fg
            weight_map = roi_w if weight_map is None else (weight_map * roi_w)

        if weight_map is not None:
            loss_pix = (err_pix * weight_map).sum() / weight_map.sum().clamp_min(self.eps)
        else:
            loss_pix = err_pix.mean()
        total = self.lambda_pix * loss_pix

        delta_pred = pred_f - ncct_f
        delta_gt = target_f - ncct_f
        gt_enh = torch.abs(delta_gt)

        # 2. Enhancement-weighted Contrast Difference Loss (L_Delta_HU)
        if self.lambda_delta_hu > 0.0:
            w_enh_delta = gt_enh / (gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps)
            loss_delta_hu = (w_enh_delta * torch.abs(delta_pred - delta_gt)).sum() / w_enh_delta.sum().clamp_min(
                self.eps
            )
            total = total + self.lambda_delta_hu * loss_delta_hu
        else:
            loss_delta_hu = pred_f.new_zeros(())

        # 3. 3D Sobel Edge-Weighted L1 Loss for sharp anatomical boundaries
        if self.edge_loss is not None:
            loss_edge = self.edge_loss(pred_f, target_f)
            total = total + self.lambda_edge * loss_edge
        else:
            loss_edge = pred_f.new_zeros(())

        # 4. Threshold-free data-driven sparsity on static (non-enhancing) regions + non-negative prior
        if self.lambda_sparse > 0.0:
            scale = gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps
            static_w = torch.exp(-gt_enh / scale)
            loss_sparse = (static_w * torch.abs(delta_pred)).mean() + F.relu(-delta_pred).mean()
            total = total + self.lambda_sparse * loss_sparse
        else:
            loss_sparse = pred_f.new_zeros(())

        # 5. Scale-invariant relative phase separation on GT-enhancing structures
        if self.lambda_sep > 0.0 and pred_alt is not None:
            delta_alt = pred_alt.float() - ncct_f
            w_enh = gt_enh / (gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps)

            num = (w_enh * torch.abs(delta_pred - delta_alt)).sum(dim=(1, 2, 3, 4))
            den = (
                (w_enh * torch.abs(delta_pred)).sum(dim=(1, 2, 3, 4))
                + (w_enh * torch.abs(delta_alt)).sum(dim=(1, 2, 3, 4))
                + self.eps
            )
            rel_div = num / den
            loss_sep = F.relu(self.sep_margin - rel_div).mean()
            total = total + self.lambda_sep * loss_sep
        else:
            loss_sep = pred_f.new_zeros(())

        # 6. Adversarial PatchGAN loss
        if use_adv and self.lambda_adv > 0.0 and disc_pred_fake is not None:
            loss_adv = self.gan_loss(disc_pred_fake, target_is_real=True)
            total = total + self.lambda_adv * loss_adv
        else:
            loss_adv = pred_f.new_zeros(())

        stats = {
            "g_total": float(total.detach().item()),
            "g_pix": float(loss_pix.detach().item()),
            "g_delta_hu": float(loss_delta_hu.detach().item()),
            "g_edge": float(loss_edge.detach().item()),
            "g_sparse": float(loss_sparse.detach().item()),
            "g_sep": float(loss_sep.detach().item()),
            "g_adv": float(loss_adv.detach().item()),
        }
        return total, stats
