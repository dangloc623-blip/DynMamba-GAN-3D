from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss3D(nn.Module):
    """3D Adversarial loss supporting LSGAN (default, AMP-safe), Hinge, and vanilla BCEWithLogits."""

    def __init__(self, gan_mode: str = "lsgan"):
        super().__init__()
        self.gan_mode = gan_mode.lower()
        if self.gan_mode == "lsgan":
            self.loss = nn.MSELoss()
        elif self.gan_mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif self.gan_mode == "hinge":
            self.loss = None
        else:
            raise ValueError(f"Unsupported gan_mode: {gan_mode}")

    def forward(
        self,
        prediction: torch.Tensor,
        target_is_real: bool,
        for_discriminator: bool = True,
    ) -> torch.Tensor:
        pred_f32 = prediction.float()
        if self.gan_mode == "hinge":
            if for_discriminator:
                if target_is_real:
                    return F.relu(1.0 - pred_f32).mean()
                return F.relu(1.0 + pred_f32).mean()
            return -pred_f32.mean()
        target = torch.ones_like(pred_f32) if target_is_real else torch.zeros_like(pred_f32)
        return self.loss(pred_f32, target)


class GradientDifferenceLoss3D(nn.Module):
    """3D Gradient Difference Loss (GDL) along (D, H, W) to sharpen vessel/organ boundaries."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        dz = F.l1_loss(p[:, :, 1:, :, :] - p[:, :, :-1, :, :], t[:, :, 1:, :, :] - t[:, :, :-1, :, :])
        dy = F.l1_loss(p[:, :, :, 1:, :] - p[:, :, :, :-1, :], t[:, :, :, 1:, :] - t[:, :, :, :-1, :])
        dx = F.l1_loss(p[:, :, :, :, 1:] - p[:, :, :, :, :-1], t[:, :, :, :, 1:] - t[:, :, :, :, :-1])
        return (dz + dy + dx) / 3.0


class MINDLoss3D(nn.Module):
    """
    6-connected 3D Modality Independent Neighborhood Descriptor (MIND) loss.
    Enforces local anatomical/vascular structure similarity while tolerating small
    respiratory misalignments between NCCT and CECT phases.
    """

    def __init__(self, patch_size: int = 3, dilation: int = 1, eps: float = 1e-4):
        super().__init__()
        self.patch_size = int(patch_size)
        self.dilation = int(dilation)
        self.eps = float(eps)

    def _compute_mind(self, x: torch.Tensor) -> torch.Tensor:
        d = self.dilation
        pad = self.patch_size // 2
        x_pad = F.pad(x, (d, d, d, d, d, d), mode="replicate")
        center = x_pad[:, :, d:-d, d:-d, d:-d]

        offsets = [
            x_pad[:, :, 2 * d :, d:-d, d:-d],
            x_pad[:, :, : -2 * d, d:-d, d:-d],
            x_pad[:, :, d:-d, 2 * d :, d:-d],
            x_pad[:, :, d:-d, : -2 * d, d:-d],
            x_pad[:, :, d:-d, d:-d, 2 * d :],
            x_pad[:, :, d:-d, d:-d, : -2 * d],
        ]
        # Stack 6-connected squared differences: (B, 6, D, H, W)
        sq_diffs = torch.cat([(center - nb).pow(2) for nb in offsets], dim=1)
        if self.patch_size > 1:
            dp = F.avg_pool3d(sq_diffs, kernel_size=self.patch_size, stride=1, padding=pad)
        else:
            dp = sq_diffs

        dp = dp - dp.amin(dim=1, keepdim=True)
        var = dp.mean(dim=1, keepdim=True).clamp(min=self.eps)
        return torch.exp(-dp / var)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mind_p = self._compute_mind(pred.float())
        mind_t = self._compute_mind(target.float())
        return F.l1_loss(mind_p, mind_t)


class PhaseAwareLoss(nn.Module):
    """
    Composite Generator objective for Single-Phase Baselines & Unified Phase-Conditioned 3D DynMamba-GAN:
        L_G = lambda_adv * L_adv + lambda_pix * L_L1_weighted
              + lambda_sparse * L_sparse + lambda_sep * L_sep
              + lambda_gdl * L_GDL3D + lambda_mind * L_MIND3D
    - L_L1_weighted: optional soft-tissue/vessel HU-windowed weighting (e.g. [-100, 300] HU) + optional ROI weighting.
    - L_sparse: data-driven static-region sparsity plus non-negative enhancement penalty.
    - L_sep: dimensionless, scale-invariant relative phase divergence on GT-enhancing regions.
    - L_GDL3D: 3D gradient difference loss along (D, H, W) for sharp vessel edges & Z-axis continuity.
    - L_MIND3D: 3D MIND structural loss tolerant to small respiratory misalignments.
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
        focus_hu_window: Tuple[float, float] = (-100.0, 300.0),
        lambda_gdl: float = 0.0,
        lambda_mind: float = 0.0,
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
        self.lambda_gdl = float(lambda_gdl)
        self.lambda_mind = float(lambda_mind)
        self.eps = float(eps)

        hu_min, hu_max = float(hu_window[0]), float(hu_window[1])
        f_min, f_max = float(focus_hu_window[0]), float(focus_hu_window[1])
        self.focus_lo = 2.0 * (f_min - hu_min) / max(hu_max - hu_min, 1e-6) - 1.0
        self.focus_hi = 2.0 * (f_max - hu_min) / max(hu_max - hu_min, 1e-6) - 1.0

        self.gan_loss = GANLoss3D(gan_mode=gan_mode)
        self.gdl_loss = GradientDifferenceLoss3D() if self.lambda_gdl > 0.0 else None
        self.mind_loss = MINDLoss3D() if self.lambda_mind > 0.0 else None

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

        # 1. Pixel L1 reconstruction (with optional HU soft-tissue/vessel window & ROI weighting)
        err_pix = torch.abs(pred_f - target_f)
        weight_map = None
        if self.focus_weight > 1.0:
            in_focus = ((target_f >= self.focus_lo) & (target_f <= self.focus_hi)) | (
                (ncct_f >= self.focus_lo) & (ncct_f <= self.focus_hi)
            )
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

        gt_enh = torch.abs(target_f - ncct_f)

        # 2. Threshold-free data-driven sparsity on static (non-enhancing) regions + non-negative prior
        if self.lambda_sparse > 0.0:
            delta_pred = pred_f - ncct_f
            scale = gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps
            static_w = torch.exp(-gt_enh / scale)
            loss_sparse = (static_w * torch.abs(delta_pred)).mean() + F.relu(-delta_pred).mean()
            total = total + self.lambda_sparse * loss_sparse
        else:
            loss_sparse = pred_f.new_zeros(())

        # 3. Scale-invariant relative phase separation on GT-enhancing structures
        if self.lambda_sep > 0.0 and pred_alt is not None:
            delta_p = pred_f - ncct_f
            delta_alt = pred_alt.float() - ncct_f
            w_enh = gt_enh / (gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps)

            num = (w_enh * torch.abs(delta_p - delta_alt)).sum(dim=(1, 2, 3, 4))
            den = (
                (w_enh * torch.abs(delta_p)).sum(dim=(1, 2, 3, 4))
                + (w_enh * torch.abs(delta_alt)).sum(dim=(1, 2, 3, 4))
                + self.eps
            )
            rel_div = num / den
            loss_sep = F.relu(self.sep_margin - rel_div).mean()
            total = total + self.lambda_sep * loss_sep
        else:
            loss_sep = pred_f.new_zeros(())

        # 4. 3D Gradient Difference Loss (sharpens vessel boundaries & Z-axis continuity)
        if self.gdl_loss is not None:
            loss_gdl = self.gdl_loss(pred_f, target_f)
            total = total + self.lambda_gdl * loss_gdl
        else:
            loss_gdl = pred_f.new_zeros(())

        # 5. 3D MIND structural loss (misalignment-tolerant anatomy similarity)
        if self.mind_loss is not None:
            loss_mind = self.mind_loss(pred_f, target_f)
            total = total + self.lambda_mind * loss_mind
        else:
            loss_mind = pred_f.new_zeros(())

        # 6. Adversarial PatchGAN loss
        if use_adv and self.lambda_adv > 0.0 and disc_pred_fake is not None:
            loss_adv = self.gan_loss(disc_pred_fake, target_is_real=True, for_discriminator=False)
            total = total + self.lambda_adv * loss_adv
        else:
            loss_adv = pred_f.new_zeros(())

        stats = {
            "g_total": float(total.detach().item()),
            "g_pix": float(loss_pix.detach().item()),
            "g_sparse": float(loss_sparse.detach().item()),
            "g_sep": float(loss_sep.detach().item()),
            "g_gdl": float(loss_gdl.detach().item()),
            "g_mind": float(loss_mind.detach().item()),
            "g_adv": float(loss_adv.detach().item()),
        }
        return total, stats
