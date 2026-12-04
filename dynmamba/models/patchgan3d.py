import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm as _spectral_norm


class PatchGAN3D(nn.Module):
    """
    3D PatchGAN Discriminator for NCCT -> CECT synthesis.
    Supports:
    - Single-phase mode (use_phase_cond=False): 2-channel [NCCT, Y_p]
    - Unified Phase-Conditioned mode (use_phase_cond=True): 2-channel [NCCT, Y_p] + Projection Discriminator
      conditioned on phase_id in {0: AP, 1: PVP, 2: DP}.
    - Optional Spectral Normalization (use_spectral_norm=True) on Conv3d & phase projection for stable 3D GAN training.
    """

    def __init__(
        self,
        in_ch: int = 2,
        ndf: int = 32,
        n_layers: int = 3,
        use_phase_cond: bool = False,
        num_phases: int = 3,
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        self.use_phase_cond = use_phase_cond
        self.use_spectral_norm = bool(use_spectral_norm)

        def _maybe_sn(module: nn.Module) -> nn.Module:
            return _spectral_norm(module) if self.use_spectral_norm else module

        kw = 4
        padw = 1
        layers = [
            _maybe_sn(nn.Conv3d(in_ch, ndf, kernel_size=kw, stride=2, padding=padw)),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.extend([
                _maybe_sn(nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=False)),
                nn.InstanceNorm3d(ndf * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ])

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        feat_ch = ndf * nf_mult
        layers.extend([
            _maybe_sn(nn.Conv3d(ndf * nf_mult_prev, feat_ch, kernel_size=kw, stride=1, padding=padw, bias=False)),
            nn.InstanceNorm3d(feat_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        ])

        self.features = nn.Sequential(*layers)
        self.head = _maybe_sn(nn.Conv3d(feat_ch, 1, kernel_size=kw, stride=1, padding=padw))
        if self.use_phase_cond:
            emb = nn.Embedding(num_phases, feat_ch)
            if self.use_spectral_norm:
                nn.init.normal_(emb.weight, mean=0.0, std=1e-3)
                self.phase_proj = _spectral_norm(emb)
            else:
                nn.init.zeros_(emb.weight)
                self.phase_proj = emb

    def forward(
        self,
        ncct: torch.Tensor,
        cect: torch.Tensor,
        phase_id: torch.Tensor = None,
    ) -> torch.Tensor:
        x = torch.cat([ncct, cect], dim=1)
        feat = self.features(x)
        logits = self.head(feat)
        if self.use_phase_cond:
            if phase_id is None:
                phase_id = torch.zeros((x.shape[0],), dtype=torch.long, device=x.device)
            proj = self.phase_proj(phase_id.long())[:, :, None, None, None]
            # Pool spatial match to match head output spatial shape via adaptive avg pool
            proj_score = (feat * proj).sum(dim=1, keepdim=True)
            proj_score = torch.nn.functional.adaptive_avg_pool3d(proj_score, logits.shape[2:])
            logits = logits + proj_score
        return logits


def init_weights(net: nn.Module, init_type: str = "normal", init_gain: float = 0.02) -> None:
    """Initialize Conv/Linear/Norm weights cleanly for 3D GAN training (SpectralNorm-aware)."""

    def _init_func(m: nn.Module) -> None:
        classname = m.__class__.__name__
        if classname.find("Conv") != -1 or classname.find("Linear") != -1:
            weight_param = None
            if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
                weight_param = m.parametrizations.weight.original
            elif hasattr(m, "weight") and m.weight is not None:
                weight_param = m.weight

            if weight_param is not None:
                if init_type == "normal":
                    nn.init.normal_(weight_param.data, 0.0, init_gain)
                elif init_type == "xavier":
                    nn.init.xavier_normal_(weight_param.data, gain=init_gain)
                elif init_type == "kaiming":
                    nn.init.kaiming_normal_(weight_param.data, a=0, mode="fan_in")
                else:
                    raise NotImplementedError(f"Initialization method [{init_type}] is not implemented")
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find("InstanceNorm") != -1 or classname.find("BatchNorm") != -1:
            if getattr(m, "weight", None) is not None:
                nn.init.normal_(m.weight.data, 1.0, init_gain)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias.data, 0.0)

    net.apply(_init_func)
