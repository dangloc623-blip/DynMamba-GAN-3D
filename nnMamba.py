import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba as _MambaSSM
except ImportError:
    _MambaSSM = None


def norm3d(num_channels: int) -> nn.Module:
    """3D InstanceNorm with affine parameters for small-batch 3D GAN training."""
    return nn.InstanceNorm3d(num_channels, affine=True)


class _FallbackSSM3D(nn.Module):
    """Lightweight depthwise Conv1d + gated linear fallback when mamba_ssm is unavailable (CPU/smoke test)."""

    def __init__(self, d_model: int, d_conv: int = 4, expand: int = 2):
        super().__init__()
        inner = d_model * expand
        pad = d_conv // 2
        self.in_proj = nn.Linear(d_model, inner * 2, bias=False)
        self.dw_conv = nn.Conv1d(inner, inner, kernel_size=d_conv, padding=pad, groups=inner)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        x_proj, gate = self.in_proj(x).chunk(2, dim=-1)
        x_conv = self.dw_conv(x_proj.transpose(1, 2))[..., :L].transpose(1, 2)
        return self.out_proj(self.act(x_conv) * torch.sigmoid(gate))


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding."""
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution."""
    return nn.Conv3d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, mamba_layer=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm3d(planes)
        self.mamba_layer = mamba_layer
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        if self.mamba_layer is not None:
            global_att = self.mamba_layer(x)
            out = out + global_att
        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


def make_res_layer(inplanes, planes, blocks, stride=1, mamba_layer=None):
    downsample = nn.Sequential(
        conv1x1(inplanes, planes, stride),
        norm3d(planes),
    )

    layers = [BasicBlock(inplanes, planes, stride, downsample)]
    for _ in range(1, blocks):
        layers.append(BasicBlock(planes, planes, mamba_layer=mamba_layer))

    return nn.Sequential(*layers)


class MambaLayer(nn.Module):
    """
    3D Mamba SSM layer with InstanceNorm3d.
    Supports:
    - scan_mode="triplane": 6-directional bidirectional 3D scan along Axial (D,H,W),
      Coronal (H,D,W), and Sagittal (W,D,H) axes to preserve 3D continuity & prevent Z-striping.
    - scan_mode="legacy": original 4-way flattened scan for backward-compatible baselines.
    - use_dwconv=True: parallel 3D Depthwise Convolution branch to preserve high-frequency vessel details.
    """

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        allow_fallback=False,
        scan_mode: str = "legacy",
        use_dwconv: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.scan_mode = str(scan_mode).lower()
        if self.scan_mode not in ("legacy", "triplane"):
            raise ValueError(f"Unsupported scan_mode: {scan_mode}. Choose 'legacy' or 'triplane'.")
        self.nin = conv1x1(dim, dim)
        self.nin2 = conv1x1(dim, dim)
        self.norm2 = norm3d(dim)
        self.relu2 = nn.ReLU(inplace=True)
        self.norm = norm3d(dim)
        self.relu = nn.ReLU(inplace=True)

        if use_dwconv:
            self.dw_conv3d = nn.Sequential(
                nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
                norm3d(dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.dw_conv3d = None

        if _MambaSSM is not None:
            self.mamba = _MambaSSM(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.is_fallback = False
        elif allow_fallback:
            self.mamba = _FallbackSSM3D(d_model=dim, d_conv=d_conv, expand=expand)
            self.is_fallback = True
        else:
            raise ImportError(
                "mamba_ssm is not installed. Please install mamba-ssm (e.g. on Kaggle T4/Linux GPU) "
                "or pass allow_fallback=True for CPU smoke testing."
            )

    def _bi_scan(self, seq: torch.Tensor) -> torch.Tensor:
        """Bidirectional SSM scan along sequence dimension (B, L, C)."""
        y_fwd = self.mamba(seq)
        y_bwd = torch.flip(self.mamba(torch.flip(seq, dims=[1]).contiguous()), dims=[1])
        return y_fwd + y_bwd

    def forward(self, x):
        B, C = x.shape[:2]
        x = self.nin(x)
        x = self.norm(x)
        x = self.relu(x)
        act_x = x
        assert C == self.dim
        D, H, W = x.shape[2:]
        n_tokens = D * H * W

        if self.scan_mode == "triplane":
            # 1. Axial (D, H, W)
            seq_ax = x.reshape(B, C, n_tokens).transpose(1, 2).contiguous()
            out_ax = self._bi_scan(seq_ax).transpose(1, 2).reshape(B, C, D, H, W)

            # 2. Coronal (H, D, W)
            seq_cor = x.permute(0, 1, 3, 2, 4).reshape(B, C, n_tokens).transpose(1, 2).contiguous()
            out_cor = self._bi_scan(seq_cor).transpose(1, 2).reshape(B, C, H, D, W).permute(0, 1, 3, 2, 4)

            # 3. Sagittal (W, D, H)
            seq_sag = x.permute(0, 1, 4, 2, 3).reshape(B, C, n_tokens).transpose(1, 2).contiguous()
            out_sag = self._bi_scan(seq_sag).transpose(1, 2).reshape(B, C, W, D, H).permute(0, 1, 3, 4, 2)

            out = (out_ax + out_cor + out_sag) / 6.0
        else:
            x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2).contiguous()

            x_flip_l = torch.flip(x_flat, dims=[2]).contiguous()
            x_flip_c = torch.flip(x_flat, dims=[1]).contiguous()
            x_flip_lc = torch.flip(x_flat, dims=[1, 2]).contiguous()

            x_ori = self.mamba(x_flat)
            x_mamba_l = self.mamba(x_flip_l)
            x_mamba_c = self.mamba(x_flip_c)
            x_mamba_lc = self.mamba(x_flip_lc)

            x_ori_l = torch.flip(x_mamba_l, dims=[2])
            x_ori_c = torch.flip(x_mamba_c, dims=[1])
            x_ori_lc = torch.flip(x_mamba_lc, dims=[1, 2])
            x_mamba = (x_ori + x_ori_l + x_ori_c + x_ori_lc) / 4.0

            out = x_mamba.transpose(-1, -2).reshape(B, C, D, H, W)

        if self.dw_conv3d is not None:
            out = out + self.dw_conv3d(act_x)

        out = out + act_x
        out = self.nin2(out)
        out = self.norm2(out)
        out = self.relu2(out)
        return out


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, kernel_size=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=int(kernel_size / 2)),
            norm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, dilation=1),
            norm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, inp):
        return self.conv(inp)


class SingleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            norm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, inp):
        return self.conv(inp)


class Attentionlayer(nn.Module):
    def __init__(self, dim, r=16, act='relu'):
        super().__init__()
        hidden = max(4, int(dim // r))
        self.layer1 = nn.Linear(dim, hidden)
        self.layer2 = nn.Linear(hidden, dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, inp):
        att = self.sigmoid(self.layer2(self.relu(self.layer1(inp))))
        return att.unsqueeze(-1)


class PhaseFiLM3D(nn.Module):
    """Lightweight Feature-wise Linear Modulation conditioned on contrast phase embedding."""

    def __init__(self, emb_dim: int, num_channels: int):
        super().__init__()
        self.proj = nn.Linear(emb_dim, num_channels * 2)
        # Initialize near identity: (1 + 0) * feat + 0
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, phase_emb: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(phase_emb).chunk(2, dim=1)
        gamma = gamma[..., None, None, None]
        beta = beta[..., None, None, None]
        return feat * (1.0 + gamma) + beta


class DynMambaGenerator3D(nn.Module):
    """
    3D Generator for NCCT -> CECT synthesis:
    - Single-Phase baseline mode (use_phase_cond=False, out_ch=1): pure nnMamba / 3D U-Net without FiLM.
    - Unified Phase-Conditioned mode (use_phase_cond=True, out_ch=1): 1 shared network synthesizing
      AP (0), PVP (1), or DP (2) conditioned via Phase-FiLM + linear Delta-HU head.
    """

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        channels: int = 16,
        blocks: int = 2,
        residual_delta: bool = True,
        use_mamba: bool = True,
        use_phase_cond: bool = False,
        num_phases: int = 3,
        phase_emb_dim: int = 32,
        allow_fallback: bool = False,
        scan_mode: str = "legacy",
        use_mamba_dwconv: bool = False,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.channels = channels
        self.blocks = blocks
        self.residual_delta = residual_delta
        self.use_mamba = use_mamba
        self.use_phase_cond = use_phase_cond

        def _make_mamba(dim):
            if not use_mamba:
                return None
            return MambaLayer(
                dim,
                allow_fallback=allow_fallback,
                scan_mode=scan_mode,
                use_dwconv=use_mamba_dwconv,
            )

        self.in_conv = DoubleConv(in_ch, channels, stride=2, kernel_size=3)
        self.pooling = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.att1 = Attentionlayer(channels)
        self.layer1 = make_res_layer(channels, channels * 2, blocks, stride=2, mamba_layer=_make_mamba(channels * 2))

        self.att2 = Attentionlayer(channels * 2)
        self.layer2 = make_res_layer(channels * 2, channels * 4, blocks, stride=2, mamba_layer=_make_mamba(channels * 4))

        self.att3 = Attentionlayer(channels * 4)
        self.layer3 = make_res_layer(channels * 4, channels * 8, blocks, stride=2, mamba_layer=_make_mamba(channels * 8))

        self.up5 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv5 = DoubleConv(channels * 12, channels * 4)
        self.up6 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv6 = DoubleConv(channels * 6, channels * 2)
        self.up7 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv7 = DoubleConv(channels * 3, channels)
        self.up8 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)

        self.out_refine = DoubleConv(channels, channels)
        self.out_head = nn.Conv3d(channels, out_ch, kernel_size=1, bias=True)
        self.gate_head = nn.Conv3d(channels, out_ch, kernel_size=1, bias=True) if residual_delta else None
        self.reset_output_head()

        if self.use_phase_cond:
            self.phase_emb = nn.Embedding(num_phases, phase_emb_dim)
            self.film_bot = PhaseFiLM3D(phase_emb_dim, channels * 8)
            self.film_d5 = PhaseFiLM3D(phase_emb_dim, channels * 4)
            self.film_d6 = PhaseFiLM3D(phase_emb_dim, channels * 2)
            self.film_d7 = PhaseFiLM3D(phase_emb_dim, channels)

    @torch.no_grad()
    def reset_output_head(self):
        """Near-zero init so initial residual synthesis starts near NCCT identity (Y_hat ~ X)."""
        nn.init.normal_(self.out_head.weight, mean=0.0, std=1e-3)
        if self.out_head.bias is not None:
            nn.init.zeros_(self.out_head.bias)
        if self.gate_head is not None:
            nn.init.normal_(self.gate_head.weight, mean=0.0, std=1e-3)
            if self.gate_head.bias is not None:
                nn.init.zeros_(self.gate_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        phase_id: torch.Tensor = None,
        return_delta: bool = False,
    ):
        p_emb = None
        if self.use_phase_cond:
            if phase_id is None:
                phase_id = torch.zeros((x.shape[0],), dtype=torch.long, device=x.device)
            p_emb = self.phase_emb(phase_id.long())

        c1 = self.in_conv(x)
        scale_f1 = self.att1(self.pooling(c1).reshape(c1.shape[0], c1.shape[1])).reshape(c1.shape[0], c1.shape[1], 1, 1, 1)
        c2 = self.layer1(c1)
        scale_f2 = self.att2(self.pooling(c2).reshape(c2.shape[0], c2.shape[1])).reshape(c2.shape[0], c2.shape[1], 1, 1, 1)

        c3 = self.layer2(c2)
        scale_f3 = self.att3(self.pooling(c3).reshape(c3.shape[0], c3.shape[1])).reshape(c3.shape[0], c3.shape[1], 1, 1, 1)
        c4 = self.layer3(c3)
        if p_emb is not None:
            c4 = self.film_bot(c4, p_emb)

        up_5 = self.up5(c4)
        c5 = self.conv5(torch.cat([up_5, c3 * scale_f3], dim=1))
        if p_emb is not None:
            c5 = self.film_d5(c5, p_emb)

        up_6 = self.up6(c5)
        c6 = self.conv6(torch.cat([up_6, c2 * scale_f2], dim=1))
        if p_emb is not None:
            c6 = self.film_d6(c6, p_emb)

        up_7 = self.up7(c6)
        c7 = self.conv7(torch.cat([up_7, c1 * scale_f1], dim=1))
        if p_emb is not None:
            c7 = self.film_d7(c7, p_emb)

        up_8 = self.up8(c7)
        feat_out = self.out_refine(up_8)
        raw_delta = self.out_head(feat_out)

        if self.residual_delta:
            # Learned spatial enhancement gate M_p in (0, 1) without hardcoded HU thresholds
            base = x[:, :1].expand(-1, self.out_ch, -1, -1, -1).float()
            gate = torch.sigmoid(self.gate_head(feat_out).float())
            delta = gate * raw_delta.float()
            out = torch.clamp(base + delta, -1.0, 1.0).to(raw_delta.dtype)
        else:
            delta = raw_delta
            out = torch.tanh(raw_delta)

        if return_delta:
            return out, delta
        return out


class UNet3DGenerator(DynMambaGenerator3D):
    """Fair 3D U-Net Res-Backbone baseline (no Mamba, no Phase-FiLM by default)."""

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        channels: int = 16,
        blocks: int = 2,
        residual_delta: bool = True,
        use_phase_cond: bool = False,
    ):
        super().__init__(
            in_ch=in_ch,
            out_ch=out_ch,
            channels=channels,
            blocks=blocks,
            residual_delta=residual_delta,
            use_mamba=False,
            use_phase_cond=use_phase_cond,
            allow_fallback=True,
        )


class nnMambaSeg(DynMambaGenerator3D):
    """Backward-compatible alias preserving legacy signature."""

    def __init__(self, in_ch=1, channels=16, blocks=2, number_classes=1, residual_delta=True, allow_fallback=False):
        super().__init__(
            in_ch=in_ch,
            out_ch=number_classes,
            channels=channels,
            blocks=blocks,
            residual_delta=residual_delta,
            use_mamba=True,
            use_phase_cond=False,
            allow_fallback=allow_fallback,
        )
