"""NAFNet-Based Neural Architectures for Narrowband Deconvolution, Denoising & Star Removal.

All three models are pure PyTorch `nn.Module` implementations designed for:
  1. High-speed FP16 CUDA mixed-precision tiled inference (`H, W` multiples of 16)
  2. 100% static & dynamic ONNX export compatibility (`.mean(dim=(2, 3), keepdim=True)`
     in Simplified Channel Attention instead of `AdaptiveAvgPool2d`; `PixelShuffle(2)`
     upsampling; pure tensor `LayerNorm2d`)
  3. Physics-guided conditioning channels (`PSFField`, `sigma_map`, `snr_gate`,
     `filter_code`, and `macro_bg_lowpass_64px`).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise 2D Layer Normalization safe for FP16 autocast and ONNX export."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        mu = x_f32.mean(dim=1, keepdim=True)
        var = (x_f32 - mu).pow(2).mean(dim=1, keepdim=True)
        y = (x_f32 - mu) * torch.rsqrt(var + self.eps)
        return y.to(orig_dtype) * self.weight + self.bias


class SimpleGate(nn.Module):
    """Activation-free multiplicative channel gating (`x1 * x2`)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimplifiedChannelAttention(nn.Module):
    """ONNX-safe global channel attention using `mean(dim=(2, 3), keepdim=True)`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3), keepdim=True)
        return x * self.proj(pooled)


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Stochastic Depth (DropPath) per-sample residual regularizer (zero params, ONNX/eval no-op)."""
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    return x.div(keep_prob) * mask


class NAFBlock(nn.Module):
    """Nonlinear Activation Free Block with depthwise 3x3 conv, SimpleGate, SCA, and optional DropPath."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        dilation: int = 1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.drop_path = float(drop_path)
        dw_ch = channels * dw_expand
        ffn_ch = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_ch,
            dw_ch,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=dw_ch,
            bias=True,
        )
        self.sg1 = SimpleGate()
        self.sca = SimplifiedChannelAttention(dw_ch // 2)
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, bias=True)

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.sg2 = SimpleGate()
        self.ffn2 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)

        # Initialized to 0.2 so identity skip dominates initially while first-step gradients flow
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg1(y)
        y = self.sca(y)
        y = self.conv3(y)
        x = x + _drop_path(y * self.beta, self.drop_path, self.training)

        z = self.norm2(x)
        z = self.ffn1(z)
        z = self.sg2(z)
        z = self.ffn2(z)
        return x + _drop_path(z * self.gamma, self.drop_path, self.training)


class MultiScaleDilatedContextBlock(nn.Module):
    """Parallel dilated depthwise context fusion (`dilation = 1, 2, 4, 8`) for giant OIII star halos."""

    def __init__(self, channels: int, dilations: Tuple[int, ...] = (1, 2, 4, 8)) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        branch_ch = max(channels // 2, 16)
        self.in_proj = nn.Conv2d(channels, branch_ch, kernel_size=1, bias=True)
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    branch_ch,
                    branch_ch,
                    kernel_size=3,
                    padding=d,
                    dilation=d,
                    groups=branch_ch,
                    bias=True,
                )
                for d in dilations
            ]
        )
        fused_ch = branch_ch * len(dilations)
        self.fuse = nn.Conv2d(fused_ch, channels * 2, kernel_size=1, bias=True)
        self.sg = SimpleGate()
        self.sca = SimplifiedChannelAttention(channels)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.in_proj(self.norm(x))
        multi = torch.cat([branch(feat) for branch in self.branches], dim=1)
        y = self.sg(self.fuse(multi))
        y = self.sca(y)
        y = self.out_proj(y)
        return x + y * self.scale


class _NAFBackbone(nn.Module):
    """4-stage encoder-decoder NAFNet backbone with PixelShuffle(2) upsampling."""

    def __init__(
        self,
        in_ch: int,
        width: int,
        enc_blks: Sequence[int] = (2, 3, 4, 6),
        mid_blks: int = 4,
        dec_blks: Sequence[int] = (2, 2, 2, 2),
        dilated_bottleneck: bool = False,
    ) -> None:
        super().__init__()
        if len(enc_blks) != len(dec_blks):
            raise ValueError("enc_blks and dec_blks must have the same number of stages")

        self.intro = nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=True)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        ch = width
        for n_blk in enc_blks:
            self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(int(n_blk))]))
            self.downs.append(nn.Conv2d(ch, ch * 2, kernel_size=2, stride=2, bias=True))
            ch *= 2

        mid_layers: list[nn.Module] = []
        if dilated_bottleneck:
            mid_layers.append(MultiScaleDilatedContextBlock(ch, dilations=(1, 2, 4, 8)))
        for idx in range(int(mid_blks)):
            mid_layers.append(NAFBlock(ch))
            if dilated_bottleneck and idx == (int(mid_blks) // 2 - 1):
                mid_layers.append(MultiScaleDilatedContextBlock(ch, dilations=(1, 2, 4, 8)))
        self.middle_blks = nn.Sequential(*mid_layers)

        for n_blk in dec_blks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            ch //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(int(n_blk))]))

        self.out_width = ch

    def set_drop_path_rate(self, max_rate: float) -> None:
        """Assign depth-scaled Stochastic Depth rate `[0 .. max_rate]` across all NAFBlocks."""
        blks = [m for m in self.modules() if isinstance(m, NAFBlock)]
        n = len(blks)
        for i, b in enumerate(blks):
            b.drop_path = float(max_rate) * (i / max(n - 1, 1))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.intro(x)
        skips: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            feat = enc(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.middle_blks(feat)

        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            feat = up(feat)
            feat = feat + skip
            feat = dec(feat)
        return feat


class BlurXNet(nn.Module):
    """Spatially-Varying PSF-Conditioned Narrowband Neural Deconvolution Network.

    Inputs `[B, 7, H, W]`:
      `[stretched_img, norm_fwhm_maj, norm_fwhm_min, cos2theta, sin2theta, norm_target_fwhm, halo_adj]`
    Returns `[B, 1, H, W]` sharpened stretched plane in `[0, 1]`.
    """

    def __init__(
        self,
        in_ch: int = 7,
        out_ch: int = 1,
        width: int = 32,
        enc_blks: Sequence[int] = (2, 3, 4, 6),
        mid_blks: int = 4,
        dec_blks: Sequence[int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.width = int(width)
        self.backbone = _NAFBackbone(
            in_ch=self.in_ch,
            width=self.width,
            enc_blks=enc_blks,
            mid_blks=mid_blks,
            dec_blks=dec_blks,
            dilated_bottleneck=False,
        )
        self.ending = nn.Conv2d(self.width, self.out_ch, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.ending.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ending.bias)

    def set_drop_path_rate(self, max_rate: float) -> None:
        self.backbone.set_drop_path_rate(max_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        delta = self.ending(feat)
        return torch.clamp(x[:, 0 : self.out_ch] + delta, 0.0, 1.0)


class NoiseXNet(nn.Module):
    """Sony IMX492 CMOS Physics-Conditioned Narrowband Neural Denoising Network.

    Inputs `[B, 4, H, W]`:
      `[stretched_img, sigma_map_stretched, snr_gate, filter_code_map]`
    Returns `[B, 1, H, W]` denoised stretched plane in `[0, 1]`.
    """

    def __init__(
        self,
        in_ch: int = 4,
        out_ch: int = 1,
        width: int = 40,
        enc_blks: Sequence[int] = (2, 3, 4, 6),
        mid_blks: int = 4,
        dec_blks: Sequence[int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.width = int(width)
        self.backbone = _NAFBackbone(
            in_ch=self.in_ch,
            width=self.width,
            enc_blks=enc_blks,
            mid_blks=mid_blks,
            dec_blks=dec_blks,
            dilated_bottleneck=False,
        )
        self.ending = nn.Conv2d(self.width, self.out_ch, kernel_size=3, padding=1, bias=True)
        nn.init.normal_(self.ending.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ending.bias)

    def set_drop_path_rate(self, max_rate: float) -> None:
        self.backbone.set_drop_path_rate(max_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        delta = self.ending(feat)
        return torch.clamp(x[:, 0 : self.out_ch] + delta, 0.0, 1.0)


class StarXNet(nn.Module):
    """Multi-Scale Dilated Narrowband Star & OIII Halo Extraction Network.

    Inputs `[B, 2, H, W]`:
      `[stretched_img, macro_bg_lowpass_64px]`
    Dual-head strictly non-negative stellar flux decomposition:
      `star_layer = F.softplus(raw_star) * torch.sigmoid(star_gate)`
    Returns `[B, 1, H, W]` starless stretched plane `clamp(x[:, 0:1] - star_layer, 0, 1)`.
    """

    def __init__(
        self,
        in_ch: int = 2,
        out_ch: int = 1,
        width: int = 36,
        enc_blks: Sequence[int] = (2, 3, 4, 6),
        mid_blks: int = 4,
        dec_blks: Sequence[int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.width = int(width)
        self.backbone = _NAFBackbone(
            in_ch=self.in_ch,
            width=self.width,
            enc_blks=enc_blks,
            mid_blks=mid_blks,
            dec_blks=dec_blks,
            dilated_bottleneck=True,
        )
        # Dual head: [raw_star, star_gate]
        self.star_head = nn.Conv2d(
            self.width,
            self.out_ch * 2,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        nn.init.normal_(self.star_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.star_head.bias)

    def _raw_delta(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        head = self.star_head(feat)
        raw_delta, gate = head.chunk(2, dim=1)
        return raw_delta * (1.0 + torch.tanh(gate))

    def predict_star_layer(self, x: torch.Tensor) -> torch.Tensor:
        """Predict strictly non-negative stellar + halo flux layer `[B, out_ch, H, W]`."""
        neg_d = -self._raw_delta(x)
        clamped = torch.clamp(neg_d, 0.0, 1.0)
        if self.training:
            return neg_d + (clamped - neg_d).detach()
        return clamped

    def set_drop_path_rate(self, max_rate: float) -> None:
        self.backbone.set_drop_path_rate(max_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        star_layer = self.predict_star_layer(x)
        return torch.clamp(x[:, 0 : self.out_ch] - star_layer, 0.0, 1.0)


class PyramidHaloContextBlock(nn.Module):
    """Full-Tile (`512x512`) Pyramid Receptive-Field Module for Giant & Eccentric Filter Ghost Halos.

    Combines 4 spatial context scales at the 1/16 bottleneck (`32x32` on `512x512` tiles):
      1. Multi-rate dilated depthwise context (`dilation = 1, 2, 4, 8`)
      2. Meso-halo `2x` pooled branch (`1/32` resolution, two `3x3` convs -> ~260px context)
      3. Macro-ghost `4x` pooled branch (`1/64` resolution, dilated `3x3` convs -> full 512px context!)
      4. Global illumination context (`mean(dim=(2, 3), keepdim=True)`)
    100% ONNX opset-17, CUDA FP16, and Apple Silicon MPS compatible for any `H, W` multiple of 16.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        b_ch = max(channels // 4, 32)

        self.local_dilated = MultiScaleDilatedContextBlock(channels, dilations=(1, 2, 4, 8))
        self.proj_local = nn.Conv2d(channels, b_ch, kernel_size=1, bias=True)

        self.meso_branch = nn.Sequential(
            nn.Conv2d(channels, b_ch, kernel_size=1, bias=True),
            nn.Conv2d(b_ch, b_ch, kernel_size=3, padding=1, groups=b_ch, bias=True),
            nn.GELU(),
            nn.Conv2d(b_ch, b_ch, kernel_size=3, padding=1, bias=True),
        )
        self.macro_branch = nn.Sequential(
            nn.Conv2d(channels, b_ch, kernel_size=1, bias=True),
            nn.Conv2d(b_ch, b_ch, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(b_ch, b_ch, kernel_size=3, padding=2, dilation=2, bias=True),
        )
        self.global_branch = nn.Conv2d(channels, b_ch, kernel_size=1, bias=True)

        self.fuse = nn.Conv2d(b_ch * 4, channels * 2, kernel_size=1, bias=True)
        self.sg = SimpleGate()
        self.sca = SimplifiedChannelAttention(channels)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        h16, w16 = xn.shape[-2], xn.shape[-1]

        f_loc = self.proj_local(self.local_dilated(xn))

        p2 = F.avg_pool2d(xn, kernel_size=2, stride=2, ceil_mode=True)
        f_meso = F.interpolate(self.meso_branch(p2), size=(h16, w16), mode="bilinear", align_corners=False)

        p4 = F.avg_pool2d(xn, kernel_size=4, stride=4, ceil_mode=True)
        f_macro = F.interpolate(self.macro_branch(p4), size=(h16, w16), mode="bilinear", align_corners=False)

        f_glob = self.global_branch(xn.mean(dim=(2, 3), keepdim=True)).expand(-1, -1, h16, w16)

        cat = torch.cat([f_loc, f_meso, f_macro, f_glob], dim=1)
        y = self.sg(self.fuse(cat))
        y = self.sca(y)
        y = self.out_proj(y)
        return x + y * self.scale


class StarXNetV2(nn.Module):
    """StarNetV2-Inspired Full-Context 6-Channel Physics-Conditioned Star & Ghost-Halo Removal Network.

    Inputs `[B, 4, H, W]`:
      - `ch 0`: `stretched_img` (`[0, 1]` Auto-STF)
      - `ch 1`: `macro_bg_lowpass_64px` (`64px` background illumination context)
      - `ch 2`: `local_shelf_contrast` (normalized high-pass exposing MTF-compressed stars on bright Ha shelves)
      - `ch 3`: `channel_code` (`R=0.18, G=0.08, B=0.32, Ha=0.25, OIII=0.50, SII=0.75, L/Universal=0.00`)

    Features:
      - Tile-invariant `LayerNorm2d` + `PixelShuffle(2)` (eliminates StarNet's BatchNorm tile square seams
        and `4x4 ConvTranspose2d` checkerboard micro-grid!).
      - Dual `PyramidHaloContextBlock` bottleneck providing full `512x512` tile receptive field to cleanly
        separate `60-320px` saturated star aureoles, eccentric dielectric filter ghost disks, and `4/6`-vane
        diffraction spikes without destructive post-processing cookie-cutter masks.
      - Strictly non-negative stellar + halo flux prediction guaranteeing `0 <= starless <= input`.
    """

    def __init__(
        self,
        in_ch: int = 4,
        out_ch: int = 1,
        width: int = 32,
        enc_blks: Sequence[int] = (2, 3, 4, 5),
        mid_blks: int = 4,
        dec_blks: Sequence[int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.width = int(width)
        self.backbone = _NAFBackbone(
            in_ch=self.in_ch,
            width=self.width,
            enc_blks=enc_blks,
            mid_blks=mid_blks,
            dec_blks=dec_blks,
            dilated_bottleneck=True,
        )
        bneck_ch = self.width * (2 ** len(enc_blks))
        # Augment bottleneck with full-512px pyramid halo context blocks before & after middle NAFBlocks
        self.backbone.middle_blks = nn.Sequential(
            PyramidHaloContextBlock(bneck_ch),
            self.backbone.middle_blks,
            PyramidHaloContextBlock(bneck_ch),
        )
        self.star_head = nn.Conv2d(
            self.width,
            self.out_ch * 2,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        nn.init.normal_(self.star_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.star_head.bias)

    def _raw_delta(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        head = self.star_head(feat)
        raw_delta, gate = head.chunk(2, dim=1)
        return raw_delta * (1.0 + torch.tanh(gate))

    def predict_star_layer(self, x: torch.Tensor) -> torch.Tensor:
        """Predict strictly non-negative stellar + halo flux layer `[B, out_ch, H, W]`."""
        neg_d = -self._raw_delta(x)
        clamped = torch.clamp(neg_d, 0.0, 1.0)
        if self.training:
            return neg_d + (clamped - neg_d).detach()
        return clamped

    def set_drop_path_rate(self, max_rate: float) -> None:
        self.backbone.set_drop_path_rate(max_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        star_layer = self.predict_star_layer(x)
        return torch.clamp(x[:, 0 : self.out_ch] - star_layer, 0.0, 1.0)


class StarXRGBNet(nn.Module):
    """3-Channel Polychromatic RGB Star-Removal Backbone (`512x512` tiles, reflection-nebula preserving).

    Processes `(R, G, B)` jointly so broadband silver-blue reflection nebulae (`NGC 2023`, `IC 435`,
    `M45`, `M78`, `IFN`) are cleanly distinguished from polychromatic stars via joint `B-V` & spatial
    context, using per-sample spatial normalization `dim=(2, 3)` for bit-exact batched GPU tiling.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        enc_out = (64, 128, 256, 512, 512, 512, 512, 512)
        self.enc_convs = nn.ModuleList()
        self.enc_gammas = nn.ParameterList()
        self.enc_betas = nn.ParameterList()

        c_prev = self.in_channels
        for idx, c_out in enumerate(enc_out):
            self.enc_convs.append(nn.Conv2d(c_prev, c_out, kernel_size=4, stride=2, padding=0, bias=True))
            if idx >= 1:
                self.enc_gammas.append(nn.Parameter(torch.ones(c_out)))
                self.enc_betas.append(nn.Parameter(torch.zeros(c_out)))
            c_prev = c_out

        dec_specs = (
            (512, 512),
            (1024, 512),
            (1024, 512),
            (1024, 512),
            (1024, 256),
            (512, 128),
            (256, 64),
            (128, self.in_channels),
        )
        self.dec_deconvs = nn.ModuleList()
        self.dec_gammas = nn.ParameterList()
        self.dec_betas = nn.ParameterList()
        for idx, (c_in, c_out) in enumerate(dec_specs):
            self.dec_deconvs.append(nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=0, bias=True))
            if idx < 7:
                self.dec_gammas.append(nn.Parameter(torch.ones(c_out)))
                self.dec_betas.append(nn.Parameter(torch.zeros(c_out)))

    @staticmethod
    def _inst_batch_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        mean = xf.mean(dim=(2, 3), keepdim=True)
        var = ((xf - mean) ** 2).mean(dim=(2, 3), keepdim=True)
        normed = (xf - mean) * torch.rsqrt(var + eps)
        out = normed * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
        return out.to(orig_dtype)

    @staticmethod
    def _conv_s2_same(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        return conv(F.pad(x, (1, 2, 1, 2)))

    @staticmethod
    def _deconv_s2_same(deconv: nn.ConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
        return deconv(x)[:, :, 1:-1, 1:-1]

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        x_m11 = x_01 * 2.0 - 1.0
        layers = [self._conv_s2_same(self.enc_convs[0], x_m11)]
        for i in range(1, 8):
            cv = self._conv_s2_same(self.enc_convs[i], F.leaky_relu(layers[-1], negative_slope=0.2))
            layers.append(self._inst_batch_norm(cv, self.enc_gammas[i - 1], self.enc_betas[i - 1]))

        d0 = self._deconv_s2_same(self.dec_deconvs[0], F.relu(layers[-1]))
        layers.append(self._inst_batch_norm(d0, self.dec_gammas[0], self.dec_betas[0]))

        for idx, sk_i in enumerate((6, 5, 4, 3, 2, 1), start=1):
            cat = torch.cat([layers[-1], layers[sk_i]], dim=1)
            dv = self._deconv_s2_same(self.dec_deconvs[idx], F.relu(cat))
            layers.append(self._inst_batch_norm(dv, self.dec_gammas[idx], self.dec_betas[idx]))

        cat_last = torch.cat([layers[-1], layers[0]], dim=1)
        star_rect = F.relu(self._deconv_s2_same(self.dec_deconvs[7], F.relu(cat_last)))
        y_m11 = x_m11 - star_rect
        y_01 = torch.clamp((y_m11 + 1.0) * 0.5, 0.0, 1.0)
        return torch.minimum(y_01, x_01)
