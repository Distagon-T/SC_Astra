# -*- coding: utf-8 -*-
"""
Pure-PyTorch CUDA Loader & Runner for Official Open-Source StarNet (Nikita Misiura, `nekitmm/starnet`).

Loads official Keras/TF2 HDF5 weights (`weights_G_Greyscale.h5`, `weights_G_RGB.h5`,
`weights_D_Greyscale.h5`, `weights_D_RGB.h5`) directly via `h5py` into PyTorch without
requiring TensorFlow, enabling:
  1. Bit-exact open-source StarNet GPU baseline benchmarking on linear/stretched FITS (`512x512` tiles).
  2. Multi-scale 8-layer Astronomical Perceptual Feature-Matching Loss (`p1..p8`) using
     StarNet's pre-trained deep-sky starless discriminator `D`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _numeric_sort_key(name: str) -> int:
    m = re.search(r"_(\d+)$", name)
    return int(m.group(1)) if m else -1


def _tf_batch_norm_training_true(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Exact replica of Keras `BatchNormalization()(x, training=True)` (per-batch spatial mean/var, eps=1e-3)."""
    orig_dtype = x.dtype
    xf = x.float()
    mean = xf.mean(dim=(0, 2, 3), keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
    normed = (xf - mean) * torch.rsqrt(var + eps)
    out = normed * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
    return out.to(orig_dtype)


class OpenSourceStarNetGenerator(nn.Module):
    """Exact PyTorch implementation of `nekitmm/starnet` 16-layer `512x512` U-Net Generator."""

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        enc_out = [64, 128, 256, 512, 512, 512, 512, 512]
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

        dec_specs = [
            (512, 512),
            (1024, 512),
            (1024, 512),
            (1024, 512),
            (1024, 256),
            (512, 128),
            (256, 64),
            (128, self.in_channels),
        ]
        self.dec_deconvs = nn.ModuleList()
        self.dec_gammas = nn.ParameterList()
        self.dec_betas = nn.ParameterList()
        for idx, (c_in, c_out) in enumerate(dec_specs):
            self.dec_deconvs.append(
                nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=0, bias=True)
            )
            if idx < 7:
                self.dec_gammas.append(nn.Parameter(torch.ones(c_out)))
                self.dec_betas.append(nn.Parameter(torch.zeros(c_out)))

    def load_tf2_h5(self, h5_path: str | Path) -> None:
        with h5py.File(str(h5_path), "r") as f:
            convs = sorted(
                [k for k in f.keys() if (k == "conv2d" or k.startswith("conv2d_")) and not k.startswith("conv2d_transpose")],
                key=_numeric_sort_key,
            )
            deconvs = sorted(
                [k for k in f.keys() if k == "conv2d_transpose" or k.startswith("conv2d_transpose_")],
                key=_numeric_sort_key,
            )
            bns = sorted(
                [k for k in f.keys() if k == "batch_normalization" or k.startswith("batch_normalization_")],
                key=_numeric_sort_key,
            )

            assert len(convs) == 8, f"Expected 8 encoder convs, found {len(convs)}"
            assert len(deconvs) == 8, f"Expected 8 decoder deconvs, found {len(deconvs)}"
            assert len(bns) == 14, f"Expected 14 batch norms, found {len(bns)}"

            with torch.no_grad():
                for i, ck in enumerate(convs):
                    grp = f[f"{ck}/{ck}"]
                    # TF Conv2D kernel: (H, W, C_in, C_out) -> PyTorch: (C_out, C_in, H, W)
                    w = np.asarray(grp["kernel:0"], dtype=np.float32).transpose(3, 2, 0, 1)
                    b = np.asarray(grp["bias:0"], dtype=np.float32)
                    self.enc_convs[i].weight.copy_(torch.from_numpy(w))
                    self.enc_convs[i].bias.copy_(torch.from_numpy(b))

                for i in range(7):
                    bk = bns[i]
                    grp = f[f"{bk}/{bk}"]
                    self.enc_gammas[i].copy_(torch.from_numpy(np.asarray(grp["gamma:0"], dtype=np.float32)))
                    self.enc_betas[i].copy_(torch.from_numpy(np.asarray(grp["beta:0"], dtype=np.float32)))

                for i, dk in enumerate(deconvs):
                    grp = f[f"{dk}/{dk}"]
                    # TF Conv2DTranspose kernel: (H, W, C_out, C_in) -> PyTorch ConvTranspose2d: (C_in, C_out, H, W)
                    # Note: TF Conv2DTranspose flips spatial kernel internally identically to PyTorch ConvTranspose2d!
                    w = np.asarray(grp["kernel:0"], dtype=np.float32).transpose(3, 2, 0, 1)
                    b = np.asarray(grp["bias:0"], dtype=np.float32)
                    self.dec_deconvs[i].weight.copy_(torch.from_numpy(w))
                    self.dec_deconvs[i].bias.copy_(torch.from_numpy(b))

                for i in range(7):
                    bk = bns[7 + i]
                    grp = f[f"{bk}/{bk}"]
                    self.dec_gammas[i].copy_(torch.from_numpy(np.asarray(grp["gamma:0"], dtype=np.float32)))
                    self.dec_betas[i].copy_(torch.from_numpy(np.asarray(grp["beta:0"], dtype=np.float32)))

    @staticmethod
    def _tf_conv_s2_same(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        # TF SAME padding for k=4, s=2 on even H,W pads (top=1, bottom=2, left=1, right=2)
        return conv(F.pad(x, (1, 2, 1, 2)))

    @staticmethod
    def _tf_deconv_s2_same(deconv: nn.ConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
        # Full ConvTranspose2d(padding=0, k=4, s=2) outputs 2*H + 2; TF SAME crops [1:-1] or [:-2]?
        # Wait: TF conv2d_transpose is exact adjoint of TF conv2d SAME (pad top=1,bottom=2,left=1,right=2),
        # so its slice is [:, :, 1:-1, 1:-1]? Wait: adjoint of pad(1, 2) removes 1 from top/left and 2 from bottom/right?
        # No: full output length = (H - 1)*2 + 4 = 2H + 2. Dropping (1 from start, 1 from end) gives 2H!
        # Let's check exact adjoint: forward y[i] = sum_k w[k] * x_pad[2*i + k], where x_pad[u] = x[u - 1].
        # So y[i] = sum_k w[k] * x[2*i + k - 1], which IS ConvTranspose2d(padding=1) -> full[:, :, 1:-1, 1:-1]!
        y = deconv(x)
        return y[:, :, 1:-1, 1:-1]

    def forward_m11(self, x_m11: torch.Tensor) -> torch.Tensor:
        """Forward pass on `[-1, 1]` normalized `(B, C, 512, 512)` tensor."""
        layers: List[torch.Tensor] = []
        c0 = self._tf_conv_s2_same(self.enc_convs[0], x_m11)
        layers.append(c0)

        for i in range(1, 8):
            act = F.leaky_relu(layers[-1], negative_slope=0.2)
            cv = self._tf_conv_s2_same(self.enc_convs[i], act)
            bn = _tf_batch_norm_training_true(cv, self.enc_gammas[i - 1], self.enc_betas[i - 1])
            layers.append(bn)

        # Decoder layer 8 (no skip input)
        d0 = self._tf_deconv_s2_same(self.dec_deconvs[0], F.relu(layers[-1]))
        layers.append(_tf_batch_norm_training_true(d0, self.dec_gammas[0], self.dec_betas[0]))

        # Decoder layers 9..14 (concat with encoder layers 6..1)
        skip_indices = [6, 5, 4, 3, 2, 1]
        for idx, sk_i in enumerate(skip_indices, start=1):
            cat = torch.cat([layers[-1], layers[sk_i]], dim=1)
            dv = self._tf_deconv_s2_same(self.dec_deconvs[idx], F.relu(cat))
            layers.append(_tf_batch_norm_training_true(dv, self.dec_gammas[idx], self.dec_betas[idx]))

        # Final layer 15 (concat with encoder layer 0)
        cat_last = torch.cat([layers[-1], layers[0]], dim=1)
        d_last = self._tf_deconv_s2_same(self.dec_deconvs[7], F.relu(cat_last))
        star_rect = F.relu(d_last)
        return x_m11 - star_rect

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        """Forward pass on `[0, 1]` normalized `(B, C, 512, 512)` tensor."""
        x_m11 = x_01 * 2.0 - 1.0
        y_m11 = self.forward_m11(x_m11)
        return torch.clamp((y_m11 + 1.0) * 0.5, 0.0, 1.0)


class OpenSourceStarNetDiscriminator(nn.Module):
    """Exact PyTorch implementation of `nekitmm/starnet` 8-scale Perceptual PatchGAN Discriminator."""

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        filters = [32, 64, 64, 128, 128, 256, 256, 256, 8]
        # Stride/padding pattern from starnet_v1_TF2.py lines 497-547:
        # layer1: s=1 same, layer2: s=2 valid, layer3: s=1 same, layer4: s=2 valid,
        # layer5: s=1 same, layer6: s=2 valid, layer7: s=1 same, layer8: s=2 valid, layer9: s=2 valid
        strides = [1, 2, 1, 2, 1, 2, 1, 2, 2]
        paddings = [1, 0, 1, 0, 1, 0, 1, 0, 0]

        self.convs = nn.ModuleList()
        self.gammas = nn.ParameterList()
        self.betas = nn.ParameterList()
        c_prev = self.in_channels
        for idx, (c_out, st, pd) in enumerate(zip(filters, strides, paddings)):
            self.convs.append(nn.Conv2d(c_prev, c_out, kernel_size=3, stride=st, padding=pd, bias=True))
            if idx >= 1:
                self.gammas.append(nn.Parameter(torch.ones(c_out)))
                self.betas.append(nn.Parameter(torch.zeros(c_out)))
            c_prev = c_out
        self.head = nn.Conv2d(8, 1, kernel_size=1, bias=True)

    def load_tf2_h5(self, h5_path: str | Path) -> None:
        with h5py.File(str(h5_path), "r") as f:
            convs = sorted([k for k in f.keys() if k == "conv2d" or k.startswith("conv2d_")], key=_numeric_sort_key)
            bns = sorted([k for k in f.keys() if k == "batch_normalization" or k.startswith("batch_normalization_")], key=_numeric_sort_key)
            denses = sorted([k for k in f.keys() if k == "dense" or k.startswith("dense_")], key=_numeric_sort_key)
            assert len(convs) == 9 and len(bns) == 8 and len(denses) == 1

            with torch.no_grad():
                for i, ck in enumerate(convs):
                    grp = f[f"{ck}/{ck}"]
                    w = np.asarray(grp["kernel:0"], dtype=np.float32).transpose(3, 2, 0, 1)
                    b = np.asarray(grp["bias:0"], dtype=np.float32)
                    self.convs[i].weight.copy_(torch.from_numpy(w))
                    self.convs[i].bias.copy_(torch.from_numpy(b))
                for i, bk in enumerate(bns):
                    grp = f[f"{bk}/{bk}"]
                    self.gammas[i].copy_(torch.from_numpy(np.asarray(grp["gamma:0"], dtype=np.float32)))
                    self.betas[i].copy_(torch.from_numpy(np.asarray(grp["beta:0"], dtype=np.float32)))
                dk = denses[0]
                dgrp = f[f"{dk}/{dk}"]
                dw = np.asarray(dgrp["kernel:0"], dtype=np.float32).T.reshape(1, 8, 1, 1)
                db = np.asarray(dgrp["bias:0"], dtype=np.float32)
                self.head.weight.copy_(torch.from_numpy(dw))
                self.head.bias.copy_(torch.from_numpy(db))

    def forward_features_and_score(self, x_01: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Return 8 intermediate perceptual feature maps `[p1..p8]` and PatchGAN realism probability."""
        h = x_01 * 2.0 - 1.0
        feats: List[torch.Tensor] = []
        for idx, conv in enumerate(self.convs):
            h = conv(h)
            if idx >= 1:
                h = _tf_batch_norm_training_true(h, self.gammas[idx - 1], self.betas[idx - 1])
            h = F.leaky_relu(h, negative_slope=0.2)
            if idx < 8:
                feats.append(h)
        prob = torch.sigmoid(self.head(h))
        return feats, prob


@torch.no_grad()
def run_opensource_starnet_stretched(
    stretched_img: np.ndarray,
    weights_dir: str | Path = r"E:\myAstraAddon\.tmp\starnet_ref\weights2",
    stride: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    """Run official open-source StarNet (`window_size=512`, exact `transform()` tiling) on `[0, 1]` 2D or 3-ch CHW image."""
    wdir = Path(weights_dir)
    is_2d = stretched_img.ndim == 2
    if is_2d:
        hwc = stretched_img[:, :, None].astype(np.float32)
        in_ch = 1
        h5_file = wdir / "weights_G_Greyscale.h5"
    else:
        hwc = np.transpose(stretched_img, (1, 2, 0)).astype(np.float32)
        in_ch = 3
        h5_file = wdir / "weights_G_RGB.h5"

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    gen = OpenSourceStarNetGenerator(in_channels=in_ch)
    gen.load_tf2_h5(h5_file)
    gen.to(dev).eval()

    win = 512
    offset = (win - stride) // 2
    h, w, _ = hwc.shape
    ith = int(h / stride) + 1
    itw = int(w / stride) + 1
    dh = ith * stride - h
    dw = itw * stride - w

    image = hwc.copy()
    if dh > 0:
        image = np.concatenate((image, image[(h - dh) :, :, :]), axis=0)
    if dw > 0:
        image = np.concatenate((image, image[:, (w - dw) :, :]), axis=1)

    hp, wp, _ = image.shape
    if offset > 0:
        image = np.concatenate((image, image[(hp - offset) :, :, :]), axis=0)
        image = np.concatenate((image[:offset, :, :], image), axis=0)
        image = np.concatenate((image, image[:, (wp - offset) :, :]), axis=1)
        image = np.concatenate((image[:, :offset, :], image), axis=1)

    output = image.copy()
    #Note: official StarNet uses batch_size=1 per tile because BatchNormalization(training=True) uses single-tile stats!
    for i in range(ith):
        for j in range(itw):
            x = stride * i
            y = stride * j
            tile_np = np.transpose(image[x : x + win, y : y + win, :], (2, 0, 1))[None, ...]
            tile_t = torch.from_numpy(np.ascontiguousarray(tile_np)).to(dev)
            pred_t = gen(tile_t)[0].cpu().numpy()
            pred_hwc = np.transpose(pred_t, (1, 2, 0))
            crop = pred_hwc[offset : offset + stride, offset : offset + stride, :]
            output[x + offset : stride * (i + 1) + offset, y + offset : stride * (j + 1) + offset, :] = crop

    output = np.clip(output, 0.0, 1.0)
    end_h = -(offset + dh) if (offset + dh) > 0 else None
    end_w = -(offset + dw) if (offset + dw) > 0 else None
    cropped = output[offset:end_h, offset:end_w, :]
    if is_2d:
        return cropped[:, :, 0].astype(np.float32)
    return np.transpose(cropped, (2, 0, 1)).astype(np.float32)
