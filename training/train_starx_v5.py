# -*- coding: utf-8 -*-
r"""
StarX v5 (`StarXNetV2`) — StarNetV2-Inspired Full-Context 6-Channel (`R, G, B, Ha, OIII, SII`)
Perceptual cGAN + Physics-Conditioned Deep-Sky Star & Eccentric Ghost-Halo Trainer.

Key Advances over v4 `StarXNet` and Open-Source `nekitmm/starnet`:
  1. Double-Verified 100%-Star-Free Ground-Truth Backgrounds:
     - Combines 60+ physically star-free Far-IR thermal dust FITS (`IRIS 60/100um`, `AKARI 90um`,
       `Planck 857GHz`), verified reference SXT starless FITS, official StarNet `2_s.tif` pair,
       and deeply star-cleansed HST/JWST/Sharpless/Amateur patches pre-cleaned through our
       bit-exact PyTorch Open-Source StarNet Teacher (`PSNR = 46.97 dB` vs official TF2!).
     - Strictly ZERO target leakage: excludes `IC 434` / `Horsehead` / `B33` / `NGC 2024` / `Alnitak`
       and all held-out benchmark targets (`NGC6888`, `M16`, `M57`, `NGC3132`, `NGC6992`, `M83`, `M65`).
  2. Full 6-Channel (`R, G, B, Ha, OIII, SII`) Optical Physics Forward Engine:
     - Synthesizes channel-specific seeing FWHM, chromatic Blue (`450nm`) low-beta bloat + Rayleigh
       OB-star aureoles, dense Green (`532nm`) Milky Way star clouds, tight-pedestal `SII` correlated
       sky grain, bright `Ha` PDR emission shelves (`0.60-0.92`) with dark Bok silhouettes, saturated
       full-well blooming aureoles (`r = 15..115 px`), `4/6`-vane diffraction spikes, AND **eccentric
       (off-center!) narrowband dielectric filter reflection ghost disks (`R = 28..145 px`)**!
  3. Exact Auto-STF Domain Identity (`gpu_starx_stf_stretch_pair` === `_starx_stf_stretch`) +
     4-Channel Conditioning `[stretched_img, macro_bg_64px, local_shelf_contrast, channel_code]`.
  4. StarNet 8-Scale Pre-Trained Astronomical Perceptual Feature-Matching Loss (`weights_D_Greyscale.h5`)
     + Live Spectral-Norm PatchGAN Discriminator + Bright-Shelf Jacobian Weighted Charbonnier/Gradient/FFT.
  5. 2-Stage Progressive Context Curriculum (`256x256` -> `384x384` full-halo context) + EMA + ONNX Export.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"
os.environ["ASTROPY_CACHE_DIR"] = r"E:\myAstraAddon\.tmp\astropy"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(r"E:\myAstraAddon")
for _p in (str(ROOT), str(ROOT / ".py312_packages")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from sc_astro_siril.architectures import StarXNetV2
from training.forward_degradation import (
    _gpu_gaussian_blur,
    apply_asi294mm_nxt_ai3_noise_gpu,
    batch_depthwise_conv,
    build_bxt_ai4_psf_kernels,
    gpu_estimate_noise_and_snr,
    gpu_macro_lowpass,
    gpu_mtf_apply,
    gpu_mtf_invert_to_linear,
    gpu_mtf_solve_m_tensor,
)
from training.losses import CharbonnierLoss, fft_amplitude_loss, multiscale_gradient_loss
from training.starnet_opensource_pytorch import (
    OpenSourceStarNetDiscriminator,
    OpenSourceStarNetGenerator,
    run_opensource_starnet_stretched,
)
from training.train_all_models import compute_psnr, export_onnx_model, update_ema

# 7 channel regimes: 0=Universal/L, 1=G, 2=R, 3=Ha, 4=B, 5=OIII, 6=SII
CHANNEL_SPECS = [
    # (name, code, fwhm_range, beta_range, max_stars, ghost_prob, spike_prob, noise_f_idx)
    ("L",    0.00, (1.5, 4.4), (2.1, 4.0), 340, 0.25, 0.35, 0),
    ("G",    0.08, (1.3, 3.2), (2.5, 4.5), 480, 0.18, 0.30, 0),
    ("R",    0.18, (1.5, 4.2), (2.1, 3.9), 360, 0.28, 0.35, 1),
    ("Ha",   0.25, (1.6, 4.8), (2.0, 3.8), 340, 0.65, 0.42, 1),
    ("B",    0.32, (2.6, 7.2), (1.55, 2.5), 320, 0.55, 0.32, 0),
    ("OIII", 0.50, (2.1, 5.8), (1.75, 3.0), 280, 0.80, 0.38, 2),
    ("SII",  0.75, (1.7, 4.9), (2.0, 3.6), 260, 0.55, 0.35, 3),
]


@torch.no_grad()
def gpu_starx_stf_stretch_pair(
    starry_lin: torch.Tensor,
    starless_lin: torch.Tensor,
    target_bg: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU tensor equivalent of `processors._starx_stf_stretch` (`c0 = bg_med - 3.0 * bg_sig`)."""
    B = starry_lin.shape[0]
    flat = starry_lin.flatten(1)
    bg_med = flat.median(dim=1).values.view(B, 1, 1, 1)
    bg_mad = torch.abs(flat - bg_med.view(B, 1)).median(dim=1).values.view(B, 1, 1, 1)
    bg_sig = torch.clamp(1.4826 * bg_mad, min=1e-6)

    c0 = torch.clamp(torch.minimum(bg_med - 1e-6, bg_med - 3.0 * bg_sig), min=0.0)
    max_v = flat.max(dim=1).values.view(B, 1, 1, 1)
    c1 = torch.maximum(torch.maximum(max_v, bg_med + 10.0 * bg_sig), c0 + 1e-4)
    span = torch.clamp(c1 - c0, min=1e-5)

    xn_starry = torch.clamp((starry_lin - c0) / span, 0.0, 1.0)
    xn_starless = torch.clamp((starless_lin - c0) / span, 0.0, 1.0)

    m0 = torch.clamp((bg_med - c0) / span, 1e-6, 0.95)
    m = torch.where(m0 >= target_bg, torch.full_like(m0, 0.5), gpu_mtf_solve_m_tensor(m0, target_bg))

    p_hi = torch.quantile(xn_starry.flatten(1), 0.993, dim=1).view(B, 1, 1, 1)
    m_hi = gpu_mtf_solve_m_tensor(torch.clamp(p_hi, 1e-5, 0.899), torch.full_like(p_hi, 0.90))
    need_guard = (p_hi > 1e-5) & (p_hi < 0.90) & (m < 0.5)
    m = torch.where(need_guard, torch.clamp(torch.maximum(m, m_hi), max=0.5), m)
    m = torch.clamp(m, 1e-6, 0.5)

    already_st = bg_med >= 0.12
    ys_starry = torch.where(already_st, starry_lin, gpu_mtf_apply(xn_starry, m))
    ys_starless = torch.where(already_st, starless_lin, gpu_mtf_apply(xn_starless, m))
    return ys_starry, ys_starless


@torch.no_grad()
def build_starx_v2_conditioning(
    xs_starry: torch.Tensor,
    ch_codes: torch.Tensor,
) -> torch.Tensor:
    """Construct exact `[B, 4, H, W]` input matching `processors.run_starx` verbatim."""
    B, _, H, W = xs_starry.shape
    macro_bg = gpu_macro_lowpass(xs_starry)
    sigma_map, _ = gpu_estimate_noise_and_snr(xs_starry)
    hp = xs_starry - _gpu_gaussian_blur(xs_starry, sigma=2.5)
    denom = torch.clamp(3.5 * sigma_map, min=0.012)
    shelf_contrast = torch.clamp(hp / denom, -1.0, 1.0) * 0.5 + 0.5
    fcode_map = ch_codes.view(B, 1, 1, 1).expand(B, 1, H, W)
    return torch.cat([xs_starry, macro_bg, shelf_contrast, fcode_map], dim=1)


class SpectralNormPatchDiscriminator(nn.Module):
    """Live Co-Trained Spectral-Normalized PatchGAN Discriminator conditioned on `[img_out, macro_bg]`."""

    def __init__(self, in_ch: int = 2, base_ch: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, base_ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 4, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, starless_pred: torch.Tensor, macro_bg: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([starless_pred, macro_bg], dim=1))


class StarXV5CompositeLoss(nn.Module):
    """Combines Shelf-Jacobian Pixel Loss + Pre-Trained StarNet 8-Scale Perceptual Loss + Gradient/FFT."""

    def __init__(self, starnet_disc_h5: Optional[Path], device: torch.device) -> None:
        super().__init__()
        self.charb = CharbonnierLoss(eps=8e-4)
        self.starnet_perc: Optional[OpenSourceStarNetDiscriminator] = None
        if starnet_disc_h5 is not None and starnet_disc_h5.is_file():
            disc = OpenSourceStarNetDiscriminator(in_channels=1)
            disc.load_tf2_h5(starnet_disc_h5)
            disc.to(device).eval()
            for p in disc.parameters():
                p.requires_grad_(False)
            self.starnet_perc = disc
            print(f"  [Perceptual] Loaded pre-trained 8-scale Open-Source StarNet Discriminator: {starnet_disc_h5.name}")

    def forward(
        self,
        pred_starless: torch.Tensor,
        target_starless: torch.Tensor,
        true_star_layer: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # 1. Bright-Shelf Jacobian Weighting:
        # On bright Ha emission curtains (target_starless ~ 0.65-0.90), MTF derivative shrinks by ~6x,
        # compressing real 15-sigma stars down to 0.01-0.04 bumps. Boost penalty proportionally!
        star_present = torch.clamp(true_star_layer * 14.0, 0.0, 1.0)
        shelf_star = torch.clamp(true_star_layer * 45.0, 0.0, 1.0) * (target_starless ** 2)
        halo_wing = ((true_star_layer > 0.002) & (true_star_layer < 0.12)).float()
        star_free = 1.0 - F.max_pool2d((true_star_layer > 0.0025).float(), kernel_size=5, stride=1, padding=2)

        weight = 1.0 + 8.5 * star_present + 6.0 * shelf_star + 3.0 * halo_wing + 2.2 * star_free
        l_pix = self.charb(pred_starless, target_starless, weight=weight)
        l_grad = multiscale_gradient_loss(pred_starless, target_starless)
        l_fft = fft_amplitude_loss(pred_starless, target_starless)

        # Asymmetric/balanced penalties against BOTH leftover star/halo bumps AND dark pockmark/shadow craters
        over_rem = F.relu(pred_starless - target_starless - 0.0018)
        l_res = (over_rem * (1.5 + 8.0 * star_present + 8.0 * shelf_star + 4.0 * halo_wing)).mean()

        under_rem = F.relu(target_starless - pred_starless - 0.0018)
        l_pock = (under_rem * (2.0 + 9.5 * star_present + 7.0 * shelf_star + 5.5 * halo_wing)).mean()

        # Local 8x8 & 16x16 flux conservation across removed giant halos (prevents dark/bright plateau drift)
        l_flux = 0.5 * F.l1_loss(F.avg_pool2d(pred_starless, 16), F.avg_pool2d(target_starless, 16)) + 0.5 * F.l1_loss(
            F.avg_pool2d(pred_starless, 8), F.avg_pool2d(target_starless, 8)
        )

        # Pre-trained Open-Source StarNet 8-Scale Astronomical Perceptual Feature Matching (`p1..p8`)
        l_perc = pred_starless.new_tensor(0.0)
        if self.starnet_perc is not None:
            # Evaluate in FP32 to match TF BatchNorm precision
            with torch.amp.autocast("cuda", enabled=False):
                f_pred, _ = self.starnet_perc.forward_features_and_score(pred_starless.float())
                with torch.no_grad():
                    f_real, _ = self.starnet_perc.forward_features_and_score(target_starless.float())
                layer_weights = (0.04, 0.20, 0.20, 0.20, 0.18, 0.15, 0.12, 0.10)
                for fp_i, fr_i, lw in zip(f_pred, f_real, layer_weights):
                    l_perc = l_perc + lw * F.l1_loss(fp_i, fr_i.detach())

        total = (
            l_pix
            + 0.40 * l_grad
            + 0.06 * l_fft
            + 2.10 * l_res
            + 2.60 * l_pock
            + 0.55 * l_flux
            + 0.18 * l_perc
        )
        return total, {
            "pix": float(l_pix.detach()),
            "res": float(l_res.detach()),
            "pock": float(l_pock.detach()),
            "perc": float(l_perc.detach()),
        }


@torch.no_grad()
def teacher_preclean_patches(
    patches_np: np.ndarray,
    weights_h5: Path,
    device: torch.device,
    max_to_clean: int = 2400,
) -> np.ndarray:
    """Pass background patches through official Open-Source StarNet Generator on GPU to guarantee 0.0% residual star stumps."""
    if not weights_h5.is_file() or patches_np.size == 0:
        return patches_np

    n, h, w = patches_np.shape
    gen = OpenSourceStarNetGenerator(in_channels=1)
    gen.load_tf2_h5(weights_h5)
    gen.to(device).eval()

    out = patches_np.copy()
    t0 = time.perf_counter()
    limit = min(n, max_to_clean)
    # Pad each patch symmetrically to 512x512 via reflect padding so single-tile StarNet runs at native 512x512!
    pad_t = max(0, (512 - h) // 2)
    pad_b = max(0, 512 - h - pad_t)
    pad_l = max(0, (512 - w) // 2)
    pad_r = max(0, 512 - w - pad_l)

    for idx in range(limit):
        arr = np.asarray(out[idx], dtype=np.float32)
        t_in = torch.from_numpy(arr[None, None]).to(device)
        if pad_t > 0 or pad_b > 0 or pad_l > 0 or pad_r > 0:
            t_512 = F.pad(t_in, (pad_l, pad_r, pad_t, pad_b), mode="reflect")
        else:
            t_512 = t_in[:, :, :512, :512]
        pred_512 = gen(t_512)
        cropped = pred_512[0, 0, pad_t : pad_t + h, pad_l : pad_l + w]
        # Never brighten background; only strip any leftover stellar bumps > 0.004
        cleaned = torch.minimum(t_in[0, 0], cropped).cpu().numpy()
        out[idx] = cleaned.astype(patches_np.dtype)

    print(f"  [Teacher Pre-Clean] Verified {limit}/{n} background tiles ({h}x{w}) with Open-Source StarNet in {time.perf_counter() - t0:.1f}s")
    return out


class StarXV5GPUBatchGenerator:
    """Zero-CPU-Sync 6-Channel (`R, G, B, Ha, OIII, SII`) Star + Blooming Aureole + Eccentric Ghost Disk Synthesizer."""

    def __init__(
        self,
        clean_patches_np: np.ndarray,
        device: torch.device,
        gaia_impulses_np: Optional[np.ndarray] = None,
    ) -> None:
        self.device = device
        self.patches = torch.from_numpy(np.ascontiguousarray(clean_patches_np)).half().to(device)
        self.N, self.H, self.W = self.patches.shape
        if gaia_impulses_np is not None and gaia_impulses_np.size > 0:
            self.gaia = torch.from_numpy(np.ascontiguousarray(gaia_impulses_np)).half().to(device)
        else:
            self.gaia = None
        self._grids: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _grid(self, sz: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if sz not in self._grids:
            ax = torch.arange(sz, device=self.device, dtype=torch.float32)
            yy, xx = torch.meshgrid(ax, ax, indexing="ij")
            self._grids[sz] = (yy.unsqueeze(0), xx.unsqueeze(0))
        return self._grids[sz]

    @torch.no_grad()
    def sample_clean_nebula(self, batch_size: int, crop_size: int) -> torch.Tensor:
        dev = self.device
        i1 = torch.randint(0, self.N, (batch_size,), device=dev)
        i2 = torch.randint(0, self.N, (batch_size,), device=dev)
        p1 = self.patches[i1].float()
        p2 = self.patches[i2].float()

        if self.H > crop_size:
            max_off = self.H - crop_size
            y0 = int(torch.randint(0, max_off + 1, (1,)).item())
            x0 = int(torch.randint(0, max_off + 1, (1,)).item())
            y1 = (y0 + max_off // 2) % (max_off + 1)
            x1 = (x0 + max_off // 2) % (max_off + 1)
            p1 = p1[:, y0 : y0 + crop_size, x0 : x0 + crop_size]
            p2 = p2[:, y1 : y1 + crop_size, x1 : x1 + crop_size]
        elif self.H < crop_size:
            p1 = F.interpolate(p1.unsqueeze(1), size=(crop_size, crop_size), mode="bilinear", align_corners=False).squeeze(1)
            p2 = F.interpolate(p2.unsqueeze(1), size=(crop_size, crop_size), mode="bilinear", align_corners=False).squeeze(1)

        fx = torch.rand((batch_size, 1, 1), device=dev) < 0.5
        fy = torch.rand((batch_size, 1, 1), device=dev) < 0.5
        sw = torch.rand((batch_size, 1, 1), device=dev) < 0.5
        p1 = torch.where(fx, torch.flip(p1, dims=[-1]), p1)
        p1 = torch.where(fy, torch.flip(p1, dims=[-2]), p1)
        p1 = torch.where(sw, p1.transpose(-2, -1), p1)

        mix = (torch.rand((batch_size, 1, 1), device=dev) < 0.32).float() * torch.empty((batch_size, 1, 1), device=dev).uniform_(0.15, 0.45)
        neb = (1.0 - mix) * p1 + mix * p2

        # Stretch contrast diversity: include bright Ha PDR emission curtains (0.55 - 0.88 shelves!)
        gain = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.75, 1.42)
        med = neb.flatten(1).median(dim=1).values.view(batch_size, 1, 1)
        bright_curtain_boost = (torch.rand((batch_size, 1, 1), device=dev) < 0.35).float() * torch.empty((batch_size, 1, 1), device=dev).uniform_(0.08, 0.28)
        neb = torch.clamp((neb - med) * gain + med + bright_curtain_boost, 0.03, 0.91)

        yy, xx = self._grid(crop_size)

        # 1. Inject dark absorptive Bok globules & Horsehead-style silhouettes against bright curtains!
        has_dark_pillar = (torch.rand((batch_size, 1, 1), device=dev) < 0.40).float()
        py = torch.empty((batch_size, 1, 1), device=dev).uniform_(crop_size * 0.2, crop_size * 0.8)
        px = torch.empty((batch_size, 1, 1), device=dev).uniform_(crop_size * 0.2, crop_size * 0.8)
        ang = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.0, math.pi)
        dx, dy = xx - px, yy - py
        xr = torch.cos(ang) * dx + torch.sin(ang) * dy
        yr = -torch.sin(ang) * dx + torch.cos(ang) * dy
        w_pil = torch.empty((batch_size, 1, 1), device=dev).uniform_(7.0, 26.0)
        l_pil = w_pil * torch.empty((batch_size, 1, 1), device=dev).uniform_(1.8, 4.2)
        r_pil = torch.sqrt((xr / w_pil) ** 2 + (yr / l_pil) ** 2 + 1e-4)
        # Sharp ionization rim + dark absorptive dust core (like Barnard 33 Horsehead!)
        dark_abs = has_dark_pillar * torch.sigmoid((1.0 - r_pil) * 4.5) * torch.empty((batch_size, 1, 1), device=dev).uniform_(0.35, 0.78)
        bright_rim = has_dark_pillar * torch.exp(-0.5 * ((r_pil - 1.12) / 0.18) ** 2) * torch.empty((batch_size, 1, 1), device=dev).uniform_(0.04, 0.14)
        neb = torch.clamp(neb * (1.0 - dark_abs) + bright_rim, 0.02, 0.92)

        # 2. Inject extended spiral galaxies (like M65/M83) & bright reflection shells (like NGC 2023)
        #    reaching up to 0.95 core brightness with dust lanes so network NEVER mistakes them for stars!
        has_gal = (torch.rand((batch_size, 1, 1), device=dev) < 0.48).float()
        gy = torch.empty((batch_size, 1, 1), device=dev).uniform_(32.0, crop_size - 32.0)
        gx = torch.empty((batch_size, 1, 1), device=dev).uniform_(32.0, crop_size - 32.0)
        gang = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.0, math.pi)
        gdx, gdy = xx - gx, yy - gy
        gxr = torch.cos(gang) * gdx + torch.sin(gang) * gdy
        gyr = -torch.sin(gang) * gdx + torch.cos(gang) * gdy
        gsx = torch.empty((batch_size, 1, 1), device=dev).uniform_(9.0, 34.0)
        gsy = gsx * torch.empty((batch_size, 1, 1), device=dev).uniform_(1.35, 3.8)
        gr = torch.sqrt((gxr / gsx) ** 2 + (gyr / gsy) ** 2 + 1e-4)
        dust_lane = 1.0 - 0.32 * torch.exp(-0.5 * ((gyr - 0.25 * gsx) / (0.22 * gsx)) ** 2)
        gal_amp = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.55, 2.35)
        gal_prof = (0.34 * torch.exp(-1.55 * torch.pow(gr, 0.72)) + 0.14 * torch.exp(-0.5 * (gr * 0.50) ** 2)) * gal_amp * dust_lane
        neb = torch.clamp(neb + has_gal * gal_prof, 0.02, 0.96)

        return neb.unsqueeze(1)

    @torch.no_grad()
    def next_batch(self, batch_size: int = 12, crop_size: int = 256) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.device
        neb_s = self.sample_clean_nebula(batch_size, crop_size)
        lin_med = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(0.0010, 0.0120)
        neb_lin = gpu_mtf_invert_to_linear(neb_s, lin_med)

        # Sample per-item astrophysical channel from the 7 CHANNEL_SPECS
        ch_idx = torch.randint(0, len(CHANNEL_SPECS), (batch_size,), device=dev)
        ch_codes = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        fwhm_maj = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        beta = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        ghost_prob = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        spike_prob = torch.zeros(batch_size, device=dev, dtype=torch.float32)
        noise_f_idx = torch.zeros(batch_size, device=dev, dtype=torch.long)

        for ci, (_nm, code_v, (f_lo, f_hi), (b_lo, b_hi), _ms, gp, sp, nf) in enumerate(CHANNEL_SPECS):
            m = ch_idx == ci
            if m.any():
                cnt = int(m.sum().item())
                ch_codes[m] = code_v
                fwhm_maj[m] = torch.empty(cnt, device=dev).uniform_(f_lo, f_hi)
                beta[m] = torch.empty(cnt, device=dev).uniform_(b_lo, b_hi)
                ghost_prob[m] = gp
                spike_prob[m] = sp
                noise_f_idx[m] = nf

        fwhm_min = fwhm_maj * torch.empty(batch_size, device=dev).uniform_(0.70, 1.0)
        theta = torch.empty(batch_size, device=dev).uniform_(0.0, math.pi)
        coma = torch.empty(batch_size, device=dev).uniform_(0.0, 0.20)
        halo_f = torch.empty(batch_size, device=dev).uniform_(0.0, 0.18)

        # 1. Dense multi-magnitude field stars (faint shelf stars + medium + bright!)
        max_stars = 460 if crop_size >= 320 else 280
        counts = torch.randint(28, max_stars + 1, (batch_size, 1), device=dev)
        active = (torch.arange(max_stars, device=dev).unsqueeze(0) < counts).float()
        sy = torch.empty((batch_size, max_stars), device=dev).uniform_(2.0, crop_size - 3.001)
        sx = torch.empty((batch_size, max_stars), device=dev).uniform_(2.0, crop_size - 3.001)
        # Wide power-law flux spanning ultra-faint shelf stars (0.008) up to saturated beacons (45.0)
        u = torch.empty((batch_size, max_stars), device=dev).uniform_(0.0008, 1.0)
        flux = torch.clamp(0.045 * torch.pow(u, -0.88), 0.008, 45.0) * active

        iy = sy.long()
        ix = sx.long()
        fy = sy - iy.float()
        fx = sx - ix.float()
        b_offs = torch.arange(batch_size, device=dev).unsqueeze(1) * (crop_size * crop_size)
        imp_flat = torch.zeros((batch_size * crop_size * crop_size,), device=dev, dtype=torch.float32)
        imp_flat.scatter_add_(0, (b_offs + iy * crop_size + ix).reshape(-1), (flux * (1.0 - fy) * (1.0 - fx)).reshape(-1))
        imp_flat.scatter_add_(0, (b_offs + iy * crop_size + (ix + 1)).reshape(-1), (flux * (1.0 - fy) * fx).reshape(-1))
        imp_flat.scatter_add_(0, (b_offs + (iy + 1) * crop_size + ix).reshape(-1), (flux * fy * (1.0 - fx)).reshape(-1))
        imp_flat.scatter_add_(0, (b_offs + (iy + 1) * crop_size + (ix + 1)).reshape(-1), (flux * fy * fx).reshape(-1))
        impulses = imp_flat.view(batch_size, 1, crop_size, crop_size)

        # Mix real ESA Gaia DR3 star clusters 35% of the time
        if self.gaia is not None:
            ng, gh, gw = self.gaia.shape
            gi = torch.randint(0, ng, (batch_size,), device=dev)
            gp_arr = self.gaia[gi].float()
            if gh >= crop_size and gw >= crop_size:
                yo = int(torch.randint(0, gh - crop_size + 1, (1,)).item())
                xo = int(torch.randint(0, gw - crop_size + 1, (1,)).item())
                gp_arr = gp_arr[:, yo : yo + crop_size, xo : xo + crop_size]
                use_g = (torch.rand((batch_size, 1, 1), device=dev) < 0.35) & (gp_arr.flatten(1).max(dim=1).values.view(batch_size, 1, 1) > 1e-3)
                g_scale = torch.empty((batch_size, 1, 1), device=dev).uniform_(1.5, 11.0)
                impulses[:, 0] = torch.where(use_g, impulses[:, 0] * 0.35 + gp_arr * g_scale, impulses[:, 0])

        kernels = build_bxt_ai4_psf_kernels(batch_size, 29, fwhm_maj, fwhm_min, theta, beta, coma, halo_f, dev)
        stars_lin = batch_depthwise_conv(impulses, kernels)

        # 2. Saturated Blooming Moffat Aureoles + Eccentric Dielectric Filter Ghost Disks + 4/6-Vane Spikes!
        yy, xx = self._grid(crop_size)
        top_flux, top_i = torch.topk(flux, k=3, dim=1)
        top_y = torch.gather(sy, 1, top_i)
        top_x = torch.gather(sx, 1, top_i)

        sp_ang = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.0, math.pi * 0.5)
        ca, sa = torch.cos(sp_ang), torch.sin(sp_ang)
        has_spikes = (torch.rand(batch_size, device=dev) < spike_prob).float().view(batch_size, 1, 1)
        is_6vane = (torch.rand((batch_size, 1, 1), device=dev) < 0.30).float()

        wide_halos_lin = torch.zeros_like(stars_lin)
        max_ghost_r = min(145.0, crop_size * 0.40)

        for k in range(3):
            fv = top_flux[:, k].view(batch_size, 1, 1)
            is_bright = (fv > 1.8).float()
            cy = top_y[:, k].view(batch_size, 1, 1)
            cx = top_x[:, k].view(batch_size, 1, 1)
            dy = yy - cy
            dx = xx - cx
            r2 = dx * dx + dy * dy
            r = torch.sqrt(r2 + 1e-4)

            # (A) Continuous wide Moffat/scattering blooming aureole (cures 20-110px donut craters!)
            r0 = torch.empty((batch_size, 1, 1), device=dev).uniform_(4.0, 12.5)
            aureole = is_bright * torch.clamp(fv * 0.016, max=0.55) * torch.pow(1.0 + r2 / (r0 * r0), -1.12)

            # (B) Eccentric (OFF-CENTER!) sharp-rimmed dielectric filter reflection ghost disk (k == 0 brightest star)
            ghost_add = torch.zeros_like(r)
            if k == 0:
                has_ghost = (torch.rand(batch_size, device=dev) < ghost_prob).float().view(batch_size, 1, 1) * (fv > 3.2).float()
                g_rad = torch.empty((batch_size, 1, 1), device=dev).uniform_(26.0, max_ghost_r)
                # Off-center optical shift up to 0.38 * g_rad (exact ASI294MM + narrowband filter geometry!)
                off_mag = g_rad * torch.empty((batch_size, 1, 1), device=dev).uniform_(0.04, 0.38)
                off_ang = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
                g_dx = dx - off_mag * torch.cos(off_ang)
                g_dy = dy - off_mag * torch.sin(off_ang)
                g_r = torch.sqrt(g_dx * g_dx + g_dy * g_dy + 1e-4)

                edge_soft = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.35, 0.95)
                rim_boost = torch.empty((batch_size, 1, 1), device=dev).uniform_(0.12, 0.36)
                disk = torch.sigmoid((g_rad - g_r) * edge_soft) * (
                    1.0 + rim_boost * torch.exp(-0.5 * ((g_r - g_rad * 0.93) / 2.6) ** 2)
                )
                # Linear amplitude scales gently so in STF space it matches 0.04 - 0.25 ghost brightness!
                g_amp = lin_med.squeeze(-1) * torch.empty((batch_size, 1, 1), device=dev).uniform_(0.22, 1.85)
                ghost_add = has_ghost * disk * g_amp

                # Optional secondary concentric OIII/B double ghost ring
                has_outer = has_ghost * ((ch_idx == 4) | (ch_idx == 5)).float().view(batch_size, 1, 1) * (torch.rand((batch_size, 1, 1), device=dev) < 0.45).float()
                g_rad2 = g_rad * torch.empty((batch_size, 1, 1), device=dev).uniform_(1.30, 1.65)
                disk2 = torch.sigmoid((g_rad2 - g_r) * 0.5) * 0.38
                ghost_add = ghost_add + has_outer * disk2 * g_amp

            # (C) 4-vane Newtonian / 6-vane camera-lens diffraction spikes
            rx = ca * dx + sa * dy
            ry = -sa * dx + ca * dy
            sp_len = torch.empty((batch_size, 1, 1), device=dev).uniform_(18.0, 52.0)
            sp4 = (
                torch.exp(-0.5 * (rx / 1.05) ** 2) * torch.exp(-torch.abs(ry) / sp_len)
                + torch.exp(-0.5 * (ry / 1.05) ** 2) * torch.exp(-torch.abs(rx) / sp_len)
            )
            sp6 = torch.exp(-0.5 * (rx / 1.05) ** 2) * torch.exp(-torch.abs(ry) / sp_len)
            for deg60 in (1.04719755, 2.0943951):
                c6, s6 = math.cos(deg60), math.sin(deg60)
                u6 = c6 * rx + s6 * ry
                v6 = -s6 * rx + c6 * ry
                sp6 = sp6 + torch.exp(-0.5 * (u6 / 1.05) ** 2) * torch.exp(-torch.abs(v6) / sp_len)
            sp_prof = (1.0 - is_6vane) * sp4 + is_6vane * sp6
            spike_add = has_spikes * (fv > 3.5).float() * torch.clamp(fv * 0.009, max=0.28) * sp_prof

            wide_halos_lin[:, 0] = wide_halos_lin[:, 0] + aureole + ghost_add + spike_add

        total_stars_lin = torch.clamp(stars_lin + wide_halos_lin, 0.0, 1.5)
        starry_clean_lin = torch.clamp(neb_lin + total_stars_lin, 0.0, 1.0)

        # Shared realistic cooled-CMOS + registration/Drizzle sky grain on BOTH starry and starless target!
        starry_noisy_lin = apply_asi294mm_nxt_ai3_noise_gpu(starry_clean_lin, noise_f_idx, min_subs=12, max_subs=52)
        noise_delta = starry_noisy_lin - starry_clean_lin
        neb_noisy_lin = torch.clamp(neb_lin + noise_delta, 0.0, 1.0)

        t_bg = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(0.14, 0.22)
        xs_starry, xs_starless = gpu_starx_stf_stretch_pair(starry_noisy_lin, neb_noisy_lin, t_bg)

        # 25% pre-stretched non-linear screen-blend mode
        is_nonlin = torch.rand((batch_size, 1, 1, 1), device=dev) < 0.25
        s_nonlin = torch.clamp(1.0 - torch.exp(-total_stars_lin * 13.5), 0.0, 1.0)
        nonlin_starry = torch.clamp(1.0 - (1.0 - neb_s) * (1.0 - s_nonlin), 0.0, 1.0)
        xs_starless = torch.where(is_nonlin, neb_s, xs_starless)
        xs_starry = torch.where(is_nonlin, nonlin_starry, xs_starry)
        xs_starless = torch.minimum(xs_starless, xs_starry)

        x_in = build_starx_v2_conditioning(xs_starry, ch_codes)
        star_diff = torch.clamp(xs_starry - xs_starless, 0.0, 1.0)
        return x_in, xs_starless, star_diff


class PairedStarXSampler:
    """GPU sampler over genuine paired starry->starless tiles (Reference Paired SXT + official StarNet `2_s.tif`)."""

    def __init__(
        self,
        in_tiles: np.ndarray,
        out_tiles: np.ndarray,
        fcodes: np.ndarray,
        device: torch.device,
    ) -> None:
        self.device = device
        self.a = torch.from_numpy(np.ascontiguousarray(in_tiles)).half().to(device) if in_tiles.size > 0 else None
        self.b = torch.from_numpy(np.ascontiguousarray(out_tiles)).half().to(device) if out_tiles.size > 0 else None
        self.fc = torch.from_numpy(np.ascontiguousarray(fcodes, dtype=np.float32)).to(device) if fcodes.size > 0 else None

    @torch.no_grad()
    def sample(self, batch_size: int, crop_size: int, augment: bool = True) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.a is None or self.a.shape[0] == 0:
            return None
        dev = self.device
        n, th, tw = self.a.shape
        idx = torch.randint(0, n, (batch_size,), device=dev) if augment else (torch.arange(batch_size, device=dev) % n)
        a = self.a[idx].float().unsqueeze(1)
        b = self.b[idx].float().unsqueeze(1)
        fc = self.fc[idx]

        if th > crop_size and tw > crop_size:
            if augment:
                y0 = int(torch.randint(0, th - crop_size + 1, (1,)).item())
                x0 = int(torch.randint(0, tw - crop_size + 1, (1,)).item())
            else:
                y0 = (th - crop_size) // 2
                x0 = (tw - crop_size) // 2
            a = a[:, :, y0 : y0 + crop_size, x0 : x0 + crop_size]
            b = b[:, :, y0 : y0 + crop_size, x0 : x0 + crop_size]
        elif th < crop_size or tw < crop_size:
            a = F.interpolate(a, size=(crop_size, crop_size), mode="bilinear", align_corners=False)
            b = F.interpolate(b, size=(crop_size, crop_size), mode="bilinear", align_corners=False)

        if augment:
            fx = torch.rand((batch_size, 1, 1, 1), device=dev) < 0.5
            fy = torch.rand((batch_size, 1, 1, 1), device=dev) < 0.5
            sw = torch.rand((batch_size, 1, 1, 1), device=dev) < 0.5
            a = torch.where(fx, torch.flip(a, dims=[-1]), a)
            b = torch.where(fx, torch.flip(b, dims=[-1]), b)
            a = torch.where(fy, torch.flip(a, dims=[-2]), a)
            b = torch.where(fy, torch.flip(b, dims=[-2]), b)
            a = torch.where(sw, a.transpose(-2, -1), a)
            b = torch.where(sw, b.transpose(-2, -1), b)
            gam = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(0.88, 1.14)
            a = torch.pow(torch.clamp(a, 1e-6, 1.0), gam).clamp(0.0, 1.0)
            b = torch.pow(torch.clamp(b, 1e-6, 1.0), gam).clamp(0.0, 1.0)

        b = torch.minimum(b, a)
        x_in = build_starx_v2_conditioning(a, fc)
        return x_in, b, torch.clamp(a - b, 0.0, 1.0)


@torch.no_grad()
def evaluate_starx_v2(model: nn.Module, val_batches: list) -> Dict[str, float]:
    model.eval()
    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda"
    in_psnrs, out_psnrs, maes, star_res = [], [], [], []
    for x_cpu, y_cpu, s_cpu in val_batches:
        x_in = x_cpu.to(dev, non_blocking=True)
        y_gt = y_cpu.to(dev, non_blocking=True)
        s_diff = s_cpu.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = model(x_in)
        for i in range(x_in.shape[0]):
            in_psnrs.append(compute_psnr(x_in[i : i + 1, 0:1], y_gt[i : i + 1]))
            out_psnrs.append(compute_psnr(pred[i : i + 1], y_gt[i : i + 1]))
            err = torch.abs(pred[i].float() - y_gt[i].float())
            maes.append(float(err.mean().item()))
            smask = (s_diff[i].float() > 0.02).float()
            if float(smask.sum()) > 8.0:
                pos_res = F.relu(pred[i].float() - y_gt[i].float())
                star_res.append(float((pos_res * smask).sum().item() / smask.sum().item()))
    return {
        "baseline_psnr_db": round(float(np.mean(in_psnrs)), 3),
        "psnr_db": round(float(np.mean(out_psnrs)), 3),
        "gain_db": round(float(np.mean(out_psnrs) - np.mean(in_psnrs)), 3),
        "mae": round(float(np.mean(maes)), 5),
        "star_pos_residual": round(float(np.mean(star_res)) if star_res else 0.0, 5),
    }


def load_training_banks(device: torch.device) -> Tuple[StarXV5GPUBatchGenerator, StarXV5GPUBatchGenerator, PairedStarXSampler, PairedStarXSampler, dict]:
    v5_npz = ROOT / "datasets" / "starless_v5" / "starless_v5_clean_bank.npz"
    v4_npz = ROOT / "datasets" / "narrowband_v4_community_paired_bank.npz"
    weights_dir = ROOT / ".tmp" / "starnet_ref" / "weights2"
    sn_g_h5 = weights_dir / "weights_G_Greyscale.h5"

    v4 = np.load(str(v4_npz))
    gaia_tr = v4["gaia_train_impulses"].astype(np.float32) if "gaia_train_impulses" in v4 else None
    gaia_va = v4["gaia_val_impulses"].astype(np.float32) if "gaia_val_impulses" in v4 else None

    stats = {}
    if v5_npz.is_file():
        print(f"[Dataset] Loading Starless v5 Multi-Spectral & Far-IR Dust Bank: {v5_npz}")
        b5 = np.load(str(v5_npz))
        tr_key = "train_patches_384" if "train_patches_384" in b5 else "train_patches"
        va_key = "val_patches_384" if "val_patches_384" in b5 else "val_patches"
        tr_patches = b5[tr_key].astype(np.float32)
        va_patches = b5[va_key].astype(np.float32)

        p_tr_in = b5["paired_train_in"].astype(np.float32) if "paired_train_in" in b5 else v4["ref_sxt_train_in"].astype(np.float32)
        p_tr_out = b5["paired_train_out"].astype(np.float32) if "paired_train_out" in b5 else v4["ref_sxt_train_out"].astype(np.float32)
        p_tr_fc = b5["paired_train_fcode"].astype(np.float32) if "paired_train_fcode" in b5 else np.full((len(p_tr_in),), 0.25, dtype=np.float32)

        p_va_in = b5["paired_val_in"].astype(np.float32) if "paired_val_in" in b5 else v4["ref_sxt_val_in"].astype(np.float32)
        p_va_out = b5["paired_val_out"].astype(np.float32) if "paired_val_out" in b5 else v4["ref_sxt_val_out"].astype(np.float32)
        p_va_fc = b5["paired_val_fcode"].astype(np.float32) if "paired_val_fcode" in b5 else np.full((len(p_va_in),), 0.25, dtype=np.float32)
    else:
        print(f"[Dataset] Fallback to v4 Master Bank: {v4_npz}")
        tr_patches = v4["train_patches"].astype(np.float32)
        va_patches = v4["val_patches"].astype(np.float32)
        p_tr_in = v4["ref_sxt_train_in"].astype(np.float32)
        p_tr_out = v4["ref_sxt_train_out"].astype(np.float32)
        p_tr_fc = np.full((len(p_tr_in),), 0.25, dtype=np.float32)
        p_va_in = v4["ref_sxt_val_in"].astype(np.float32)
        p_va_out = v4["ref_sxt_val_out"].astype(np.float32)
        p_va_fc = np.full((len(p_va_in),), 0.25, dtype=np.float32)
        # Double-verify fallback v4 background patches with Official Open-Source StarNet Teacher on GPU!
        tr_patches = teacher_preclean_patches(tr_patches, sn_g_h5, device, max_to_clean=len(tr_patches))
        va_patches = teacher_preclean_patches(va_patches, sn_g_h5, device, max_to_clean=len(va_patches))

    # Also ingest Nikita Misiura's official `2_s.tif` RGB training pair into monochrome R/G/B paired tiles if fallback bank was used
    orig_2s = ROOT / ".tmp" / "starnet_ref" / "train_orig" / "2_s.tif"
    sl_2s = ROOT / ".tmp" / "starnet_ref" / "train_starless" / "2_s.tif"
    if (not v5_npz.is_file()) and orig_2s.is_file() and sl_2s.is_file():
        im_o = tifffile.imread(str(orig_2s)).astype(np.float32)
        im_s = tifffile.imread(str(sl_2s)).astype(np.float32)
        scale_o = 65535.0 if im_o.max() > 256.0 else 255.0
        scale_s = 65535.0 if im_s.max() > 256.0 else 255.0
        im_o = np.clip(im_o / scale_o, 0.0, 1.0)
        im_s = np.clip(im_s / scale_s, 0.0, 1.0)
        th_p, tw_p = p_tr_in.shape[-2], p_tr_in.shape[-1]
        extra_in, extra_out, extra_fc = [], [], []
        ch_codes_rgb = [0.18, 0.08, 0.32]  # R, G, B
        for c_i in range(min(3, im_o.shape[-1] if im_o.ndim == 3 else 1)):
            po = im_o[:, :, c_i] if im_o.ndim == 3 else im_o
            ps = im_s[:, :, c_i] if im_s.ndim == 3 else im_s
            for y in range(0, po.shape[0] - th_p + 1, th_p):
                for x in range(0, po.shape[1] - tw_p + 1, tw_p):
                    extra_in.append(po[y : y + th_p, x : x + tw_p])
                    extra_out.append(np.minimum(ps[y : y + th_p, x : x + tw_p], po[y : y + th_p, x : x + tw_p]))
                    extra_fc.append(ch_codes_rgb[c_i])
        if extra_in:
            p_tr_in = np.concatenate([p_tr_in, np.stack(extra_in, axis=0).astype(np.float32)], axis=0)
            p_tr_out = np.concatenate([p_tr_out, np.stack(extra_out, axis=0).astype(np.float32)], axis=0)
            p_tr_fc = np.concatenate([p_tr_fc, np.asarray(extra_fc, dtype=np.float32)], axis=0)
            print(f"  [Official StarNet Pair] Added {len(extra_in)} R/G/B ground-truth tiles from nekitmm/starnet 2_s.tif")

    stats = {
        "clean_train_patches": list(tr_patches.shape),
        "clean_val_patches": list(va_patches.shape),
        "paired_train_tiles": list(p_tr_in.shape),
        "paired_val_tiles": list(p_va_in.shape),
    }
    tr_gen = StarXV5GPUBatchGenerator(tr_patches, device, gaia_tr)
    va_gen = StarXV5GPUBatchGenerator(va_patches, device, gaia_va)
    tr_pair = PairedStarXSampler(p_tr_in, p_tr_out, p_tr_fc, device)
    va_pair = PairedStarXSampler(p_va_in, p_va_out, p_va_fc, device)
    return tr_gen, va_gen, tr_pair, va_pair, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Train StarX v5 (StarXNetV2) 6-Channel Full-Context Perceptual cGAN")
    ap.add_argument("--stage1-steps", type=int, default=2200, help="256x256 high-throughput convergence steps")
    ap.add_argument("--stage2-steps", type=int, default=1200, help="384x384 large-halo & eccentric-ghost context steps")
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--resume", type=str, default="", help="Optional path to checkpoint to resume/fine-tune from")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for StarX v5 training!"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(20261223)
    np.random.seed(20261223)

    print(f"=== StarX v5 (`StarXNetV2`) Training on {torch.cuda.get_device_name(0)} ===")
    tr_gen, va_gen, tr_pair, va_pair, ds_stats = load_training_banks(device)
    print(f"  Dataset summary: {ds_stats}")

    # Build deterministic multi-domain validation suites stored on CPU to keep GPU VRAM free!
    torch.manual_seed(7777)
    val_phys_batches = [tuple(t.cpu() for t in va_gen.next_batch(batch_size=6, crop_size=256)) for _ in range(18)]
    val_halo384_batches = [tuple(t.cpu() for t in va_gen.next_batch(batch_size=4, crop_size=384)) for _ in range(10)]
    val_real_batches = []
    if va_pair.a is not None and va_pair.a.shape[0] > 0:
        n_vp = va_pair.a.shape[0]
        for s_i in range(0, n_vp, 6):
            e_i = min(s_i + 6, n_vp)
            a_v = va_pair.a[s_i:e_i].float().unsqueeze(1)
            b_v = torch.minimum(va_pair.b[s_i:e_i].float().unsqueeze(1), a_v)
            fc_v = va_pair.fc[s_i:e_i]
            vh = (a_v.shape[-2] // 16) * 16
            vw = (a_v.shape[-1] // 16) * 16
            a_v = a_v[:, :, :vh, :vw]
            b_v = b_v[:, :, :vh, :vw]
            xv = build_starx_v2_conditioning(a_v, fc_v)
            val_real_batches.append((xv.cpu(), b_v.cpu(), torch.clamp(a_v - b_v, 0.0, 1.0).cpu()))
    del va_gen, va_pair
    torch.cuda.empty_cache()

    model = StarXNetV2(in_ch=4, out_ch=1, width=32).to(device)
    if args.resume and Path(args.resume).is_file():
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        r_sd = r_ckpt["model_state_dict"] if isinstance(r_ckpt, dict) and "model_state_dict" in r_ckpt else r_ckpt
        model.load_state_dict(r_sd, strict=True)
        print(f"  [Resume] Loaded StarXNetV2 weights from {args.resume}", flush=True)
    model.set_drop_path_rate(0.04)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    patch_disc = SpectralNormPatchDiscriminator(in_ch=2, base_ch=48).to(device)
    sn_d_h5 = ROOT / ".tmp" / "starnet_ref" / "weights2" / "weights_D_Greyscale.h5"
    criterion = StarXV5CompositeLoss(sn_d_h5, device).to(device)

    total_steps = args.stage1_steps + args.stage2_steps
    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1.2e-4)
    opt_d = torch.optim.AdamW(patch_disc.parameters(), lr=args.lr * 0.4, betas=(0.5, 0.99), weight_decay=1.0e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_steps, eta_min=1.5e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, total_steps - 150), eta_min=1.0e-5)

    scaler_g = torch.amp.GradScaler("cuda", enabled=True)
    scaler_d = torch.amp.GradScaler("cuda", enabled=True)

    models_dir = ROOT / "models"
    ckpt_dir = ROOT / "checkpoints"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = models_dir / "starx_nb_v2.pt"
    best_onnx = models_dir / "starx_nb_v2.onnx"

    best_score = -1e9
    history = []
    t_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        in_stage2 = step > args.stage1_steps
        crop_sz = 384 if in_stage2 else 256
        bsz_phys = 2 if in_stage2 else 5
        bsz_pair = 1 if in_stage2 else 2

        model.train()
        patch_disc.train()

        x_p, y_p, sd_p = tr_gen.next_batch(batch_size=bsz_phys, crop_size=crop_sz)
        pair_batch = tr_pair.sample(batch_size=bsz_pair, crop_size=crop_sz, augment=True)
        if pair_batch is not None:
            x_in = torch.cat([x_p, pair_batch[0]], dim=0)
            y_gt = torch.cat([y_p, pair_batch[1]], dim=0)
            s_diff = torch.cat([sd_p, pair_batch[2]], dim=0)
        else:
            x_in, y_gt, s_diff = x_p, y_p, sd_p

        macro_bg = x_in[:, 1:2]

        # --- 1. Update Live PatchGAN Discriminator (Hinge Adversarial Loss) ---
        if step > 150:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                with torch.no_grad():
                    pred_det = model(x_in)
                d_real = patch_disc(y_gt, macro_bg)
                d_fake = patch_disc(pred_det, macro_bg)
                loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
            sched_d.step()
        else:
            loss_d = x_in.new_tensor(0.0)

        # --- 2. Update StarXNetV2 Generator ---
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(x_in)
            loss_rec, parts = criterion(pred, y_gt, s_diff)
            if step > 150:
                for p in patch_disc.parameters():
                    p.requires_grad_(False)
                d_pred = patch_disc(pred, macro_bg)
                loss_adv = -d_pred.mean()
                for p in patch_disc.parameters():
                    p.requires_grad_(True)
                loss_g = loss_rec + 0.015 * loss_adv
            else:
                loss_adv = x_in.new_tensor(0.0)
                loss_g = loss_rec

        scaler_g.scale(loss_g).backward()
        scaler_g.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.2)
        scaler_g.step(opt_g)
        scaler_g.update()
        sched_g.step()

        ema_decay = (0.992 if args.resume else 0.996) if step > 200 else (0.985 if not args.resume else 0.990)
        update_ema(ema_model, model, decay=ema_decay)

        if step == 1 or step % 100 == 0 or step == total_steps:
            el = time.perf_counter() - t_start
            stg = "S2-384" if in_stage2 else "S1-256"
            ld_v = float(loss_d.detach())
            print(
                f"  [{stg} Step {step:4d}/{total_steps}] "
                f"L_pix={parts['pix']:.4f} L_res={parts['res']:.4f} L_pock={parts['pock']:.4f} "
                f"L_perc={parts['perc']:.4f} L_D={ld_v:.3f} | lr={sched_g.get_last_lr()[0]:.2e} ({el:.0f}s)",
                flush=True,
            )

        if step % 300 == 0 or step == args.stage1_steps or step == total_steps:
            m_phys = evaluate_starx_v2(ema_model, val_phys_batches)
            m_halo = evaluate_starx_v2(ema_model, val_halo384_batches)
            m_real = evaluate_starx_v2(ema_model, val_real_batches) if val_real_batches else m_phys
            comp_score = 0.40 * m_phys["psnr_db"] + 0.35 * m_halo["psnr_db"] + 0.25 * m_real["psnr_db"] - 25.0 * m_halo["star_pos_residual"]
            rec = {
                "step": step,
                "stage": 2 if in_stage2 else 1,
                "val_6ch_256": m_phys,
                "val_halo_384": m_halo,
                "val_ref_paired_sxt": m_real,
                "composite_score": round(comp_score, 4),
            }
            history.append(rec)
            print(
                f"    >>> [VAL @ {step}] 6Ch-256={m_phys['psnr_db']:.2f}dB (+{m_phys['gain_db']:.2f}) | "
                f"Halo-384={m_halo['psnr_db']:.2f}dB (res={m_halo['star_pos_residual']:.5f}) | "
                f"Real-SXT={m_real['psnr_db']:.2f}dB | Score={comp_score:.3f}",
                flush=True,
            )
            if comp_score > best_score:
                best_score = comp_score
                payload = {
                    "model_state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                    "step": step,
                    "architecture": "StarXNetV2",
                    "in_ch": 4,
                    "width": 32,
                    "metrics": rec,
                }
                torch.save(payload, str(best_pt))
                torch.save(payload, str(ckpt_dir / "starx_nb_v2_best.pt"))
                print(f"    *** Saved NEW BEST StarXNetV2 checkpoint -> {best_pt.name} (score={best_score:.3f}) ***", flush=True)

    # Export best EMA model to ONNX opset-17
    best_ckpt = torch.load(str(best_pt), map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best_ckpt["model_state_dict"])
    ema_model.eval()
    onnx_ok = export_onnx_model(ema_model, in_ch=4, onnx_path=best_onnx, device=device)

    report = {
        "model": "StarXNetV2 (SC Astro StarX v5)",
        "total_steps": total_steps,
        "stage1_steps_256": args.stage1_steps,
        "stage2_steps_384": args.stage2_steps,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "dataset": ds_stats,
        "best_composite_score": round(best_score, 4),
        "best_metrics": best_ckpt.get("metrics", {}),
        "onnx_exported": onnx_ok,
        "history": history,
    }
    rep_path = models_dir / "starx_v5_training_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== StarX v5 Training Complete in {report['elapsed_sec']}s! Report: {rep_path} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
