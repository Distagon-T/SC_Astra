"""
Astronomical Domain-Specific Loss Functions for Narrowband Deep-Sky Neural Networks
(BlurXNet, NoiseXNet, StarXNet) — Optimized for ZWO ASI294MM Pro Ha / OIII / SII.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """Smooth L1 / Charbonnier loss preventing MSE over-smoothing on faint nebulae."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        diff2 = (pred - target) ** 2 + self.eps2
        loss = torch.sqrt(diff2)
        if weight is not None:
            return (loss * weight).mean()
        return loss.mean()


def multiscale_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-scale finite-difference spatial gradient loss (1x and 2x) for crisp ionization fronts & star profiles."""
    total = pred.new_tensor(0.0)
    p, t = pred, target
    for scale_w in (1.0, 0.5):
        gx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
        gx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
        gy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
        gy_t = t[:, :, 1:, :] - t[:, :, :-1, :]
        total = total + scale_w * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))
        p = F.avg_pool2d(p, 2)
        t = F.avg_pool2d(t, 2)
    return total


def fft_amplitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Log-magnitude 2D rFFT loss (computed in FP32 for numerical stability under AMP)."""
    p32 = pred.float()
    t32 = target.float()
    pf = torch.fft.rfft2(p32, norm="ortho")
    tf = torch.fft.rfft2(t32, norm="ortho")
    p_mag = torch.log1p(torch.abs(pf) + 1e-7)
    t_mag = torch.log1p(torch.abs(tf) + 1e-7)
    return F.l1_loss(p_mag, t_mag)


class BlurXLoss(nn.Module):
    """
    Loss for BlurXNet (PSF-Conditioned Narrowband Deconvolution & Aberration Correction):
    - Charbonnier pixel fidelity (weighted higher around stars & high-SNR emission structures)
    - Multi-scale spatial gradient loss (sharp stellar cores & Ha Bok globules)
    - FFT frequency spectrum fidelity
    - Asymmetric Dark-Ringing ("Panda-Eye") penalty prohibiting negative undershoot moats around bright stars
    - Local 8x8 flux conservation loss
    """

    def __init__(self):
        super().__init__()
        self.charb = CharbonnierLoss(eps=1e-3)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, star_weight: torch.Tensor | None = None) -> torch.Tensor:
        w = 1.0 + 2.5 * star_weight if star_weight is not None else None
        l_pix = self.charb(pred, target, weight=w)
        l_grad = multiscale_gradient_loss(pred, target)
        l_fft = fft_amplitude_loss(pred, target)

        # Asymmetric dark-ringing penalty: penalize when prediction dips below target around stars
        undershoot = F.relu(target - pred - 0.003)
        if star_weight is not None:
            # Dilate star_weight slightly with max_pool2d to cover the moat ring around stars
            moat_mask = F.max_pool2d(star_weight, kernel_size=9, stride=1, padding=4)
            l_ring = (undershoot * (1.0 + 4.0 * moat_mask)).mean()
        else:
            l_ring = undershoot.mean()

        # Local flux conservation over 8x8 blocks
        l_flux = F.l1_loss(F.avg_pool2d(pred, 8), F.avg_pool2d(target, 8))

        return l_pix + 0.35 * l_grad + 0.08 * l_fft + 1.50 * l_ring + 0.25 * l_flux


class NoiseXLoss(nn.Module):
    """
    Loss for NoiseXNet (ASI294MM Pro Narrowband Denoising):
    - Charbonnier loss with extra emphasis on low-to-mid SNR faint OIII/SII filaments
    - Multi-scale gradient loss preventing waxy/plastic backgrounds
    - FFT spectrum loss suppressing registration-correlated noise clumps without killing fine structure
    - Background median bias penalty ensuring zero sky-background drift
    """

    def __init__(self):
        super().__init__()
        self.charb = CharbonnierLoss(eps=8e-4)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l_pix = self.charb(pred, target)
        l_grad = multiscale_gradient_loss(pred, target)
        l_fft = fft_amplitude_loss(pred, target)
        # Prevent any global/local DC sky offset drift
        l_bias = F.l1_loss(F.avg_pool2d(pred, 16), F.avg_pool2d(target, 16))
        return l_pix + 0.30 * l_grad + 0.06 * l_fft + 0.30 * l_bias


class StarXLoss(nn.Module):
    """
    Loss for StarXNet (Narrowband Star & OIII Halo Removal with HII-Knot Preservation):
    - Star-footprint fidelity: accurately removes both stellar cores and wide OIII filter halos
    - Star-free background identity penalty: pure nebula & compact HII knots must remain untouched!
    - Smooth inpainting gradient continuity across removed star footprints (no dark pockmarks!)
    """

    def __init__(self):
        super().__init__()
        self.charb = CharbonnierLoss(eps=1e-3)

    def forward(
        self,
        pred_starless: torch.Tensor,
        target_starless: torch.Tensor,
        true_star_layer: torch.Tensor,
    ) -> torch.Tensor:
        star_present = torch.clamp(true_star_layer * 8.0, 0.0, 1.0)
        star_mask_bin = (true_star_layer > 0.005).float()
        star_free = 1.0 - F.max_pool2d(star_mask_bin, kernel_size=5, stride=1, padding=2).clamp(0.0, 1.0)

        # Strong emphasis on completely erasing stellar cores & OIII halos while keeping HII knots intact
        weight = 1.0 + 7.5 * star_present + 1.5 * star_free
        l_pix = self.charb(pred_starless, target_starless, weight=weight)
        l_grad = multiscale_gradient_loss(pred_starless, target_starless)
        l_fft = fft_amplitude_loss(pred_starless, target_starless)

        # Penalize residual star spikes (overshooting target_starless) AND dark pockmarks (undershooting)
        star_residual = (F.relu(pred_starless - target_starless - 0.003) * (1.0 + 5.0 * star_present)).mean()
        pockmark = (F.relu(target_starless - pred_starless - 0.005) * (1.0 + 2.0 * star_present)).mean()

        return l_pix + 0.35 * l_grad + 0.05 * l_fft + 1.50 * star_residual + 0.80 * pockmark
