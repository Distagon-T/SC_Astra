"""Single-channel, variance-stabilized denoiser for stacked narrowband images."""
import torch
from torch import nn
from torch.nn import functional as F

from .field_rgb import _block


class _ContextMid(nn.Module):
    """Multi-scale bottleneck at 1/16 scale covering 16-160 px sky-mottling context."""

    def __init__(self, in_ch: int = 96, mid_ch: int = 128):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1),
            nn.SiLU(),
        )
        self.local = nn.Sequential(
            nn.Conv2d(mid_ch, 48, 3, padding=1),
            nn.SiLU(),
        )
        self.meso = nn.Sequential(
            nn.Conv2d(mid_ch, 48, 3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.wide = nn.Sequential(
            nn.Conv2d(mid_ch, 48, 3, padding=3, dilation=3),
            nn.SiLU(),
        )
        self.macro = nn.Sequential(
            nn.Conv2d(mid_ch, 32, 1),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch + 48 + 48 + 48 + 32, mid_ch, 1),
            nn.SiLU(),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1),
            nn.SiLU(),
        )

    def forward(self, x):
        h = self.entry(x)
        loc = self.local(h)
        mes = self.meso(h)
        wid = self.wide(h)
        mac = self.macro(F.avg_pool2d(h, 7, 1, 3, count_include_pad=False))
        return self.fuse(torch.cat((h, loc, mes, wid, mac), dim=1))


class NarrowbandNet(nn.Module):
    """Predict diffuse contrast around a wide B-spline macro background in noise units.

    Inputs are variance-stabilized N1HW, padded to a multiple of 16. Two-pass 7x7
    macro pooling (~140 px FWHM) captures slow skyglow gradients while keeping all
    16-96 px OIII/SII mottling inside the denoised contrast band.
    """

    def __init__(self):
        super().__init__()
        self.first = _block(1, 28)
        self.e1 = _block(28, 44)
        self.e2 = _block(44, 68)
        self.e3 = _block(68, 96)
        self.mid = _ContextMid(96, 128)
        self.d3 = _block(224, 96)
        self.d2 = _block(164, 68)
        self.d1 = _block(112, 44)
        self.d0 = _block(72, 28)
        self.head = nn.Sequential(
            nn.Conv2d(29, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )

    def forward(self, signal):
        low = F.avg_pool2d(signal, 16, 16)
        low = F.avg_pool2d(low, 7, 1, 3, count_include_pad=False)
        low = F.avg_pool2d(low, 7, 1, 3, count_include_pad=False)
        low = F.interpolate(low, scale_factor=16, mode='bilinear', align_corners=False)
        contrast = (signal - low).clamp(-16, 16)
        x0 = contrast * 0.5
        x = x0
        downs = []
        for block in (self.first, self.e1, self.e2, self.e3):
            x = block(x)
            downs.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.mid(x)
        for block, skip in zip((self.d3, self.d2, self.d1, self.d0), reversed(downs)):
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = block(torch.cat((skip, x), dim=1))
        clean = self.head(torch.cat((x, x0), dim=1)).float() * 2
        return signal + (clean - contrast)
