"""Local RGB separation for a registered, linear integration. Units are 1e-4."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.SiLU())


class FieldNet(nn.Module):
    """Estimate the three diffuse channels jointly, including under point sources."""
    def __init__(self, outputs=3):
        super().__init__()
        self.first = _block(3, 24)
        self.e1 = _block(24, 40)
        self.e2 = _block(40, 64)
        self.e3 = _block(64, 96)
        self.mid = _block(96, 128)
        self.d3 = _block(224, 96)
        self.d2 = _block(160, 64)
        self.d1 = _block(104, 40)
        self.d0 = _block(64, 24)
        self.out = nn.Conv2d(24, outputs, 1)

    def forward(self, x):
        downs = []
        for block in [self.first, self.e1, self.e2, self.e3]:
            x = block(x)
            downs.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.mid(x)
        for block, skip in zip([self.d3, self.d2, self.d1, self.d0], reversed(downs)):
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = block(torch.cat((skip, x), dim=1))
        return self.out(x).float()


def pedestal(rgb):
    return np.median(rgb[:, ::6, ::6].astype(np.float32), axis=(1, 2))[:, None, None]


def encode(x):
    return torch.asinh(x * 0.5)


def _resolve_field_device(device=None):
    if device is not None:
        return str(device)
    if torch.cuda.is_available():
        return 'cuda'
    mps = getattr(getattr(torch, 'backends', None), 'mps', None)
    if mps is not None and mps.is_built() and mps.is_available():
        return 'mps'
    return 'cpu'


@torch.inference_mode()
def estimate(rgb, weights, device=None, tile=768, orientations=8):
    """Discard a full context margin. Each pixel sees the same 16 px pooling phase."""
    if tile % 16 or orientations not in (1, 4, 8):
        raise ValueError('Use tiles divisible by 16 and 1, 4 or 8 orientations')
    device = _resolve_field_device(device)
    model = FieldNet()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'])
    use_channels_last = str(device).startswith('cuda')
    model.eval().to(device, memory_format=torch.channels_last if use_channels_last else torch.contiguous_format)
    print('Using trained step', state['step'], 'on', device, flush=True)
    h, w = rgb.shape[-2:]
    border = 128
    image = np.pad(rgb, ((0, 0), (border, border + (-h) % 16),
                          (border, border + (-w) % 16)), mode='reflect')
    result = np.empty_like(rgb)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            size = tile + 2*border
            a = torch.from_numpy(image[:, y:y+size, x:x+size]).to(device)
            a = encode(a).clamp(-2.5, 5).unsqueeze(0)
            pred = torch.zeros_like(a)
            for k in range(orientations):
                b = a.flip(3) if k >= 4 else a
                b = b.rot90(k % 4, (2, 3))
                b = b.contiguous(memory_format=torch.channels_last) if use_channels_last else b.contiguous()
                with torch.autocast('cuda', enabled=use_channels_last):
                    p = model(b).rot90(-k % 4, (2, 3))
                pred += p.flip(3) if k >= 4 else p
            out = (pred / orientations).clamp(-2, 5).sinh() * 2
            dest = result[:, y:y+tile, x:x+tile]
            dest[:] = out[0, :, border:border+dest.shape[1], border:border+dest.shape[2]].cpu().numpy()
        print('Diffuse estimate', min(h, y+tile), '/', h, flush=True)
    if device == 'mps' and hasattr(torch, 'mps') and hasattr(torch.mps, 'empty_cache'):
        torch.mps.empty_cache()
    return result
