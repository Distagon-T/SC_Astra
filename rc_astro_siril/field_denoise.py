"""Independent FieldNet denoising for linear RGB and mono integrations."""
import numpy as np
from scipy.ndimage import gaussian_filter

from .field_joint import _predict, _smooth


def _clean(data, unit, shot, params, infer):
    """Use the diffuse estimate as a prior. No PSF fitting or layer subtraction."""
    prior, peaks = _predict(data, infer, True)
    strength = float(np.clip(params.denoise, 0, 1))
    detail = float(np.clip(params.detail, 0, 1))
    chroma = float(np.clip(params.chroma_denoise, 0, 1))
    sigma = np.sqrt(.25 + shot*np.maximum(data, 0))
    smooth = gaussian_filter(prior, (0, 2.2, 2.2))
    edge = _smooth(gaussian_filter(abs(prior-smooth)/sigma, (0, 2., 2.))/.55)
    residual = np.clip(data-prior, -3*sigma, 3*sigma)
    local = gaussian_filter(residual, (0, 1.55, 1.55))
    target = prior + local*(.18+.62*edge+.15*detail)
    target += (prior-smooth)*(.08+.32*detail)*edge
    # Protect actual point sources if the user runs only NoiseX.
    protect = _smooth((peaks-.65)/2.8)
    delta = np.clip(target-data, -3*sigma, 3*sigma)
    if len(data) == 3:
        if strength == 0:
            physical = delta*unit
            luma = .2126*physical[0]+.7152*physical[1]+.0722*physical[2]
            return data+chroma*(1-protect)*(physical-luma)/unit
        common = delta.mean(0, keepdims=True)
        delta = common + (delta-common)*(.52+.54*chroma)
    gain = strength*(1-.40*detail)*(1-protect)
    return data + gain*np.clip(delta, -3*sigma, 3*sigma)


def denoise(raw, stats, params, infer, report, check):
    if params.denoise <= 0 and (len(raw) == 1 or params.chroma_denoise <= 0):
        return raw
    zero = stats[:, 0, None, None]
    unit = 2*stats[:, 1, None, None]
    shot = stats[:, 2, None, None]/unit
    tile = max(128, min(1024, int(params.tile_size)//16*16))
    pad = max(80, min(192, int(params.overlap)//16*16))
    h, w = raw.shape[1:]
    total = ((w+tile-1)//tile)*((h+tile-1)//tile)
    result = np.empty_like(raw)
    done = 0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            check()
            y0, x0 = max(0, y-pad), max(0, x-pad)
            part = raw[:, y0:y+tile+pad, x0:x+tile+pad]
            clean = _clean((part-zero)/unit, unit, shot, params, infer)
            cut = np.s_[:, y-y0:y-y0+tile, x-x0:x-x0+tile]
            values = np.clip(clean[cut]*unit+zero, 0, 1)
            values[part[cut] == 0] = 0
            result[:, y:y+tile, x:x+tile] = values
            done += 1
            report(f'NoiseX • {done}/{total}', .12+.84*done/total)
    return result
