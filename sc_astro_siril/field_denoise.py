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


def _clean_nb(data, shot, params, infer):
    """Single-plane variance stabilization, inference and inverse in sigma units."""
    z, slope = 2*data, 2*shot
    sigma = np.sqrt(1+slope*np.maximum(z, 0))
    v = 2*z/(1+sigma)
    h, w = v.shape[-2:]
    p = np.pad(v, ((0, 0), (0, -h % 16), (0, -w % 16)), mode='reflect')
    # Keep pooling aligned across tiles. Average opposite orientations.
    pred = infer(p[None])[0]
    pred = .5*(pred + infer(p[None, :, ::-1, ::-1])[0, :, ::-1, ::-1])
    pred = pred[:, :h, :w]
    clean = pred*(1+.25*slope*np.maximum(pred, 0))
    strength = float(np.clip(params.denoise, 0, 1))
    detail = float(np.clip(params.detail, 0, 1))
    gain = strength*(1-.14*detail)
    initial = data + .5*gain*np.clip(clean-z, -4*sigma, 4*sigma)
    return _restore_faint(data, initial, shot, params)


def _restore_faint(data, initial, shot, params):
    """Suppress 2-96 px sky mottling while retaining natural micro-grain and gated nebula detail.

    Separating sub-pixel uncorrelated micro-grain (<1.1 px) from meso-scale (2-96 px)
    correlated blotches prevents Siril AutoStretch from hyper-magnifying residual flat-field
    undulations on sparse OIII frames while keeping empty sky completely free of mottling
    and faint nebulae free of waxy over-smoothing.
    """
    detail = float(np.clip(params.detail, 0, 1))
    strength = float(np.clip(params.denoise, 0, 1))
    gain = strength*(1-.14*detail)
    if gain < 1.e-4:
        return initial
    sigma = np.sqrt(.25 + shot*np.maximum(data, 0))
    s_fine = gaussian_filter(initial, (0, 1.1, 1.1), truncate=3.)
    s_wide = gaussian_filter(initial, (0, 7.0, 7.0), truncate=3.)
    struct_snr = gaussian_filter(np.abs(s_fine-s_wide)/sigma, (0, 2.0, 2.0), truncate=3.)
    gate = _smooth((struct_snr-.065)/.24)
    effective = 1-(1-gain)**(1.78-.36*gate)
    den = data+(initial-data)*(effective/gain)
    res = (data-initial)/sigma
    micro = res-gaussian_filter(res, (0, .88, .88), truncate=3.)
    grain_keep = (.085*(1-.45*strength)+.045*detail)*(1-.35*gate)
    out = den+grain_keep*sigma*np.clip(micro, -1.6*gain, 1.6*gain)
    if detail == 0:
        return out
    fine = gaussian_filter(res, (0, .95, .95), truncate=3.)
    wide = gaussian_filter(res, (0, 4.5, 4.5), truncate=3.)
    band = np.clip(fine-wide, -.42*gain, .42*gain)
    return out+.38*gate*detail*sigma*band


def context_pad(params, narrowband):
    # Include the full encoder/decoder, 2-pass 7x7 macro bypass, and gate support in the tile margin.
    return 304 if narrowband else max(80, min(192, int(params.overlap)//16*16))


def denoise(raw, stats, params, infer, report, check, *, narrowband=False):
    if params.denoise <= 0 and (len(raw) == 1 or params.chroma_denoise <= 0):
        return raw
    zero = stats[:, 0, None, None]
    unit = 2*stats[:, 1, None, None]
    shot = stats[:, 2, None, None]/unit
    tile = max(128, min(1024, int(params.tile_size)//16*16))
    pad = context_pad(params, narrowband)
    h, w = raw.shape[1:]
    total = ((w+tile-1)//tile)*((h+tile-1)//tile)
    result = np.empty_like(raw)
    done = 0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            check()
            y0, x0 = max(0, y-pad), max(0, x-pad)
            part = raw[:, y0:y+tile+pad, x0:x+tile+pad]
            data = (part-zero)/unit
            if narrowband:
                clean = _clean_nb(data, shot, params, infer)
            else:
                clean = _clean(data, unit, shot, params, infer)
            cut = np.s_[:, y-y0:y-y0+tile, x-x0:x-x0+tile]
            values = np.clip(clean[cut]*unit+zero, 0, 1)
            values[part[cut] == 0] = 0
            result[:, y:y+tile, x:x+tile] = values
            done += 1
            report(f'NoiseX • {done}/{total}', .12+.84*done/total)
    return result
