"""Evaluate the existing mono models and repair bright-source residuals."""
import argparse
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

from .field_refine import blur, fill, ramp
from .ic434 import reduce_flux, write_product
from .processors import NoiseXParams, StarXParams, run_noisex, run_starx


def infer_mono(data, channel):
    d, ni = run_noisex(data, NoiseXParams(denoise=.89, detail=.20, filter_override=channel))
    s, _, si = run_starx(d, StarXParams(generate_stars=False, protect_hii_knots=0.,
                                      halo_suppression=.18, filter_override=channel))
    if not ni['weights_loaded'] or not si['weights_loaded']:
        raise RuntimeError('Install NoiseX and StarX mono weights before processing')
    return d, s


@torch.inference_mode()
def post_mono(raw, denoised, sky, device='cuda'):
    """Linear mono. Preserve original high-signal cores. Fill small residual rings."""
    h,w = raw.shape
    mad = np.median(np.abs(np.diff(raw[::9], axis=1)))
    outputs = [np.empty_like(raw) for i in range(3)]
    for start in range(0,h,768):
        i = max(start-160,0)
        def section(x):
            return torch.from_numpy(np.array(x[None, i:start+928], dtype='f', copy=True)).to(device)
        x, d, n = map(section, (raw, denoised, sky))
        star = (d-n).clamp_min(0)
        peak = star / mad
        core = ramp(blur(ramp((peak-7)/14), 3)*4.5)
        core = torch.maximum(core, ramp(blur(ramp((peak-50)/125), 7)*6.5))
        core = torch.maximum(core, ramp(blur(ramp((peak-360)/500), 17)*9.))
        diffuse = fill(n, 1-core)
        # Modest local contrast in dust and ionization fronts. Avoid star signal.
        band = diffuse-blur(diffuse,2.3)
        gain = ramp(blur(band.abs(),3.)/(mad*.7))
        diffuse += .23 * band * gain
        diffuse = torch.where(x == 0, 0., diffuse)
        # Retain the bright end of the input PSF instead of a clipped inverse MTF.
        d = torch.lerp(d, x, ramp((peak-6)/27))
        full = (d-diffuse).clamp_min(0)
        full *= ramp(peak/.68)
        reduced = full * reduce_flux(full / (2.8*mad))
        for q, b in zip((diffuse, full, reduced), outputs):
            b[start:start+768] = q[0,start-i:start-i+768].cpu().numpy()
    return outputs


def save_mono(data, header, channel, output):
    output.mkdir(exist_ok=True, parents=True)
    d, s, t = data
    logs = [f'SC_Astra {channel} / NoiseX NB v1 and StarX NB v2.',
            'Soft core repair. Original bright cores preserved for recomposition.']
    for label, img in [('denoised',d+s), ('starless',d), ('stars',s), ('recombined',d+t)]:
        write_product(output / f'{channel}_{label}.fit', img, header, logs+['Linear output: '+label])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('channel', choices=('Ha','SII','OIII'))
    p.add_argument('output', type=Path)
    args = p.parse_args()
    a, hdr = fits.getdata(args.input, header=True)
    a = a.astype('f').squeeze()
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Expected one finite monochrome plane')
    den, sl = infer_mono(a, args.channel)
    layers = post_mono(a[::-1], den[::-1], sl[::-1])
    save_mono(layers, hdr, args.channel, args.output)
