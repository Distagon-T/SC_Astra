"""Linear IC434 processing recipe. Run python -m sc_astro_siril.ic434 --help."""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
import torch

from .field_halo import residual_halos
from .field_optics import wings
from .field_refine import blur, lum, ramp, refine
from .field_rgb import estimate, pedestal


def reduce_flux(y):
    """Shared RGB multiplier. Suppress broad wings and gently contract stellar PSFs."""
    local_peak = blur(y.pow(3), 2.35).clamp_min(1e-21).pow(1/3)
    relative = (y / (1.75*local_peak)).clamp(0, 1)
    # Small FWHM change in linear light. Attenuate diffuse scatter using
    # local concentration without changing hue or subtracting nearby sky.
    wide = blur(y, 4.5)
    concentration = ramp((y/(wide+.04)-.83)/1.78)
    return .046 + .74 * relative.pow(.56) * concentration


@torch.inference_mode()
def star_layers(raw, initial, diffuse, stars, wing, device='cuda'):
    orig = np.empty_like(stars)
    reduced = np.empty_like(stars)
    h,w = raw.shape[1:]
    for y in range(0, h, 576):
        start = max(y-48, 0)
        def part(a):
            return torch.from_numpy(np.array(a[:, start:y+624], dtype='f', copy=True)).to(device)
        src, prev, bg, s, halo = map(part, (raw, initial, diffuse, stars, wing))
        s = (s + (prev-bg)*ramp(lum(s)/.35)).clamp_min(0)
        level = lum(s)
        # Smooth the low-contrast flux, never the bright stellar peak. Avoid
        # chromatic fringes by averaging RGB ratios over the point spread.
        soft = blur(s, .85)
        wide = blur(s, 1.9)
        local = lum(wide)
        sig = (.105 + .02*level).sqrt()
        peak = ramp((level-local-.3*sig)/(sig*4.0))
        peak = torch.maximum(peak, ramp((level-35)/120))
        core = torch.lerp(soft, s, peak)
        background = torch.lerp(wide, core, ramp((level-local).abs()/(2.7*sig)+.12))
        quiet = ramp((lum(halo)-.25)/2)
        core = torch.lerp(core, background, quiet*(1-peak))
        # The compact profile is measured on all three filters together.
        mix = blur(core, 1.32)
        colour = mix / lum(mix).clamp_min(.00001)
        core = torch.lerp(lum(core)*colour, core, .12+.88*ramp((level-4)/100))
        core = torch.lerp(core, (src-bg).clamp_min(0), ramp((level-125)/250))
        # Preserve nonnegative signal. Apply the shrink factor equally to RGB.
        small = core * reduce_flux(lum(core))
        for a, b in [(core, orig), (small, reduced)]:
            b[:, y:y+576] = a[:, y-start:y-start+576].cpu().numpy()
    return orig, reduced


def write_product(path, data, hdr, logs):
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite pixels in {path}')
    header = hdr.copy()
    header['FILENAME'] = path.name
    for k in ('MIPS-FLO', 'MIPS-FHI', 'DATAMIN', 'DATAMAX'):
        header.pop(k, None)
    for line in logs:
        header.add_history(line)
    fits.writeto(path, np.ascontiguousarray(data[..., ::-1, :], dtype='f'),
                 header=header, checksum=True, overwrite=False)
    print(path, float(data.min()), float(data.max()), flush=True)


def save_products(out, header, zero, d, s, small):
    out.mkdir(exist_ok=True, parents=True)
    logs = ['SC Astro IC434 / linear RGB / independent FieldNet 7750',
            'Empirical RGB wings and directional residual correction.',
            'Occluded cores estimated. Local cosmetic noise spectrum matched.',
            'No narrowband signal mixed into the RGB data.']
    sky = zero + d * 1e-4
    full = s * 1e-4
    reduced = small * 1e-4
    for name, img in [('starless', sky), ('stars', full), ('denoised', sky+full),
                      ('stars_reduced', reduced), ('recombined', sky+reduced)]:
        write_product(out/f'RGB_{name}.fit', img, header, logs+['Linear output: '+name])


def run(source, out, weights, device='cuda'):
    img, header = fits.getdata(source, header=True)
    if img.shape != (3, 5392, 8121) or '434' not in header.get('OBJECT', ''):
        raise ValueError('Optical profile only calibrated on the IC 434 RGB integration')
    img = img[:, ::-1].astype('f')
    if not np.isfinite(img).all():
        raise ValueError('FITS has invalid samples')
    zero = pedestal(img)
    raw = (img - zero) * 1e4
    del img
    profile, core, sources = wings(raw)
    net = estimate(raw-profile, weights, device)
    initial, stars = refine(raw, net, profile, core, device)
    del net, core
    sky = residual_halos(initial.copy(), sources)
    full, small = star_layers(raw, initial, sky, stars, profile, device)
    save_products(out, header, zero, sky, full, small)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--weights', type=Path, default=Path('models/field_rgb_ic434_detail.pt'))
    args = parser.parse_args()
    run(args.source, args.output, args.weights, args.device)
