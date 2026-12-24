"""Joint linear-field inference, in units of twice each plane's measured noise.

No sky coordinates, catalogue, filter gain, known target or exposure required.
The network predicts three diffuse planes and a shared stellar support estimate.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import (find_objects, gaussian_filter,
                           label, map_coordinates)


def _smooth(v):
    u = np.clip(v, 0., 1.)
    return u*u*(3-2*u)


def measure_field(image):
    """Estimate sky, sigma and shot variance from sparse, contiguous row segments."""
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[0] not in (1, 3):
        a = np.moveaxis(a, -1, 0)
    scale = np.iinfo(a.dtype).max if a.dtype.kind == 'u' else 1.
    result = []
    for ch in a:
        rows = ch[::max(1, ch.shape[0]//128)].astype('f')/scale
        values = rows[np.isfinite(rows) & (rows > 0)]
        if not values.size:
            result.append((0, 1e-6, 0))
            continue
        sky = np.median(values)
        width = min(rows.shape[1], 64)
        b = rows[:, :rows.shape[1]//width*width].reshape(-1, width)
        b = b[np.all((b > 0) & np.isfinite(b), axis=1)]
        sigma = 0.
        slope = 0.
        if len(b) and width >= 8:
            loc = np.median(b, axis=1)
            diff = b[:, 2:]-b[:, :-2]
            scatter = np.median(abs(diff-np.median(diff, axis=1, keepdims=True)), axis=1)*1.04836
            low = loc <= sky
            sigma = float(np.median(scatter[low if low.any() else slice(None)]))
            # Avoid assigning sharp structure to photon noise. Use the lower
            # quartile of measured variances in sufficiently bright patches.
            hi = loc > sky+4*sigma
            if sigma > 0 and hi.sum() >= 12:
                var = (scatter[hi]**2-sigma**2)/(loc[hi]-sky)
                slope = float(np.clip(np.percentile(var, 30), 0, .5*sigma))
        floor = max(1e-7, float(np.percentile(values, 90)-np.percentile(values, 10))/500,
                    .5/scale if scale > 1 else 0)
        result.append((sky, max(sigma, floor), slope))
    return np.asarray(result, dtype='f')


def _wings(raw, zero, unit, amount, check):
    """Measure the radial component coherent across azimuths around compact peaks.

    Only the smooth excess over the outer sky is subtracted. No replacement
    of pixels inside a disk. Reject wide diffuse maxima and elongated ridges.
    """
    if amount <= 0 or min(raw.shape[1:]) < 64:
        return []
    h, w = raw.shape[1:]
    coarse = np.mean((raw[:, ::2, ::2]-zero)/unit, axis=0)
    lbl, _ = label(coarse > 55)
    yy = np.arange(80)*2*np.pi/80
    cos, sin = np.cos(yy)[:, None], np.sin(yy)[:, None]
    profiles = []
    for i, region in enumerate(find_objects(lbl), 1):
        if i % 100 == 0:
            check()
        if region is None:
            continue
        hh, ww = (sl.stop-sl.start for sl in region)
        if max(hh, ww) > 54 or max(hh, ww) > 2.6*min(hh, ww):
            continue
        patch = coarse[region]
        peak = patch.max()
        if peak < 100:
            continue
        py, px = np.nonzero((lbl[region] == i) & (patch >= .75*peak))
        if not len(px):
            continue
        cy, cx = 2*(region[0].start+py.mean()), 2*(region[1].start+px.mean())
        radius = min(384, int(52+1.7*np.sqrt(peak)+3*max(hh, ww)), min(h, w)//2)
        r = np.arange(0, radius+1, 2, dtype='f')
        ys, xs = cy + sin*r, cx + cos*r
        good = (xs[:, -1]>=0)&(xs[:, -1]<w)&(ys[:, -1]>=0)&(ys[:, -1]<h)
        if good.sum() < 32:
            continue
        polar = np.stack([map_coordinates(ch, [ys[good], xs[good]], order=1)
                          for ch in raw])
        polar = (polar-zero)/unit
        low, mid, high = np.percentile(polar, [33, 50, 75], axis=1)
        falloff = high.mean(0)
        half = np.flatnonzero(falloff < .45*peak)
        if not len(half) or r[half[0]] > min(42, .32*radius):
            continue
        if r[half[0]] > 10 and raw[:, round(cy), round(cx)].max() < .95:
            # Integration and flat-field correction move the saturation
            # plateau below the nominal white point. Require both a broad
            # flat top and a steep roll-off in multiple azimuths, so a
            # diffuse knot with a similar width is still rejected.
            half_bin = int(half[0])
            top = low[:, :1+half_bin//2].mean(0).min()
            shoulder = falloff[min(len(r)-1, 2*half_bin)]
            if peak < 400 or top < .875*peak or shoulder > .13*peak:
                continue
        # Cap the amplitude near the core. The network handles the PSF itself.
        inner = int(max(5, half[0]+3))
        sky = np.median(mid[:, -max(4, len(r)//6):], axis=1, keepdims=True)
        # A nearby bright halo or gradient can bias the outer annulus.
        # Bound the subtraction by the actual local radial decline. Never
        # convolve a saturated peak into the faint surrounding samples.
        outside = mid[:, np.minimum(np.arange(len(r))*2, len(r)-1)]
        profile = np.minimum(mid-sky, (mid-outside)*1.25)
        # Keep narrow bright reflection nebulae. Limit the stellar wing by
        # the steep component at the first reliable annuli. A flat pedestal
        # cancels from this difference even if the outer field is dark.
        anchor = mid[:, inner]-mid[:, min(len(r)-1, round(1.65*inner))]
        envelope = 1.62*anchor[:, None]*(np.maximum(1., r/r[inner])**-2.45)
        profile = np.minimum(profile, envelope)
        coherent = _smooth((profile+.32)/(.58*(high-low)+.25))
        profile = np.maximum(profile, 0)*coherent*_smooth(profile/.45)
        # Saturated pixels have unreliable colour and dispersion. Exclude
        # them before enforcing a non-increasing profile on each plane.
        profile[:, :inner] = profile[:, inner:inner+1]
        profile = np.minimum.accumulate(profile, axis=1)
        size = max(hh, ww)
        # Small PSFs are affected most by registration and sampling error.
        confidence = .91+.06*_smooth((size-6)/12)
        profile *= confidence*_smooth((radius-r)/(.28*radius))*(1-(1-amount)**2)
        core = min(.39*radius, 6 + size*1.62 + max(0, size-12)*.35)
        stop = min(len(r), 2+np.flatnonzero(np.r_[True, profile.max(0)>0])[-1])
        profiles.append((cy, cx, r[:stop], profile[:, :stop].astype('f'), core))
    return profiles


def _render(profiles, shape, y, x):
    wing = np.zeros(shape, 'f')
    _, h, w = shape
    for cy, cx, radii, lines, _ in profiles:
        radius = int(radii[-1])
        ymin, ymax = max(y, int(cy)-radius), min(y+h, int(cy)+radius+1)
        xmin, xmax = max(x, int(cx)-radius), min(x+w, int(cx)+radius+1)
        if ymin >= ymax or xmin >= xmax:
            continue
        rr = np.hypot((np.arange(ymin, ymax)-cy)[:, None], np.arange(xmin, xmax)-cx)
        for dst, curve in zip(wing, lines):
            # A neighbour can be present in both measured profiles. Do not
            # subtract that shared light twice in the overlap.
            local = dst[ymin-y:ymax-y, xmin-x:xmax-x]
            np.maximum(local, np.interp(rr, radii, curve), out=local)
    return wing


def _angular_background(p, r, y, x, radius):
    # Fourier continuation of robust sector samples. The low orders follow
    # gradients through the core. Higher orders die off towards the origin.
    t = np.arange(72) * (np.pi * 2 / 72)
    v = np.linspace(1.01, 1.37, 17)[:, None] * radius
    coords = np.array([y + v*np.sin(t), x + v*np.cos(t)])
    samples = np.stack([ndi.map_coordinates(ch, coords, order=1, mode='reflect') for ch in p])
    boundary = np.median(samples, axis=1)
    boundary = .72*boundary + .28*ndi.median_filter(boundary, (1, 5), mode='wrap')
    alpha = np.fft.rfft(boundary, axis=1)/len(t)
    u = (np.arange(r.shape[1], dtype='f')-x)[None, :]
    v = (np.arange(r.shape[0], dtype='f')-y)[:, None]
    w = (u+1j*v)/np.maximum(r, radius*1.14)
    out = np.zeros_like(p) + alpha[:, 0].real.astype('f')[:, None, None]
    z = w
    for i in range(1, 13):
        out += 2*(alpha[:, i, None, None]*z).real
        z = w*z
    return out


def _repair_cores(den, stars, profiles, unit, check, amount=.85):
    """Limit neural errors over saturated cores using angular continuation.

    The uncertain footprint is derived from the bright component, independently
    of the much larger measured scattering radius. Preserve the variation in
    the surrounding nebula, tapering back to measured samples at the rim.
    """
    from .field_aureole import repair_halo

    for i, (y, x, _, _, radius) in enumerate(sorted(profiles, key=lambda p: p[-1])):
        if i % 100 == 0:
            check()
        if radius >= 13 and repair_halo(den, stars, y, x, radius, unit, amount):
            continue
        size = int(2*radius)+2
        top, left = max(0, int(y)-size), max(0, int(x)-size)
        region = np.s_[:, top:int(y)+size+1, left:int(x)+size+1]
        d, s = den[region], stars[region]
        p = d-s
        cy, cx = y-top, x-left
        r = np.hypot(np.arange(p.shape[1], dtype='f')[:, None]-cy,
                     np.arange(p.shape[2], dtype='f')-cx)
        bg = _angular_background(p, r, cy, cx, radius*1.48)
        limit = .18*unit + np.abs(bg-gaussian_filter(bg, (0, 2., 2.)))*1.5
        weight = _smooth((1.8-r/radius)/1.05)
        keep = _smooth((r/radius-.23)/.85)
        guess = bg+limit*np.tanh((p-bg)/limit)*keep
        # Transfer high-pass samples from outside compact cores. A short,
        # feathered transition avoids flattened circular patches on raw skies.
        high = p-gaussian_filter(p, (0, 1.55, 1.55))
        shift = round(1.85*radius)
        donor = (np.roll(high, shift, 1)+np.roll(high, shift, 2))*.7071
        guess += np.clip(donor, -1.35*unit, 1.35*unit)*_smooth((1.53-r/radius)/.72)
        s[:] = np.clip(s+(p-guess)*weight, 0, d)


def _predict(values, infer, ensemble):
    c, h, w = values.shape
    t = np.arcsinh(values*.5).clip(-3, 8)
    if c == 1:
        t = np.broadcast_to(t, (3, h, w))
    t = np.pad(t, ((0, 0), (0, -h % 16), (0, -w % 16)), mode='reflect')
    p = infer(t[None])[0]
    if ensemble:
        p = (p + infer(t[None, :, ::-1, ::-1])[0, :, ::-1, ::-1])*.5
    p = p[:, :h, :w]
    sky = p[:3] if c == 3 else np.mean(p[:3], axis=0, keepdims=True)
    return 2*np.sinh(sky.clip(-3, 6)), 2*np.sinh(p[3:4].clip(0, 8))


def _stellar_layer(raw, wing, sky, flux, shot, guard):
    """Blend measured detail back by confidence, sharing support across colours."""
    data = raw-wing
    blur = lambda v, s: gaussian_filter(v, (0, s, s), truncate=3)
    sigma = np.sqrt(.25+shot*np.maximum(sky+wing, 0))
    # Restrict predictions to the local intensity range away from stars.
    support = _smooth((flux-.035)/(.30+guard*.28))
    core = _smooth((flux-1)/4)
    contrast = np.mean((data-sky)/sigma, axis=0, keepdims=True)
    support *= core + (1-core)*_smooth((contrast+.8)/1.35)
    # Reject stellar samples from the residual. Normalized convolution keeps
    # measured small-scale structure outside cores, including in bright gas.
    trust = (1-support)**2
    resid = np.clip(data-sky, -3*sigma, 3*sigma)*trust
    detail = .15
    correction = blur(resid, 1.35)/np.maximum(.16, blur(trust, 1.35))
    smooth = blur(sky, 2.2)
    edge = _smooth(blur(abs(sky-smooth)/sigma, 2.)/.52)
    restored = sky + correction*(.22+.60*edge+.16*detail)
    restored += (sky-smooth)*(.08+.34*detail)*edge*(1-core)
    # Direct stellar samples retain original colours and saturated peaks.
    residual = np.maximum(data-restored, 0)
    return wing + support*residual


def separate(raw, stats, sp, infer, report, check):
    """Process CHW floats tile by tile. Bound peak memory on full-frame integrations."""
    zero = stats[:, 0, None, None]
    unit = 2*stats[:, 1, None, None]
    shot = stats[:, 2, None, None]/unit
    halo = float(np.clip(sp.halo_suppression, 0, 1))
    guard = float(np.clip(sp.protect_hii_knots, 0, 1))
    profiles = _wings(raw, zero, unit, halo, check)
    report('FieldNet • PSF profiles {}'.format(len(profiles)), .12)
    tile = max(128, min(1024, int(sp.tile_size)//16*16))
    pad = 128 if sp.large_overlap else 80
    h, w = raw.shape[1:]
    total = ((w+tile-1)//tile)*((h+tile-1)//tile)
    stars = np.empty_like(raw)
    done = 0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            check()
            y0, x0 = max(0, y-pad), max(0, x-pad)
            part = raw[:, y0:y+tile+pad, x0:x+tile+pad]
            values = (part-zero)/unit
            wing = _render(profiles, part.shape, y0, x0)
            bg, flux = _predict(values-wing, infer, sp.large_overlap)
            s = _stellar_layer(values, wing, bg, flux, shot, guard)
            cut = np.s_[:, y-y0:y-y0+tile, x-x0:x-x0+tile]
            target = np.s_[:, y:y+tile, x:x+tile]
            stars[target] = np.minimum(s[cut]*unit, part[cut])
            done += 1
            report(f'FieldNet • {done}/{total}', .12+.84*done/total)
    _repair_cores(raw, stars, profiles, unit, check, halo)
    if len(raw) == 1 and profiles:
        from .field_aureole import balance_mono_wings
        balance_mono_wings(raw[0], stars[0], profiles, float(unit[0, 0, 0])*.5, halo, check)
    check()
    return stars, len(profiles)


def contraction(stars):
    """Common multiplicative endpoint. Suppress PSF wings more than cores."""
    h, w = stars.shape[-2:]
    out = np.empty((h, w), 'f')
    for y in range(0, h, 768):
        y0 = max(0, y-20)
        lum = stars[:, y0:y+788].mean(axis=0)
        peak = np.cbrt(gaussian_filter(lum**3, 2.35))
        ratio = np.clip(lum/np.maximum(1.75*peak, 1e-12), 0, 1)
        wide = gaussian_filter(lum, 4.5)
        gate = _smooth((lum/np.maximum(wide, 1e-12)-.83)/1.78)
        # At a clipped plateau local concentration peaks on the rim. Keep
        # the flat-topped core at least as bright to avoid annular stars.
        factor = .046 + .74*np.maximum(ratio**.56*gate, _smooth((lum-.18)/.58))
        out[y:y+768] = factor[y-y0:y-y0+768]
    return out


def compose(sky, stars, factor, strength, unscreen=False):
    """Inputs are normalized CHW. The factor is independent of slider position."""
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Shrink strength must be in [0, 1]')
    restored = stars * (1-strength*(1-factor))
    if unscreen:
        restored *= 1-sky
    return (sky+restored).clip(0, 1)
