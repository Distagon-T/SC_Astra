"""Local scatter and texture estimates for the obscured part of bright PSFs."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from .field_joint import _angular_background, _smooth


def _scatter(p, u, cy, cx, radius):
    # Compare azimuthal sectors to their own outer sky. A one-sided
    # nebula or a linear sky gradient should not define the stellar floor.
    t = np.arange(96)[:, None] * (2*np.pi/96)
    r = np.linspace(1.65, 5.8, 96)
    coords = [cy+radius*np.sin(t)*r, cx+radius*np.cos(t)*r]
    valid = ((coords[0][:, -1] >= 0) & (coords[1][:, -1] >= 0)
             & (coords[0][:, -1] < u.shape[0]) & (coords[1][:, -1] < u.shape[1]))
    if valid.sum() < 36:
        return p
    for plane in p:
        values = map_coordinates(plane, coords, order=1)[valid]
        values = gaussian_filter1d(values, 2.8, axis=1)
        diff = values-np.median(values[:, -12:], axis=1, keepdims=True)
        low, mid, high = np.percentile(diff, (20, 50, 80), axis=0)
        positive = _smooth(mid/(.48*(high-low)+.045))
        curve = gaussian_filter1d(np.maximum(mid, 0)*positive, 3)
        curve *= _smooth((5.8-r)/1.4)
        plane -= np.interp(u, r, curve)
    return p


def _texture(p, base, u, radius, outer, broad):
    # Translate high-pass samples from multiple independent surrounding
    # directions. Taper donors near other bright sources. L2 normalization
    # preserves noise power across the join, including RGB covariance.
    high = p-base
    sigma = np.maximum(.015, 1.4826*np.median(abs(high[:, outer]), axis=1)[:, None, None])
    valid = _smooth((u-2.35)/.65)*_smooth((5.65-u)/.6)
    clip = np.max(abs(high)/sigma, axis=0)
    valid *= _smooth((5-clip)/1.8)
    if broad:
        # The middle frequencies remain visible after denoising. Estimate
        # that band only from outer samples, excluding the bright core.
        skip = max(1, int(radius/12))
        weight = valid[::skip, ::skip]
        sigma_mid = .64*radius/skip
        small = base[:, ::skip, ::skip]
        envelope = gaussian_filter(small*weight, (0, sigma_mid, sigma_mid))
        norm = gaussian_filter(weight, sigma_mid)
        envelope /= np.maximum(norm, 1e-5)
        coords = np.indices(u.shape, dtype='f')/skip
        mid = base-np.stack([map_coordinates(ch, coords, order=1, mode='nearest')
                             for ch in envelope])
        # Limit transfer of coherent nebular ridges into the hidden area.
        scale = np.median(abs(mid[:, outer]), axis=1)[:, None, None]
        trust = 1-_smooth((scale-.055)/.20)
        high += broad*trust*.105*np.tanh(mid/.105)
    power = np.zeros_like(u)
    donor = np.zeros_like(p)
    for k in range(6):
        theta = k*np.pi/3
        shift = (round(3.65*radius*np.sin(theta)), round(3.65*radius*np.cos(theta)))
        w = np.roll(valid, shift, (0, 1))
        donor += w*np.roll(high, shift, (1, 2))
        power += w*w
    return donor/np.sqrt(np.maximum(power, .25))


def repair_halo(data, stars, y, x, radius, unit, amount):
    """Repair the hidden core, preserving measurable structures in the wings."""
    pad = int(5.9*radius)+2
    top, left = max(0, int(y)-pad), max(0, int(x)-pad)
    region = np.s_[:, top:int(y)+pad+1, left:int(x)+pad+1]
    a, s = data[region], stars[region]
    cy, cx = y-top, x-left
    r = np.hypot(np.arange(a.shape[1], dtype='f')[:, None]-cy,
                 np.arange(a.shape[2], dtype='f')-cx)
    u = r/radius
    outer = (u > 3.) & (u < 4.75)
    if outer.sum() < 512:
        return False
    p = (a-s)/unit
    original = p.copy()
    # Only extended, strongly saturated stars warrant fitting a second
    # broad scattered-light pedestal. Preserve smaller reflection nebulae.
    broad = _smooth((radius-35)/32)
    if broad:
        p += broad*(_scatter(p.copy(), u, cy, cx, radius)-p)
    scale = max(1.8, .105*radius)
    base = gaussian_filter(p, (0, scale, scale), truncate=3)
    grain = _texture(p, base, u, radius, outer, broad)
    # Continue a coherent diffuse peak under an embedded star with a
    # bounded inward slope and zero radial derivative at the centre.
    shoulder = (u > 1.26) & (u < 1.51)
    edge = (u > 1.82) & (u < 2.12)
    if not shoulder.any() or not edge.any():
        return False
    inner = np.median(base[:, shoulder], axis=1)[:, None, None]
    outer_level = np.median(base[:, edge], axis=1)[:, None, None]
    floor = np.median(base[:, outer], axis=1)[:, None, None]
    rise = np.maximum(0., np.minimum(inner-outer_level, outer_level-floor))
    nebula = _smooth((rise-.42)/1.45)*(1-broad)
    bg = _angular_background(base, r, cy, cx, radius*(2.06+.30*broad))
    # A narrowband filter ghost can put the nominal boundary inside
    # the reflection itself. Only extend the fit where the more distant
    # boundary is quiet, keeping the near boundary on bright filaments.
    remote = 0.
    if len(p) == 1 and radius > 46:
        quiet_band = (u > 3.85) & (u < 4.75)
        if quiet_band.sum() > 512:
            lo, hi = np.percentile(base[0, quiet_band], [10, 90])
            remote = _smooth((radius-46)/10)*(1-_smooth((hi-lo-.77)/.53))
            if remote:
                far = _angular_background(base, r, cy, cx, radius*3.68)
                bg += remote*(far-bg)
    if nebula.max() > 0:
        peak = _angular_background(base, r, cy, cx, radius*1.16)
        peak += rise*np.clip(1-(u/1.40)**2, 0, 1)
        bg += nebula*(peak-bg)
    # Large-scale gradients, structure and grain have different recovery
    # radii. Retain measured coherent detail sooner in structured regions.
    deviation = base-bg
    spread = np.median(abs(deviation[:, outer]), axis=1)[:, None, None]
    quiet = 1-_smooth((spread-.13)/.48)
    limit = .09+.6*np.minimum(spread, 1)
    follow = limit*np.tanh(deviation/limit)*_smooth((u-.97)/1.2)
    follow *= 1-remote
    mix = _smooth((2.72+broad*(.18+.72*quiet)-u)/(1.30+broad*(.04+.42*quiet)))
    mix += nebula*(_smooth((1.48-u)/.78)-mix)
    if remote:
        mix += remote*(_smooth((4.55-u)/1.34)-mix)
    low = base+mix*(follow-deviation)
    w = _smooth((2.49+.37*broad-u)/(1.26+.38*broad))
    w = w + nebula*(_smooth((1.48-u)/.78)-w)
    if remote:
        w += remote*(_smooth((4.-u)/1.20)-w)
    detail = (w*grain+(1-w)*(p-base))/np.sqrt(w*w+(1-w)**2)
    strength = 1-(1-_smooth(amount/.65))*_smooth((u-.6)/1.6)
    s[:] = np.clip(s+(original-low-detail)*unit*strength, 0, a)
    return True


def _limit_annular_deficit(data, layer, y, x, radius, sigma):
    """Return excess faint wing flux to the sky when its profile dips.

    Positive-only stellar residuals can select just the positive half of
    the noise distribution. Measure that deficit over whole annuli and
    return at most what was removed, without replacing the local texture.
    """
    extended = radius > 46
    extent = int((5.1 if extended else 3.9)*radius)+2
    iy, ix = int(y), int(x)
    if min(iy, ix, len(data)-iy-1, data.shape[1]-ix-1) < extent:
        return
    sl = np.s_[iy-extent:iy+extent+1, ix-extent:ix+extent+1]
    s = layer[sl]
    axis = np.arange(-extent, extent+1, dtype='f')
    r = np.hypot(axis[:, None]+(iy-y), axis+(ix-x))
    idx = np.rint(r).astype(np.int32).ravel()
    sky = (data[sl]-s)/sigma
    if extended:
        # Independent sky and observed grain can be clipped asymmetrically
        # where the halo becomes optically thin. Measure the mean lost on
        # both sides of that transition. Do not flatten structured emission.
        near = (r>1.1*radius) & (r<1.65*radius)
        far = (r>3.9*radius) & (r<4.35*radius)
        low = gaussian_filter(sky, max(3., .10*radius))
        if any(np.ptp(np.percentile(low[ring], [10, 90])) > 1.6 for ring in (near, far)):
            return
        left, right = np.mean(low[near]), np.mean(low[far])
        ref = left+(right-left)*_smooth((r/radius-1.375)/2.75)
    else:
        ref = np.median(sky[(r>2.95*radius) & (r<3.85*radius)])
    smooth = max(1.7, .17*radius)
    def radial(a):
        bins = np.bincount(idx, weights=a.ravel())
        return gaussian_filter1d(bins, smooth)
    count = gaussian_filter1d(np.bincount(idx).astype(float), smooth)
    deficit = radial(np.clip(ref-sky, -2.8, 2.8))/np.maximum(count, 1.)
    # Ignore marginal excursions. Protect cores and overlapping stars.
    repay = np.minimum(s/sigma, 2.8)
    available = radial(repay)/np.maximum(count, 1.)
    bias = .012 if extended else .035
    gain = np.clip((deficit-bias)/np.maximum(.025, available), 0, 1)
    norm = np.arange(len(gain))/radius
    if extended:
        gain *= _smooth((norm-1.28)/.6)*_smooth((4.32-norm)/.6)
    else:
        gain *= _smooth((norm-.5)/.65)*_smooth((3.45-norm)/.86)
    s[:] = np.maximum(s-sigma*repay*np.interp(r, np.arange(len(gain)), gain), 0)


def _remove_diffuse_reflection(data, layer, y, x, radius, sigma, amount):
    """Fit the residual pedestal and first angular harmonic in quiet sky.

    Filter reflections can extend far beyond a compact, narrowband PSF.
    A local sky gradient is removed from the fit, never from the field.
    Reject solutions on asymmetric or strongly structured emission.
    """
    extent = int(np.clip(10*radius, 180, 425))
    iy, ix = int(y), int(x)
    if min(iy, ix, len(data)-iy-1, data.shape[1]-ix-1) < extent:
        return
    sl = np.s_[iy-extent:iy+extent+1, ix-extent:ix+extent+1]
    s = layer[sl]
    sky = (data[sl]-s)/sigma
    axis = np.arange(-extent, extent+1, dtype='f')
    dy, dx = axis[:, None]+(iy-y), axis+(ix-x)
    r = np.hypot(dy, dx)
    outer = (r>.8*extent) & (r<.98*extent)
    ref = np.median(sky[outer])
    if ref < 2:
        return
    # Sector averages on all pixels are less sensitive to shot noise than
    # sparse spoke samples. Fit only broad, azimuthally coherent light.
    sectors = 24
    az = np.arctan2(dy, dx)
    k = ((az+np.pi)*(sectors/(2*np.pi))).astype(int)%sectors
    n = int(r.max())+2
    bins = (k*n+r.astype(int)).ravel()
    def accum(values=None):
        z = np.bincount(bins, weights=values, minlength=sectors*n)
        return gaussian_filter1d(z.reshape(sectors, n).astype(float), max(5., .032*extent), axis=1)
    q = accum(np.clip(sky-ref, -3.5, 3.5).ravel())/np.maximum(1., accum())
    boundary = np.median(q[:, int(.8*extent):int(.97*extent)], axis=1)
    radial = np.arange(n)/(.885*extent)
    q -= boundary[:, None]*radial
    mid = np.median(q, axis=0)
    dispersion = np.median(abs(q-mid), axis=0)
    sample = slice(int(.16*extent), int(.51*extent))
    amplitude = np.median(mid[sample])
    spread = max(np.median(dispersion[sample]), np.std(boundary)*.5)
    trust = _smooth((amplitude-.055)/.125)*(1-_smooth((spread-.095)/.21))
    trust *= 1-_smooth((amplitude-.81)/.60)
    if trust <= 0:
        return
    t = (np.arange(sectors)+.5)*(2*np.pi/sectors)-np.pi
    a = np.maximum(0, mid)
    first = 2*np.mean(np.clip(q-mid, -.38, .38)*np.exp(1j*t[:, None]), axis=0)
    first *= _smooth(radial/.26)
    a[:int(radius)] = a[int(radius)]
    b = np.arange(n)
    excess = (np.interp(r, b, a) + (np.interp(r, b, first.real)*dx
              + np.interp(r, b, first.imag)*dy)/np.maximum(r, 1.))
    taper = _smooth((.96-r/extent)/.25)
    s[:] = np.minimum(data[sl], s+np.maximum(excess, 0)*taper*sigma*trust*_smooth(amount/.8))


def balance_mono_wings(data, layer, profiles, sigma, amount, check):
    """Adjust only the star layer, leaving the source and total flux intact."""
    for i, (y, x, _, _, radius) in enumerate(profiles):
        if i % 64 == 0:
            check()
        if radius < 40:
            _limit_annular_deficit(data, layer, y, x, radius, sigma)
    for y, x, _, _, radius in profiles:
        if radius >= 18:
            check()
            _remove_diffuse_reflection(data, layer, y, x, radius, sigma, amount)
        if radius > 46:
            _limit_annular_deficit(data, layer, y, x, radius, sigma)
