"""Scattered-light calibration for the IC 434 RGB integration, in units of 1e-4.

The outer PSF is measured in linear space around the isolated belt star. Inside
the saturated region a separate relative template describes fainter stars.
This is a calibration for this telescope, processing and image scale only.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator


# Radius and RGB surface brightness above sky, in 1e-6 of a normalized FITS unit.
# Smoothed annular medians for the isolated star outside 25 px. The empirical
# inner law for nonsaturated stars is normalized at 30 px.
_PROFILE = np.array([
    [6, 1050000, 1110000, 1420000],
    [10, 303000, 320000, 440000],
    [15, 110000, 121000, 160000],
    [20, 51800, 55800, 70500],
    [25, 29500, 31500, 40400],
    [30, 17400, 19000, 23700],
    [40, 7640, 8160, 10520],
    [50, 4140, 4300, 5650],
    [60, 2535, 2574, 3520],
    [80, 1180, 1186, 1768],
    [100, 686, 695, 1082],
    [120, 445, 462, 733],
    [140, 317, 335, 531],
    [160, 217, 248, 395],
    [180, 164, 188, 297],
    [200, 115, 138, 224],
    [240, 69, 85, 141],
    [300, 41, 51, 82],
    [350, 28, 36, 58],
    [400, 22, 27, 43],
    [500, 11, 14, 22],
    [600, 6, 8, 12],
    [850, 2, 3, 4],
], dtype='f')
_SPLINE = PchipInterpolator(np.log(_PROFILE[:, 0]), np.log(_PROFILE[:, 1:] * .01))
_WINGS = np.exp(_SPLINE(np.log(np.maximum(np.arange(8601) * .1, 6.)))).T.astype('f')


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3 - 2*x)


def _patch(shape, y, x, pad):
    sy = slice(max(0, int(y)-pad), min(shape[0], int(y)+pad+1))
    sx = slice(max(0, int(x)-pad), min(shape[1], int(x)+pad+1))
    r = np.hypot((np.arange(sy.start, sy.stop, dtype='f') - y)[:, None],
                 np.arange(sx.start, sx.stop, dtype='f') - x)
    return sy, sx, r


def _amplitude(rgb, y, x, area):
    # Sample both an inner and an outer annulus, avoiding local sky offsets.
    if area >= 1200:
        # The two stars have nearly identical red wings. The nearer the
        # Flame nebula, the stronger the red background gradient.
        return np.array([1., .973, 1.0] if x < 5700 else [1., 1., 1.], 'f')
    if area >= 500:
        return np.array([.192, .198, .207], 'f')
    ri = 17 if area > 115 else (13 if area > 45 else 9)
    ro = int(ri * 2.35)
    sy, sx, r = _patch(rgb.shape[1:], y, x, ro+5)
    p = rgb[:, sy, sx]
    inner, outer = np.abs(r-ri) < 1.6, np.abs(r-ro) < 3
    def med(q):
        return np.median(q, axis=1)
    diff = med(p[:, inner]) - med(p[:, outer])
    law = _WINGS[:, np.rint(r * 10).astype(int)]
    norm = med(law[:, inner]) - med(law[:, outer])
    # An extended source under the star also has an inward gradient.
    # Bound its contribution using the compact high-intensity footprint.
    amp = (diff / norm).clip(0, .095)
    limit = .00000155 * area**2
    return amp * min(1., limit/max(amp[1], 1e-7))


def wings(rgb):
    """Return the PSF wing field, the unreliable core radii and bright sources."""
    _, h, w = rgb.shape
    # Only bright stars need a separate wing estimate. The CNN sees all
    # smaller stars with the same PSFs as in the locally sampled sky.
    labels, count = ndi.label(rgb[1] > 245)
    sizes = np.bincount(labels.ravel())
    sources = []
    for i, region in enumerate(ndi.find_objects(labels), start=1):
        area = sizes[i]
        if area < 20:
            continue
        sy, sx = region
        if max(sy.stop-sy.start, sx.stop-sx.start) > 2.5 * np.sqrt(area):
            continue
        dy, dx = ndi.center_of_mass(labels[region] == i)
        y, x = dy+sy.start, dx+sx.start
        amp = _amplitude(rgb, y, x, area)
        sources.append((int(area), y, x, amp))
    profile = np.zeros_like(rgb)
    cores = np.zeros((h, w), 'f')
    for area, y, x, amp in sorted(sources, reverse=True):
        strength = float(amp.max())
        if area >= 1200:
            pad, core = 840, 92
        elif area >= 500:
            pad, core = 520, 58
        else:
            pad = int(np.clip(750 * np.sqrt(strength), 28, 260))
            core = np.clip(9 + np.sqrt(strength) * 86, 11, 36)
        sy, sx, r = _patch((h,w), y, x, pad)
        # Hold the PSF constant inside the unreliable region. A hill remains
        # in the input to the network, without a negative hole or a sharp rim.
        rad = np.maximum(r, .70*core)
        f = _WINGS[:, np.rint(np.minimum(rad*10, 8600)).astype(int)]
        f *= amp[:, None, None] * smooth((pad-r)/(.33*pad))
        if area < 500:
            # Fainter stars have a smaller broad blue reflection component.
            f *= (.92-.20*smooth((r-26)/48))
        profile[:, sy, sx] += f
        cores[sy, sx] = np.maximum(cores[sy, sx], smooth((1.92-r/core)/1.14))
    return profile, cores, sources
