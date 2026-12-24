"""Correct remaining anisotropic PSF error and match the noise in occulted areas."""
import numpy as np
from scipy import ndimage as ndi
from .field_optics import _patch, smooth
from .field_joint import _angular_background


def _matched_grain(shape, level, seed):
    # Match RGB cross-correlation and the 1-25 px residual spectrum in sky.
    # No copied nebula patches. The noise is cosmetic and explicitly recorded.
    gen = np.random.default_rng(seed)
    result = np.zeros((3, *shape), 'f')
    for width, amplitude, colour in [(.43, .013, .32), (1.7, .012, .38),
                                     (4.2, .013, .42), (10., .017, .49),
                                     (20., .021, .52)]:
        if min(shape) < width*4:
            continue
        t = gen.standard_normal((4, *shape), dtype='f')
        t = ndi.gaussian_filter(t, (0, width, width), mode='reflect', truncate=3)
        t = (t - t.mean((1,2),keepdims=True)) / np.maximum(t.std((1,2),keepdims=True),1e-6)
        result += (t[0:1] * np.sqrt(1-colour**2) + colour*t[1:]) * amplitude
    return result * np.array([1.28, 1., .92], 'f')[:, None, None] * level


def residual_halos(image, sources):
    """In-place angular correction with bounded contribution from uncertain data."""
    for area, y, x, amp in sorted(sources, key=lambda row: row[0]):
        radius = 17 + 2.9*np.sqrt(area) + 100*np.sqrt(max(amp))
        if area > 1200:
            radius = 212 if x > 5700 else 141
        elif area > 500:
            radius = 155
        elif area > 200:
            radius = 78
        sy, sx, r = _patch(image.shape[1:], y, x, int(1.89*radius)+2)
        p = image[:, sy, sx]
        u = r/radius
        level = np.median(p[1, (u>.85) & (u<1.28)])
        # A reflection nebula has an extended bright centre even after the
        # modelled wings are removed. Keep the radial rise outside the core.
        if np.median(p[1, (u>.42) & (u<.72)]) > 3. and area < 200:
            # Avoid a dip caused by averaging the light of the extended shell
            # into the illuminating star. Continue just the innermost slope.
            ring = np.median(p[:, (r>18) & (r<25)], axis=1)
            outer = np.median(p[:, (r>28) & (r<35)], axis=1)
            inner = np.median(p[:, r<9], axis=1)
            rise = np.maximum(ring-outer, 0)
            delta = np.clip(ring+.6*rise-inner, 0, rise*2)
            p += delta[:, None, None] * smooth((26-r)/20)
            continue
        bg = _angular_background(p, r, y-sy.start, x-sx.start, radius)
        gain = 1 + 1.75*smooth((bg[1] + .05) / 1.3)
        # Estimate eccentric residuals as functions of both radius and angle.
        # Match the uncertainty band to the local brightness and colour.
        err = p - bg
        noise = _matched_grain(r.shape, gain, int(y)*10000+int(x))
        limit = (.057 + .20*smooth((bg[1]+.025)/.95))[None]
        if area > 1200 and x < 5700:
            limit = limit * 2.
        bounded = limit * np.tanh(err/limit)
        keep = smooth((u-.53)/.78)
        correction = bg + keep * bounded
        weight = smooth((1.74-u)/.89)
        p += (correction-p)*weight + noise*weight*(1-keep**2)**.5
    return image
