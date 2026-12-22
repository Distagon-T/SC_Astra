"""Spatially-Varying Elliptical Moffat PSF Field Estimator & Forward Aberration Kernel.

Supports both Siril's internal star list (`siril.get_image_stars()`, accounting
for Siril's top-down `ypos` coordinate system) and standalone vectorized star
peak detection + I^2-weighted second-moment / multi-beta Moffat profile fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

_LOG2_12 = float(np.log2(12.0))


@dataclass
class PSFField:
    """Spatially-varying 2D optical Point Spread Function field across `(H, W)`."""

    fwhm_major: np.ndarray        # (H, W) float32 in pixels ([1.0, 12.0])
    fwhm_minor: np.ndarray        # (H, W) float32 in pixels ([1.0, 12.0])
    cos2theta: np.ndarray         # (H, W) float32 in [-1.0, 1.0]
    sin2theta: np.ndarray         # (H, W) float32 in [-1.0, 1.0]
    median_fwhm: float
    median_ellipticity: float     # 1 - minor / major
    num_stars: int


def normalize_fwhm(
    fwhm_arr: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Map FWHM in `[1.0, 12.0]` px logarithmically onto `[0.0, 1.0]`."""
    if np.isscalar(fwhm_arr):
        val = float(np.clip(float(fwhm_arr), 1.0, 12.0))
        return float(np.clip(np.log2(val) / _LOG2_12, 0.0, 1.0))

    arr = np.asarray(fwhm_arr, dtype=np.float32)
    clipped = np.clip(arr, 1.0, 12.0)
    return np.clip(np.log2(clipped) / _LOG2_12, 0.0, 1.0).astype(np.float32)


def _uniform_psf_field(height: int, width: int, fwhm: float, num_stars: int = 0) -> PSFField:
    """Construct an isotropic uniform `PSFField` across `(height, width)`."""
    fw = float(np.clip(fwhm, 1.0, 12.0))
    return PSFField(
        fwhm_major=np.full((height, width), fw, dtype=np.float32),
        fwhm_minor=np.full((height, width), fw, dtype=np.float32),
        cos2theta=np.ones((height, width), dtype=np.float32),
        sin2theta=np.zeros((height, width), dtype=np.float32),
        median_fwhm=fw,
        median_ellipticity=0.0,
        num_stars=int(num_stars),
    )


def _extract_luminance_2d(image: np.ndarray) -> np.ndarray:
    """Convert `2D (H, W)` or `3D (C, H, W)` (`float32` or `uint16`) to 2D float32 `[0, 1]`."""
    arr = np.asarray(image)
    if arr.dtype == np.uint16:
        arr_f = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        arr_f = arr.astype(np.float32) / 255.0
    else:
        arr_f = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)

    if arr_f.ndim == 2:
        return arr_f
    if arr_f.ndim == 3:
        if arr_f.shape[0] == 1:
            return arr_f[0]
        if arr_f.shape[0] == 3:
            return (0.25 * arr_f[0] + 0.50 * arr_f[1] + 0.25 * arr_f[2]).astype(np.float32)
        if arr_f.shape[2] == 3:
            return (0.25 * arr_f[:, :, 0] + 0.50 * arr_f[:, :, 1] + 0.25 * arr_f[:, :, 2]).astype(np.float32)
        return np.mean(arr_f, axis=0).astype(np.float32)
    raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")


def _parse_siril_stars(
    siril_stars: list,
    height: int,
    width: int,
) -> Optional[np.ndarray]:
    """Parse Siril `PSFStar` list into `(N, 6)` array `[x, y, maj, min, theta_rad, weight]`.

    Converts Siril's vertically flipped display frame (`xpos, ypos, angle`) into
    bottom-up NumPy pixel coordinates (`x = xpos - 0.5`, `y = height - 0.5 - ypos`,
    `theta_np = -deg2rad(angle)`).
    """
    records = []
    for st in siril_stars:
        if bool(getattr(st, "has_saturated", False)):
            continue
        try:
            xpos = float(getattr(st, "xpos"))
            ypos = float(getattr(st, "ypos"))
            fx = float(getattr(st, "fwhmx"))
            fy = float(getattr(st, "fwhmy"))
            ang_deg = float(getattr(st, "angle", 0.0) or 0.0)
            amp = float(getattr(st, "A", 1.0) or 1.0)
        except (AttributeError, TypeError, ValueError):
            continue

        if not (np.isfinite(xpos) and np.isfinite(ypos) and np.isfinite(fx) and np.isfinite(fy)):
            continue
        x_np = xpos - 0.5
        y_np = float(height) - 0.5 - ypos
        if not (2.0 <= x_np <= width - 3.0 and 2.0 <= y_np <= height - 3.0):
            continue

        theta = -np.deg2rad(ang_deg)
        if fy > fx:
            f_maj, f_min = fy, fx
            theta += 0.5 * np.pi
        else:
            f_maj, f_min = fx, fy

        if not (0.9 <= f_min <= f_maj <= 13.0):
            continue
        if f_min / max(f_maj, 1e-6) < 0.25:
            continue

        weight = float(np.clip(np.sqrt(max(amp, 1e-3)), 0.1, 10.0))
        records.append((x_np, y_np, float(np.clip(f_maj, 1.0, 12.0)), float(np.clip(f_min, 1.0, 12.0)), theta, weight))

    if len(records) < 8:
        return None
    return np.asarray(records, dtype=np.float64)


def _detect_and_fit_stars_standalone(plane: np.ndarray) -> np.ndarray:
    """Detect isolated unsaturated stars and fit elliptical Moffat FWHM & angle.

    Uses a 15x15 window (`r = 7`), background-subtracted via outer border 35th
    percentile, `I^2`-weighted second-moment covariance for subpixel centroid,
    orientation `theta`, and axis ratio `q`, plus multi-beta linearized Moffat
    profile fitting `I^{-1/beta} = a + b * r_eq^2` for exact FWHM scale.
    """
    h, w = plane.shape
    r_win = 6 if min(h, w) >= 32 else 5
    if min(h, w) < 2 * r_win + 3:
        return np.empty((0, 6), dtype=np.float64)

    # Local background subtraction & high-pass noise MAD
    bg_smooth = gaussian_filter(plane, sigma=10.0, mode="reflect")
    hp = plane - gaussian_filter(plane, sigma=2.0, mode="reflect")
    stride = max(int(np.sqrt((h * w) / 65536.0)), 1)
    hp_sub = hp[::stride, ::stride]
    hp_med = float(np.median(hp_sub))
    sigma = max(float(1.4826 * np.median(np.abs(hp_sub - hp_med))), 1e-5)

    diff = plane - bg_smooth
    diff_s = gaussian_filter(diff, sigma=0.75, mode="reflect")

    # Local peaks > bg + 8*sigma, unsaturated (< 0.92), isolated in 9x9 window
    is_peak = (
        (maximum_filter(diff_s, size=9, mode="reflect") == diff_s)
        & (diff > 8.0 * sigma)
        & (diff_s > 5.5 * sigma)
        & (plane < 0.92)
    )

    # Clear border margin so every star window fits without clipping
    margin = r_win + 1
    is_peak[:margin, :] = False
    is_peak[-margin:, :] = False
    is_peak[:, :margin] = False
    is_peak[:, -margin:] = False

    py_all, px_all = np.nonzero(is_peak)
    if py_all.size == 0:
        return np.empty((0, 6), dtype=np.float64)

    # Reject 1px hot pixels immediately using 4-neighbor ring check
    n4_mean = 0.25 * (
        diff[py_all - 1, px_all]
        + diff[py_all + 1, px_all]
        + diff[py_all, px_all - 1]
        + diff[py_all, px_all + 1]
    )
    keep_4 = n4_mean > np.maximum(2.0 * sigma, 0.04 * diff[py_all, px_all])
    py_all = py_all[keep_4]
    px_all = px_all[keep_4]
    if py_all.size == 0:
        return np.empty((0, 6), dtype=np.float64)

    # Rank candidates by smoothed peak amplitude (cap at 500 brightest unsaturated stars)
    order = np.argsort(diff_s[py_all, px_all])[::-1][:500]
    py_all = py_all[order]
    px_all = px_all[order]

    win_sz = 2 * r_win + 1
    yy, xx = np.mgrid[-r_win : r_win + 1, -r_win : r_win + 1].astype(np.float64)
    border_mask = (np.abs(yy) == r_win) | (np.abs(xx) == r_win)
    candidate_betas = (2.2, 2.8, 4.0, 10.0)
    beta_fwhm_factors = [2.0 * np.sqrt(2.0 ** (1.0 / b) - 1.0) for b in candidate_betas]

    records = []
    for py, px in zip(py_all.tolist(), px_all.tolist()):
        patch = plane[py - r_win : py + r_win + 1, px - r_win : px + r_win + 1].astype(np.float64)
        if float(np.max(patch)) >= 0.94:
            continue

        bg_ann = float(np.percentile(patch[border_mask], 35.0))
        ipos = np.maximum(patch - bg_ann, 0.0)
        peak_val = float(np.max(ipos[r_win - 1 : r_win + 2, r_win - 1 : r_win + 2]))
        if peak_val < 6.0 * sigma or float(np.max(ipos)) > peak_val * 1.05:
            # Reject faint peaks or patches with a brighter neighbor inside the window
            continue

        # Iterative Gaussian/I^2-weighted subpixel centroid and 2nd-moment covariance
        # Note: squaring a Moffat(beta) profile gives an exact Moffat(2*beta) profile
        # with identical orientation theta and identical axis ratio minor/major while
        # making the 2nd moments converge cleanly inside an 11x11 / 13x13 window!
        wt = ipos * ipos
        w_sum = float(np.sum(wt))
        if w_sum <= 1e-12:
            continue

        dx0 = float(np.sum(wt * xx) / w_sum)
        dy0 = float(np.sum(wt * yy) / w_sum)
        if np.hypot(dx0, dy0) > 1.8:
            continue

        dx = xx - dx0
        dy = yy - dy0
        # Soft circular aperture taper prevents corner noise from biasing orientation
        ap_taper = np.exp(-0.5 * ((dx * dx + dy * dy) / ((r_win * 0.85) ** 2)) ** 2)
        wt_ap = wt * ap_taper
        w_ap_sum = float(np.sum(wt_ap))
        if w_ap_sum <= 1e-12:
            continue

        mxx = float(np.sum(wt_ap * dx * dx) / w_ap_sum)
        myy = float(np.sum(wt_ap * dy * dy) / w_ap_sum)
        mxy = float(np.sum(wt_ap * dx * dy) / w_ap_sum)

        tr = mxx + myy
        diff_m = mxx - myy
        hyp = float(np.hypot(diff_m, 2.0 * mxy))
        lam_maj = 0.5 * (tr + hyp)
        lam_min = 0.5 * (tr - hyp)
        if lam_min <= 0.04 or lam_maj <= 0.04:
            continue

        q_ratio = float(np.sqrt(lam_min / lam_maj))
        if q_ratio < 0.25:
            # Reject cosmic-ray / satellite streaks
            continue
        q_ratio = min(q_ratio, 1.0)
        theta = 0.5 * float(np.arctan2(2.0 * mxy, diff_m))

        # Project pixels onto elliptical major-axis equivalent radius r_eq^2
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        u = dx * cos_t + dy * sin_t
        v = -dx * sin_t + dy * cos_t
        r_eq_sq = u * u + (v / max(q_ratio, 0.25)) ** 2

        # Fit linearized Moffat I_pos^{-1/beta} = a + b * r_eq^2 across core + wing pixels
        fit_mask = (ipos >= 0.08 * peak_val) & (r_eq_sq <= float(r_win * r_win))
        n_fit = int(np.count_nonzero(fit_mask))
        fwhm_maj: Optional[float] = None
        best_err = float("inf")

        if n_fit >= 6:
            r2_vec = r_eq_sq[fit_mask]
            i_vec = ipos[fit_mask]
            # Weight by i_vec^3 to balance inverse-power Jacobian d(I^{-1/beta})/dI ~ I^{-1-1/beta}
            w_fit = (i_vec ** 3)
            w_fit /= max(float(np.sum(w_fit)), 1e-12)

            s_w = 1.0
            s_x = float(np.sum(w_fit * r2_vec))
            s_xx = float(np.sum(w_fit * r2_vec * r2_vec))
            det = s_w * s_xx - s_x * s_x

            if det > 1e-10:
                for beta_val, fw_fac in zip(candidate_betas, beta_fwhm_factors):
                    y_lin = i_vec ** (-1.0 / beta_val)
                    s_y = float(np.sum(w_fit * y_lin))
                    s_xy = float(np.sum(w_fit * r2_vec * y_lin))
                    a_coef = (s_xx * s_y - s_x * s_xy) / det
                    b_coef = (s_w * s_xy - s_x * s_y) / det
                    if a_coef <= 0.0 or b_coef <= 1e-6:
                        continue
                    alpha_maj = np.sqrt(a_coef / b_coef)
                    cand_fwhm = float(fw_fac * alpha_maj)
                    if not (0.9 <= cand_fwhm <= 13.0):
                        continue
                    pred_i = np.power(np.maximum(a_coef + b_coef * r2_vec, 1e-8), -beta_val)
                    err = float(np.sum((i_vec - pred_i) ** 2))
                    if err < best_err:
                        best_err = err
                        fwhm_maj = cand_fwhm

        if fwhm_maj is None:
            # Analytical fallback from I^2-weighted Moffat(2*beta=5.6) 2nd moment
            fwhm_maj = float(2.74 * np.sqrt(lam_maj))

        # Reject diffuse flat-topped nebula knots whose profile fit RMSE is poor
        rel_rmse = np.sqrt(best_err / max(n_fit, 1)) / max(peak_val, 1e-6) if np.isfinite(best_err) else 0.0
        if rel_rmse > 0.28 or not (0.95 <= fwhm_maj <= 12.5):
            continue

        fwhm_maj_c = float(np.clip(fwhm_maj, 1.0, 12.0))
        fwhm_min_c = float(np.clip(fwhm_maj * q_ratio, 1.0, fwhm_maj_c))
        snr_w = float(np.clip(np.sqrt(peak_val / sigma), 1.0, 12.0))
        records.append((float(px) + dx0, float(py) + dy0, fwhm_maj_c, fwhm_min_c, theta, snr_w))

    if not records:
        return np.empty((0, 6), dtype=np.float64)
    return np.asarray(records, dtype=np.float64)


def _upsample_grid_bilinear(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    """Smoothly upsample a `(gn, gn)` spatial grid to `(height, width)` float32."""
    gn_y, gn_x = grid.shape
    if gn_y == 1 and gn_x == 1:
        return np.full((height, width), float(grid[0, 0]), dtype=np.float32)

    # Control nodes at cell centers ((i + 0.5) * H / gn)
    y_pos = (np.arange(height, dtype=np.float64) + 0.5) * (gn_y / float(height)) - 0.5
    x_pos = (np.arange(width, dtype=np.float64) + 0.5) * (gn_x / float(width)) - 0.5
    yc = np.clip(y_pos, 0.0, gn_y - 1.0)
    xc = np.clip(x_pos, 0.0, gn_x - 1.0)

    y0 = np.floor(yc).astype(np.int32)
    x0 = np.floor(xc).astype(np.int32)
    y1 = np.minimum(y0 + 1, gn_y - 1)
    x1 = np.minimum(x0 + 1, gn_x - 1)
    wy = (yc - y0)[:, np.newaxis]
    wx = (xc - x0)[np.newaxis, :]

    top = (1.0 - wx) * grid[y0[:, None], x0[None, :]] + wx * grid[y0[:, None], x1[None, :]]
    bot = (1.0 - wx) * grid[y1[:, None], x0[None, :]] + wx * grid[y1[:, None], x1[None, :]]
    return ((1.0 - wy) * top + wy * bot).astype(np.float32)


def estimate_psf_field(
    image: np.ndarray,
    siril_stars: Optional[list] = None,
    manual_psf_fwhm: Optional[float] = None,
    grid_n: int = 3,
) -> PSFField:
    """Estimate spatially-varying elliptical PSF `(fwhm_major, fwhm_minor, cos2theta, sin2theta)`.

    Works on `2D (H, W)` or `3D (C, H, W)` images (`float32` or `uint16`).
    Uses `siril_stars` if provided with `>= 8` unsaturated stars, else runs
    standalone local peak detection & elliptical Moffat profile fitting.
    """
    plane = _extract_luminance_2d(image)
    h, w = plane.shape

    if manual_psf_fwhm is not None:
        return _uniform_psf_field(h, w, float(manual_psf_fwhm), num_stars=0)

    stars_arr: Optional[np.ndarray] = None
    if siril_stars is not None and len(siril_stars) >= 8:
        stars_arr = _parse_siril_stars(siril_stars, height=h, width=w)

    if stars_arr is None:
        stars_arr = _detect_and_fit_stars_standalone(plane)

    if stars_arr.shape[0] == 0:
        return _uniform_psf_field(h, w, fwhm=2.8, num_stars=0)

    # Outlier sigma-clipping on mean stellar FWHM to reject double stars / galaxies
    mean_fw = 0.5 * (stars_arr[:, 2] + stars_arr[:, 3])
    med_fw0 = float(np.median(mean_fw))
    mad_fw0 = max(float(1.4826 * np.median(np.abs(mean_fw - med_fw0))), 0.25)
    inliers = np.abs(mean_fw - med_fw0) <= 3.0 * mad_fw0
    if int(np.count_nonzero(inliers)) >= 3:
        stars_arr = stars_arr[inliers]

    num_stars = int(stars_arr.shape[0])
    sx = stars_arr[:, 0]
    sy = stars_arr[:, 1]
    s_maj = stars_arr[:, 2]
    s_min = stars_arr[:, 3]
    s_theta = stars_arr[:, 4]
    s_w = stars_arr[:, 5]

    s_c2 = np.cos(2.0 * s_theta)
    s_s2 = np.sin(2.0 * s_theta)
    ellip_w = s_w * np.maximum(s_maj - s_min, 0.04)

    g_maj = float(np.median(s_maj))
    g_min = float(np.median(s_min))
    g_c2 = float(np.sum(ellip_w * s_c2) / max(float(np.sum(ellip_w)), 1e-8))
    g_s2 = float(np.sum(ellip_w * s_s2) / max(float(np.sum(ellip_w)), 1e-8))
    g_norm = float(np.hypot(g_c2, g_s2))
    if g_norm > 1e-3:
        g_c2 /= g_norm
        g_s2 /= g_norm
    else:
        g_c2, g_s2 = 1.0, 0.0

    gn = max(int(grid_n), 1)
    if num_stars < 5 or gn == 1:
        fwhm_maj_map = np.full((h, w), np.clip(g_maj, 1.0, 12.0), dtype=np.float32)
        fwhm_min_map = np.full((h, w), np.clip(min(g_min, g_maj), 1.0, 12.0), dtype=np.float32)
        c2_map = np.full((h, w), np.clip(g_c2, -1.0, 1.0), dtype=np.float32)
        s2_map = np.full((h, w), np.clip(g_s2, -1.0, 1.0), dtype=np.float32)
    else:
        maj_grid = np.empty((gn, gn), dtype=np.float64)
        min_grid = np.empty((gn, gn), dtype=np.float64)
        c2_grid = np.empty((gn, gn), dtype=np.float64)
        s2_grid = np.empty((gn, gn), dtype=np.float64)

        cell_h = float(h) / gn
        cell_w = float(w) / gn
        rad_y = max(0.75 * cell_h, 1.0)
        rad_x = max(0.75 * cell_w, 1.0)
        prior_w = 0.20

        for iy in range(gn):
            cy = (iy + 0.5) * cell_h
            for ix in range(gn):
                cx = (ix + 0.5) * cell_w
                dist2 = ((sx - cx) / rad_x) ** 2 + ((sy - cy) / rad_y) ** 2
                k_spatial = np.exp(-0.5 * dist2)

                w_loc = s_w * k_spatial
                w_tot = float(np.sum(w_loc)) + prior_w
                maj_grid[iy, ix] = (float(np.sum(w_loc * s_maj)) + prior_w * g_maj) / w_tot
                min_grid[iy, ix] = (float(np.sum(w_loc * s_min)) + prior_w * g_min) / w_tot

                ew_loc = ellip_w * k_spatial
                ew_tot = float(np.sum(ew_loc)) + prior_w * 0.05
                c2_val = (float(np.sum(ew_loc * s_c2)) + prior_w * 0.05 * g_c2) / ew_tot
                s2_val = (float(np.sum(ew_loc * s_s2)) + prior_w * 0.05 * g_s2) / ew_tot
                cn = float(np.hypot(c2_val, s2_val))
                if cn > 1e-3:
                    c2_grid[iy, ix] = c2_val / cn
                    s2_grid[iy, ix] = s2_val / cn
                else:
                    c2_grid[iy, ix] = 1.0
                    s2_grid[iy, ix] = 0.0

        fwhm_maj_map = np.clip(_upsample_grid_bilinear(maj_grid, h, w), 1.0, 12.0)
        fwhm_min_map = np.clip(_upsample_grid_bilinear(min_grid, h, w), 1.0, 12.0)
        fwhm_min_map = np.minimum(fwhm_min_map, fwhm_maj_map)

        c2_raw = _upsample_grid_bilinear(c2_grid, h, w)
        s2_raw = _upsample_grid_bilinear(s2_grid, h, w)
        ang_norm = np.hypot(c2_raw, s2_raw)
        valid_ang = ang_norm > 1e-3
        c2_map = np.where(valid_ang, c2_raw / np.maximum(ang_norm, 1e-6), 1.0).astype(np.float32)
        s2_map = np.where(valid_ang, s2_raw / np.maximum(ang_norm, 1e-6), 0.0).astype(np.float32)
        c2_map = np.clip(c2_map, -1.0, 1.0)
        s2_map = np.clip(s2_map, -1.0, 1.0)

    median_fwhm = float(np.median(0.5 * (s_maj + s_min)))
    median_ellipticity = float(np.median(1.0 - s_min / np.maximum(s_maj, 1e-6)))

    return PSFField(
        fwhm_major=fwhm_maj_map,
        fwhm_minor=fwhm_min_map,
        cos2theta=c2_map,
        sin2theta=s2_map,
        median_fwhm=median_fwhm,
        median_ellipticity=float(np.clip(median_ellipticity, 0.0, 1.0)),
        num_stars=num_stars,
    )


def render_elliptical_moffat_kernel(
    size: int,
    fwhm_major: float,
    fwhm_minor: float,
    theta_rad: float,
    beta: float = 2.8,
    coma_strength: float = 0.0,
    coma_angle: float = 0.0,
    halo_fraction: float = 0.0,
    halo_scale: float = 3.5,
) -> np.ndarray:
    """Render a normalized (`sum == 1.0`) 2D elliptical Moffat PSF + Seidel coma + OIII filter halo."""
    sz = max(int(size), 3)
    f_maj = float(np.clip(fwhm_major, 0.6, 30.0))
    f_min = float(np.clip(min(fwhm_minor, f_maj), 0.6, f_maj))
    b_val = max(float(beta), 1.2)

    denom = 2.0 * np.sqrt(2.0 ** (1.0 / b_val) - 1.0)
    alpha_maj = max(f_maj / denom, 0.25)
    alpha_min = max(f_min / denom, 0.25)

    cy = 0.5 * (sz - 1)
    cx = 0.5 * (sz - 1)
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float64)
    dx = xx - cx
    dy = yy - cy

    cos_t = np.cos(float(theta_rad))
    sin_t = np.sin(float(theta_rad))
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t

    r2 = (u / alpha_maj) ** 2 + (v / alpha_min) ** 2
    core = np.power(1.0 + r2, -b_val)

    # Third-order Seidel coma: displaced, expanding pupil-zone lobes fanning along coma_angle
    coma_s = float(np.clip(coma_strength, 0.0, 2.0))
    if coma_s > 1e-4:
        cos_ca = np.cos(float(coma_angle))
        sin_ca = np.sin(float(coma_angle))
        alpha_avg = 0.5 * (alpha_maj + alpha_min)
        fwhm_avg = 0.5 * (f_maj + f_min)

        for zone_t, zone_w in ((0.45, 0.42), (0.75, 0.26), (1.05, 0.15)):
            shift = coma_s * fwhm_avg * 0.85 * (zone_t**2)
            dx_z = dx - shift * cos_ca
            dy_z = dy - shift * sin_ca
            # Transverse 60-degree comatic cone broadening
            par_z = dx_z * cos_ca + dy_z * sin_ca
            perp_z = -dx_z * sin_ca + dy_z * cos_ca
            a_par = alpha_avg * np.sqrt(1.0 + (1.15 * zone_t) ** 2)
            a_perp = alpha_avg * np.sqrt(1.0 + (1.45 * zone_t) ** 2)
            r2_z = (par_z / a_par) ** 2 + (perp_z / a_perp) ** 2
            core = core + (coma_s * zone_w) * np.power(1.0 + r2_z, -b_val)

    core_sum = float(np.sum(core))
    if core_sum > 0.0:
        core /= core_sum

    # Narrowband OIII filter substrate reflection halo skirt
    h_frac = float(np.clip(halo_fraction, 0.0, 0.85))
    if h_frac > 1e-4:
        h_rad = max(float(halo_scale) * 0.5 * (f_maj + f_min), 1.5)
        r_norm = np.hypot(dx, dy) / h_rad
        # Flat-topped pupil reflection disk blurred by seeing + soft outer scatter wing
        halo = np.exp(-0.5 * np.power(r_norm, 2.6)) + 0.22 * np.power(1.0 + r_norm * r_norm, -2.0)
        halo_sum = float(np.sum(halo))
        if halo_sum > 0.0:
            halo /= halo_sum
        kernel = (1.0 - h_frac) * core + h_frac * halo
    else:
        kernel = core

    kernel = np.maximum(kernel, 0.0)
    k_sum = float(np.sum(kernel))
    if k_sum > 0.0:
        kernel /= k_sum
    else:
        kernel[sz // 2, sz // 2] = 1.0

    return kernel.astype(np.float32)
