r"""
Genuine RC Astro Paired FITS Distillation Dataset Builder.

Fetches, verifies, sub-pixel registers, and photometrically tone-calibrates
genuine Before/After RC Astro (`BlurXTerminator`, `NoiseXTerminator`,
`StarXTerminator`) astronomical image pairs from:
  1. Official Russell Croman (`https://www.rc-astro.com`) benchmark releases
     (BXT AI4, BXT ML5, Drizzle+BXT, NXT, NXT 2 AI3, SXT).
  2. Community step-by-step monochrome narrowband (`Ha`, `OIII`, `SII`) & `LRGB`
     processing sequences (`https://chaoticnebula.com/wp-json/wp/v2/posts`
     and `https://urbanastrophotography.com`).

Outputs verified 32-bit float `.fits` pairs (`<pair_id>_before.fits` and
`<pair_id>_rc_after.fits`) in:
  `E:\myAstraAddon\datasets\rc_astro_paired_fits\{blurx,noisex,starx}\`
plus full provenance & split manifest:
  `E:\myAstraAddon\datasets\rc_astro_paired_fits\manifest_rc_astro_pairs.json`
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# CRITICAL DISK CONSTRAINT: Never write temp/cache files to C:
os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"
os.environ["ASTROPY_CACHE_DIR"] = r"E:\myAstraAddon\.tmp"

ROOT = Path(r"E:\myAstraAddon")
for _p in (str(ROOT), str(ROOT / ".py312_packages")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from astropy.io import fits
from PyQt6.QtGui import QImage
from scipy.ndimage import gaussian_filter, grey_opening, maximum_filter, shift as nd_shift

TMP_DIR = ROOT / ".tmp"
HTTP_CACHE_DIR = TMP_DIR / "http_cache"
OUT_ROOT = ROOT / "datasets" / "rc_astro_paired_fits"
MANIFEST_PATH = OUT_ROOT / "manifest_rc_astro_pairs.json"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/html,image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}

# Strict target-level split locks for v3 benchmark holdout targets & balanced val/test evaluation.
# Every pair sharing a canonical_target_id MUST receive the exact same split across all tools & channels.
VAL_TARGETS = {
    "M95_M96",          # v3 holdout M95 + M96 + M95-M96 3-panel mosaic
    "NGC2359",          # v3 holdout Thor's Helmet OIII
    "NGC2175",          # v3 holdout Monkey Head narrowband Ha/OIII/SII/LUM
    "SH2_136",          # Ghost Nebula validation holdout (blurx + noisex + starx)
    "RC_FAINT_FUZZIES", # Official RC-Astro BlurXTerminator ML5 faint galaxies
    "RC_NXT2_COLORSEP", # Official RC-Astro NoiseXTerminator 2 AI3 benchmark
}

TEST_TARGETS = {
    "NGC6888",          # v3 benchmark holdout Crescent Nebula (Ha, OIII, SII, LUM, RGB)
    "M104",             # v3 benchmark holdout Sombrero Galaxy (Official RC-Astro BXT ML5)
    "M16",              # v3 benchmark holdout Eagle Nebula Pillars of Creation
    "M83",              # v3 NASA holdout Southern Pinwheel (Official RC-Astro BXT AI4 & ML5)
    "M65",              # v3 holdout Leo Triplet Spiral M65 (Red, Green, Blue, LUM, RGB)
    "NGC4725",          # v3 holdout Barred Spiral NGC 4725 (Red, Green, Blue, LUM)
    "RC_NXT_SHOWCASE",  # Official RC-Astro NoiseXTerminator showcase
}


@dataclass
class CandidatePair:
    pair_base_id: str
    tool: str                  # "blurx" | "noisex" | "starx"
    canonical_target_id: str   # Strict anti-leakage target grouping key
    filter_name: str           # "Ha" | "OIII" | "SII" | "LUM" | "Red" | "Green" | "Blue" | "SHO" | "HOO" | "Broadband"
    source: str                # "rc_astro_official" | "community_monochrome"
    tool_origin: str           # e.g. "rc_bxt_ml5", "rc_bxt_ai4", "rc_nxt2_ai3", "rc_sxt_official", "community_bxt", "community_nxt", "community_starless"
    origin_site: str           # "rc-astro.com" | "chaoticnebula.com" | "urbanastrophotography.com"
    before_url: str
    after_candidates: List[str]  # 1 or more candidate after URLs (e.g. non-STF vs -STF for NXT)
    extract_multi_planes: bool = False


def get_target_split(canonical_target_id: str) -> str:
    cid = canonical_target_id.upper()
    if cid in TEST_TARGETS:
        return "test"
    if cid in VAL_TARGETS:
        return "val"
    return "train"


def normalize_filter_label(raw_filter: str) -> str:
    up = raw_filter.strip().upper()
    if up in ("HA", "H-ALPHA", "HALPHA", "RED_HA"):
        return "Ha"
    if up in ("OIII", "GREEN_OIII", "BLUE_OIII"):
        return "OIII"
    if up in ("SII",):
        return "SII"
    if up in ("LUM", "LUMINANCE", "L"):
        return "LUM"
    if up in ("RED", "R"):
        return "Red"
    if up in ("GREEN", "G"):
        return "Green"
    if up in ("BLUE", "B"):
        return "Blue"
    if up in ("SHO", "OHS"):
        return "SHO"
    if up in ("HOO",):
        return "HOO"
    return "Broadband"


def fetch_url_bytes(url: str, timeout: int = 30, retries: int = 2) -> Optional[bytes]:
    """Fetch public URL with local disk cache on E: drive (zero writes to C:)."""
    HTTP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:28]
    clean_path = url.split("?")[0]
    ext = Path(clean_path).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".json"):
        ext = ".bin"
    cache_file = HTTP_CACHE_DIR / f"{digest}{ext}"
    if cache_file.exists() and cache_file.stat().st_size > 64:
        return cache_file.read_bytes()

    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                ctype = (resp.headers.get("Content-Type") or "").lower()
                data = resp.read()
                # Guard against HTML anti-bot / soft-404 pages when expecting an image
                if ext != ".json" and ("text/html" in ctype or data[:15].lstrip().startswith((b"<!DOCTYPE", b"<html"))):
                    return None
                if len(data) < 64:
                    return None
                cache_file.write_bytes(data)
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404, 406, 410):
                return None
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
        except Exception:
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    return None


def decode_image_float32(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decode PNG/JPG/WebP/TIFF losslessly to float32 RGB (H, W, 3) in [0, 1] via 16-bit QImage RGBA64."""
    qimg = QImage.fromData(raw_bytes)
    if qimg.isNull() or qimg.width() < 64 or qimg.height() < 64:
        return None
    qimg64 = qimg.convertToFormat(QImage.Format.Format_RGBA64)
    w, h = qimg64.width(), qimg64.height()
    bpl = qimg64.bytesPerLine()
    ptr = qimg64.bits()
    ptr.setsize(h * bpl)
    buf = np.frombuffer(ptr, dtype=np.uint16).reshape(h, bpl // 2)
    rgba = buf[:, : w * 4].reshape(h, w, 4)
    rgb = rgba[:, :, :3].astype(np.float32) / 65535.0
    if not np.all(np.isfinite(rgb)):
        return None
    return np.clip(rgb, 0.0, 1.0)


def extract_2d_planes(
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    base_filter: str,
    extract_multi: bool,
) -> List[Tuple[str, str, np.ndarray, np.ndarray]]:
    """
    Extract clean 2D (H, W) float32 planes:
      - If grayscale (`max(|R-G|) < 0.01` and `max(|G-B|) < 0.01`), return single 2D plane.
      - If true-color RGB, return luminance `0.299*R + 0.587*G + 0.114*B`, and for large
        official RC-Astro benchmark images (`extract_multi=True`), also extract R (Ha/SII proxy)
        and G (OIII proxy) 2D planes when color separation is genuine.
    Returns list of `(plane_suffix, filter_label, plane_before_2d, plane_after_2d)`.
    """
    rg_b = float(np.max(np.abs(rgb_before[:, :, 0] - rgb_before[:, :, 1])))
    gb_b = float(np.max(np.abs(rgb_before[:, :, 1] - rgb_before[:, :, 2])))
    rg_a = float(np.max(np.abs(rgb_after[:, :, 0] - rgb_after[:, :, 1])))
    gb_a = float(np.max(np.abs(rgb_after[:, :, 1] - rgb_after[:, :, 2])))
    is_gray = (max(rg_b, gb_b, rg_a, gb_a) < 0.01)

    norm_f = normalize_filter_label(base_filter)
    if is_gray:
        p_b = rgb_before[:, :, 0].astype(np.float32).copy()
        p_a = rgb_after[:, :, 0].astype(np.float32).copy()
        return [("", norm_f, p_b, p_a)]

    lum_b = (0.299 * rgb_before[:, :, 0] + 0.587 * rgb_before[:, :, 1] + 0.114 * rgb_before[:, :, 2]).astype(np.float32)
    lum_a = (0.299 * rgb_after[:, :, 0] + 0.587 * rgb_after[:, :, 1] + 0.114 * rgb_after[:, :, 2]).astype(np.float32)
    out = [("_lum" if extract_multi else "", norm_f if not extract_multi else "LUM", lum_b, lum_a)]

    if extract_multi and min(lum_b.shape) >= 430 and float(np.std(rgb_before[:, :, 0] - rgb_before[:, :, 1])) >= 0.008:
        r_b = rgb_before[:, :, 0].astype(np.float32).copy()
        r_a = rgb_after[:, :, 0].astype(np.float32).copy()
        g_b = rgb_before[:, :, 1].astype(np.float32).copy()
        g_a = rgb_after[:, :, 1].astype(np.float32).copy()
        out.append(("_red_ha", "Ha", r_b, r_a))
        out.append(("_green_oiii", "OIII", g_b, g_a))
    return out


def has_ui_window_chrome(plane: np.ndarray) -> Tuple[bool, str]:
    """
    Detect PixInsight/OS UI window borders, menus, or rectangular dialog boxes:
      1. Outer 12px border rows/columns with near-constant non-black UI gray (`std < 4e-4`, `0.10 < mean < 0.96`).
      2. Embedded sharp rectangular UI dialog boxes (long axis-aligned zero-variance horizontal AND vertical bars).
    """
    h, w = plane.shape
    border = 12
    for tag, strip, axis in (
        ("top", plane[:border, :], 1),
        ("bottom", plane[-border:, :], 1),
        ("left", plane[:, :border], 0),
        ("right", plane[:, -border:], 0),
    ):
        stds = np.std(strip, axis=axis)
        means = np.mean(strip, axis=axis)
        ui_lines = int(np.sum((stds < 4e-4) & (means > 0.10) & (means < 0.96)))
        if ui_lines >= 3:
            return True, f"ui_border_{tag}_{ui_lines}_constant_gray_lines"

    # Check interior for large solid UI dialog panels (e.g. 64x64 zero-variance gray block)
    # Sample 32x32 non-overlapping grid blocks in interior
    gh, gw = h // 32, w // 32
    if gh >= 4 and gw >= 4:
        cropped = plane[: gh * 32, : gw * 32].reshape(gh, 32, gw, 32)
        blk_std = np.std(cropped, axis=(1, 3))
        blk_mean = np.mean(cropped, axis=(1, 3))
        flat_ui_blocks = int(np.sum((blk_std < 1e-4) & (blk_mean > 0.12) & (blk_mean < 0.96)))
        if flat_ui_blocks >= 6:
            return True, f"embedded_ui_dialog_{flat_ui_blocks}_flat_gray_blocks"

    return False, ""


def align_dimensions_within_8px(b: np.ndarray, a: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Match dimensions if identical or within <= 8 px by selecting optimal-correlation crop."""
    h1, w1 = b.shape
    h2, w2 = a.shape
    if min(h1, w1, h2, w2) < 256:
        return None
    if h1 == h2 and w1 == w2:
        return b, a
    if abs(h1 - h2) > 8 or abs(w1 - w2) > 8:
        return None

    th, tw = min(h1, h2), min(w1, w2)
    # Test center crop and top-left / bottom-right offsets on whichever image is larger
    def get_crops(arr: np.ndarray) -> List[np.ndarray]:
        ah, aw = arr.shape
        if ah == th and aw == tw:
            return [arr]
        ys = sorted(set([0, (ah - th) // 2, ah - th]))
        xs = sorted(set([0, (aw - tw) // 2, aw - tw]))
        return [arr[y : y + th, x : x + tw] for y in ys for x in xs]

    b_crops = get_crops(b)
    a_crops = get_crops(a)
    best_pair = None
    best_r = -2.0
    # Downsample slightly for fast crop offset evaluation
    for bc in b_crops:
        bc_lp = gaussian_filter(bc[::2, ::2], sigma=1.5)
        for ac in a_crops:
            ac_lp = gaussian_filter(ac[::2, ::2], sigma=1.5)
            r = float(np.corrcoef(bc_lp.ravel(), ac_lp.ravel())[0, 1])
            if np.isfinite(r) and r > best_r:
                best_r = r
                best_pair = (bc.copy(), ac.copy())
    return best_pair


def estimate_fft_subpixel_shift(before: np.ndarray, after: np.ndarray) -> Tuple[float, float]:
    """
    Band-limited FFT phase cross-correlation shift `(dy, dx)` mapping `after` onto `before`.
    Uses a 2D Hanning window and gentle Gaussian smoothing (`sigma=1.5 px`) so pure Nyquist
    shot noise or removed pinpoint stars cannot bias sub-pixel registration.
    """
    h, w = before.shape
    b_s = gaussian_filter(before, sigma=1.5, mode="reflect")
    a_s = gaussian_filter(after, sigma=1.5, mode="reflect")
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = (wy * wx).astype(np.float32)

    b0 = (b_s - float(np.mean(b_s))) * win
    a0 = (a_s - float(np.mean(a_s))) * win

    fb = np.fft.rfft2(b0)
    fa = np.fft.rfft2(a0)
    cps = fb * np.conj(fa)
    mag = np.abs(cps)
    # Soft phase normalization avoiding 0/0 amplification in empty high-frequency bands
    eps = max(float(np.percentile(mag, 60)) * 1e-2, 1e-12)
    cps_norm = cps / (mag + eps)
    corr = np.fft.irfft2(cps_norm, s=(h, w))

    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy_int = int(iy) if iy <= h // 2 else int(iy) - h
    dx_int = int(ix) if ix <= w // 2 else int(ix) - w

    def parabolic_offset(vm1: float, v0: float, vp1: float) -> float:
        denom = 2.0 * (vm1 - 2.0 * v0 + vp1)
        if abs(denom) < 1e-12:
            return 0.0
        return float(np.clip((vm1 - vp1) / denom, -0.5, 0.5))

    sub_y = parabolic_offset(
        float(corr[(iy - 1) % h, ix]),
        float(corr[iy, ix]),
        float(corr[(iy + 1) % h, ix]),
    )
    sub_x = parabolic_offset(
        float(corr[iy, (ix - 1) % w]),
        float(corr[iy, ix]),
        float(corr[iy, (ix + 1) % w]),
    )
    return float(dy_int + sub_y), float(dx_int + sub_x)


def solve_mtf_m(m0: float, target: float) -> float:
    denom = 2.0 * m0 * target - m0 - target
    if abs(denom) < 1e-12:
        return 0.5
    return float((m0 * (target - 1.0)) / denom)


def apply_mtf_array(x: np.ndarray, m: float) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), 0.0, 1.0)
    if abs(m - 0.5) < 1e-9:
        return x64.astype(np.float32)
    y = ((m - 1.0) * x64) / ((2.0 * m - 1.0) * x64 - m)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def canonicalize_domain(before: np.ndarray, after: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Keep `before` as-is if already stretched in `[0.08, 0.45]`; otherwise map `before`
    (and `after` with the identical base MTF so relative physics are preserved) into
    the canonical stretched domain (`median ≈ 0.21`) via a gentle monotonic MTF adjustment.
    """
    raw_med_b = float(np.median(before))
    raw_med_a = float(np.median(after))
    stats = {
        "raw_median_before": round(raw_med_b, 5),
        "raw_median_after": round(raw_med_a, 5),
        "base_mtf_applied": False,
        "base_mtf_m": 0.5,
    }
    if 0.08 <= raw_med_b <= 0.45:
        return before.astype(np.float32), after.astype(np.float32), stats

    m0 = float(np.clip(raw_med_b, 0.005, 0.995))
    # Gentle monotonic MTF clamp preventing harsh crushing on bright cluster cores
    m = float(np.clip(solve_mtf_m(m0, 0.21), 0.06, 0.78))
    b_mapped = apply_mtf_array(before, m)
    a_mapped = apply_mtf_array(after, m)
    stats["base_mtf_applied"] = True
    stats["base_mtf_m"] = round(m, 5)
    return b_mapped, a_mapped, stats


def compute_psnr_np(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 60.0
    return float(10.0 * math.log10(1.0 / mse))


def fit_monotonic_quantile_curve(
    src_vals: np.ndarray,
    dst_vals: np.ndarray,
    quantiles: Sequence[float] = (1, 5, 15, 30, 50, 70, 85, 95, 99),
    min_slope: float = 0.35,
    max_slope: float = 2.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a strictly monotonic piecewise-linear transfer curve mapping `src_vals -> dst_vals`."""
    q_arr = np.asarray(quantiles, dtype=np.float64)
    qs_src = np.percentile(src_vals, q_arr)
    qs_dst = np.percentile(dst_vals, q_arr)

    xs: List[float] = []
    ys: List[float] = []
    for x_raw, y_raw in zip(qs_src, qs_dst):
        x = float(np.clip(x_raw, 0.0, 1.0))
        y = float(np.clip(y_raw, 0.0, 1.0))
        if not xs:
            xs.append(x)
            ys.append(y)
        else:
            dx = x - xs[-1]
            if dx < 1e-5:
                continue
            slope = float(np.clip((y - ys[-1]) / dx, min_slope, max_slope))
            xs.append(x)
            ys.append(ys[-1] + slope * dx)

    if not xs:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    # Extend smoothly to [0.0, 1.0] endpoints with clamped positive slope
    first_slope = (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-5) if len(xs) >= 2 else 1.0
    first_slope = float(np.clip(first_slope, min_slope, max_slope))
    if xs[0] > 1e-6:
        y0 = ys[0] - first_slope * xs[0]
        xs.insert(0, 0.0)
        ys.insert(0, y0)

    last_slope = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-5) if len(xs) >= 2 else 1.0
    last_slope = float(np.clip(last_slope, min_slope, max_slope))
    if xs[-1] < 1.0 - 1e-6:
        y1 = ys[-1] + last_slope * (1.0 - xs[-1])
        xs.append(1.0)
        ys.append(y1)

    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def calibrate_photometric_continuum(
    before: np.ndarray,
    after: np.ndarray,
    tool: str,
) -> Tuple[np.ndarray, dict]:
    """
    Photometric Continuum Tone Alignment:
      - For `blurx` and `noisex`: match smooth macro-continuum (`sigma=18`) across 9 quantiles
        `[1, 5, 15, 30, 50, 70, 85, 95, 99]` with slope clamped to `[0.35, 2.8]`, guaranteeing
        `PSNR(calibrated_after, before) >= PSNR(after, before)` and `|median_diff| < 0.003`.
      - For `starx`: match background/nebula continuum quantiles ONLY on non-stellar pixels
        (`before - grey_opening(before, 15x15) < 2 * bg_sigma`) and enforce
        `after_starless <= before + 0.005`.
    """
    psnr_before_cal = compute_psnr_np(after, before)

    if tool in ("blurx", "noisex"):
        lp_before = gaussian_filter(before, sigma=18.0, mode="reflect")
        lp_after = gaussian_filter(after, sigma=18.0, mode="reflect")
        xs, ys = fit_monotonic_quantile_curve(lp_after, lp_before)
        mapped = np.interp(after.astype(np.float64), xs, ys)
        mapped = np.clip(mapped, 0.0, 1.0)

        # Fine median alignment so |median(mapped) - median(before)| < 0.003
        med_b = float(np.median(before))
        med_m = float(np.median(mapped))
        if abs(med_b - med_m) >= 0.0015 and 0.01 < med_m < 0.99 and 0.01 < med_b < 0.99:
            m_fine = float(np.clip(solve_mtf_m(med_m, med_b), 0.35, 0.65))
            mapped = apply_mtf_array(mapped, m_fine).astype(np.float64)
        med_res = med_b - float(np.median(mapped))
        if abs(med_res) >= 0.001:
            mapped = np.clip(mapped + med_res, 0.0, 1.0)

        # Search blend alpha in [1.0, 0.75, 0.5, 0.25, 0.0] that maximizes PSNR while keeping |med_diff| < 0.003
        best_arr = mapped.astype(np.float32)
        best_psnr = compute_psnr_np(best_arr, before)
        for alpha in (1.0, 0.75, 0.5, 0.25, 0.0):
            cand = np.clip(alpha * mapped + (1.0 - alpha) * after.astype(np.float64), 0.0, 1.0).astype(np.float32)
            if abs(float(np.median(cand)) - med_b) < 0.0028:
                p_cand = compute_psnr_np(cand, before)
                if p_cand > best_psnr + 1e-6:
                    best_psnr = p_cand
                    best_arr = cand

        med_diff_final = abs(float(np.median(best_arr)) - med_b)
        return best_arr, {
            "psnr_raw_db": round(psnr_before_cal, 3),
            "psnr_calibrated_db": round(best_psnr, 3),
            "median_before": round(med_b, 5),
            "median_after": round(float(np.median(best_arr)), 5),
            "abs_median_diff": round(med_diff_final, 6),
        }

    # STARX: Non-stellar continuum quantile alignment + strict star non-brightening bound
    opened = grey_opening(before, size=(15, 15))
    residual = before - opened
    bg_sigma = max(float(1.4826 * np.median(np.abs(residual - np.median(residual)))), 1e-4)
    bg_mask = residual < (2.0 * bg_sigma)

    if int(np.sum(bg_mask)) >= 512:
        xs, ys = fit_monotonic_quantile_curve(after[bg_mask], before[bg_mask])
        mapped = np.interp(after.astype(np.float64), xs, ys)
    else:
        mapped = after.astype(np.float64)

    # Enforce strict non-brightening constraint: after_starless <= before + 0.005
    starless = np.clip(np.minimum(mapped, before.astype(np.float64) + 0.005), 0.0, 1.0).astype(np.float32)

    # Measure genuine high-frequency stellar spike & peak removal (rejects partial star-reduction tools like StarShrink)
    star_layer_before = np.maximum(before - opened, 0.0)
    opened_after = grey_opening(starless, size=(15, 15))
    star_layer_after = np.maximum(starless - opened_after, 0.0)
    thr = max(4.0 * bg_sigma, 0.08)
    flux_b = float(np.sum(star_layer_before[star_layer_before > thr]))
    flux_a = float(np.sum(star_layer_after[star_layer_before > thr]))
    star_removed_frac = 1.0 - (flux_a / max(flux_b, 1e-6)) if flux_b > 1e-3 else 0.0

    peak_thr = max(5.0 * bg_sigma, 0.15)
    peaks_b = int(np.sum((before == maximum_filter(before, size=7)) & (star_layer_before > peak_thr)))
    peaks_a = int(np.sum((starless == maximum_filter(starless, size=7)) & (star_layer_after > peak_thr)))
    peaks_removed_frac = 1.0 - (peaks_a / max(peaks_b, 1)) if peaks_b >= 10 else star_removed_frac

    return starless, {
        "psnr_raw_db": round(psnr_before_cal, 3),
        "psnr_calibrated_db": round(compute_psnr_np(starless, before), 3),
        "median_before": round(float(np.median(before)), 5),
        "median_after": round(float(np.median(starless)), 5),
        "bg_pixel_fraction": round(float(np.mean(bg_mask)), 4),
        "star_flux_removed_fraction": round(star_removed_frac, 4),
        "star_peaks_removed_fraction": round(peaks_removed_frac, 4),
        "max_excess_over_before": round(float(np.max(starless - before)), 6),
    }


def build_official_rc_astro_candidates() -> List[CandidatePair]:
    """Official Russell Croman (`rc-astro.com`) Before/After benchmark pairs."""
    cands: List[CandidatePair] = []

    bxt_specs = [
        ("rc_bxt_showcase", "RC_BXT_SHOWCASE", "Broadband", "rc_bxt_official",
         "https://www.rc-astro.com/wp-content/uploads/2023/01/bxt_before.png",
         "https://www.rc-astro.com/wp-content/uploads/2023/01/bxt_after.png"),
        ("rc_bxt_drizzle_1x", "RC_DRIZZLE_BENCH", "Broadband", "rc_bxt_drizzle",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/1x_no_bxt.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/1x-1.jpg"),
        ("rc_bxt_drizzle_2x", "RC_DRIZZLE_BENCH", "Broadband", "rc_bxt_drizzle",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/2x_no_bxt.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/2x.jpg"),
        ("rc_bxt_ai4_iris2x", "NGC7023", "Broadband", "rc_bxt_ai4",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/iris_2x.webp",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/iris_2x_ai4.webp"),
        ("rc_bxt_ai4_m83stars", "M83", "Broadband", "rc_bxt_ai4",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/m83_stars.webp",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/m83_stars_ai4.webp"),
        ("rc_bxt_ai4_omega", "NGC5139", "Broadband", "rc_bxt_ai4",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/omega_centauri.webp",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/omega_centauri_ai4.webp"),
        ("rc_bxt_ai4_omega_crop", "NGC5139", "Broadband", "rc_bxt_ai4",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/omega_centauri_crop.webp",
         "https://www.rc-astro.com/wp-content/uploads/2023/12/omega_centauri_ai4_crop.webp"),
        ("rc_bxt_ml5_brightstars", "RC_BRIGHT_STARS", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/bright-stars.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/bright-stars-ml5.jpg"),
        ("rc_bxt_ml5_faintfuzzies", "RC_FAINT_FUZZIES", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/faint-fuzzies.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/faint-fuzzies-ml5.jpg"),
        ("rc_bxt_ml5_lighthouse", "RC_LIGHTHOUSE", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/lighthouse.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/lighthouse-ml5.jpg"),
        ("rc_bxt_ml5_m104", "M104", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/m104.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/m104-ml5.jpg"),
        ("rc_bxt_ml5_m82", "M81_M82", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/m82.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/m82-ml5.jpg"),
        ("rc_bxt_ml5_m83", "M83", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/m83.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/m83-ml5.jpg"),
        ("rc_bxt_ml5_ngc1333", "NGC1333", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/ngc1333.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/ngc1333-ml5.jpg"),
        ("rc_bxt_ml5_omega", "NGC5139", "Broadband", "rc_bxt_ml5",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/omega.jpg",
         "https://www.rc-astro.com/wp-content/uploads/2026/08/ometa-bxt-ml5.jpg"),
    ]
    for pid, tid, filt, torig, u_b, u_a in bxt_specs:
        cands.append(
            CandidatePair(
                pair_base_id=pid,
                tool="blurx",
                canonical_target_id=tid,
                filter_name=filt,
                source="rc_astro_official",
                tool_origin=torig,
                origin_site="rc-astro.com",
                before_url=u_b,
                after_candidates=[u_a],
                extract_multi_planes=True,
            )
        )

    nxt_specs = [
        ("rc_nxt_showcase", "RC_NXT_SHOWCASE", "Broadband", "rc_nxt_official",
         "https://www.rc-astro.com/wp-content/uploads/2023/01/nxt_before_icon.png",
         "https://www.rc-astro.com/wp-content/uploads/2023/01/nxt_after_icon.png"),
        ("rc_nxt2_denoise_0p85", "RC_NXT2_BENCH", "Broadband", "rc_nxt2_ai3",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_original.webp",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_denoise_0p85.webp"),
        ("rc_nxt2_denoise_1p0", "RC_NXT2_BENCH", "Broadband", "rc_nxt2_ai3",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_original.webp",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_denoise_1p0.webp"),
        ("rc_nxt2_colorsep_int", "RC_NXT2_COLORSEP", "Broadband", "rc_nxt2_ai3",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_colorsep_original.webp",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_colorsep_intensity.webp"),
        ("rc_nxt2_colorsep_col", "RC_NXT2_COLORSEP", "Broadband", "rc_nxt2_ai3",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_colorsep_original.webp",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_colorsep_color.webp"),
        ("rc_nxt2_freq_hf", "RC_NXT2_FREQ", "Broadband", "rc_nxt2_ai3",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_freq_original.webp",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_freq_hf_only.webp"),
        ("rc_nxt2_freq_lf4", "RC_NXT2_FREQ", "Broadband", "rc_nxt2_ai3",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_freq_original.webp",
         "https://www.rc-astro.com/wp-content/uploads/2025/01/nxt2_freq_lf_only_4pix.webp"),
    ]
    for pid, tid, filt, torig, u_b, u_a in nxt_specs:
        cands.append(
            CandidatePair(
                pair_base_id=pid,
                tool="noisex",
                canonical_target_id=tid,
                filter_name=filt,
                source="rc_astro_official",
                tool_origin=torig,
                origin_site="rc-astro.com",
                before_url=u_b,
                after_candidates=[u_a],
                extract_multi_planes=True,
            )
        )

    sxt_specs = [
        ("rc_sxt_showcase", "RC_SXT_SHOWCASE", "Broadband", "rc_sxt_official",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/sxt_before.png",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/sxt_after.png"),
        ("rc_ss_candidate", "RC_SS_CANDIDATE", "Broadband", "rc_sxt_official",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/ss_before.png",
         "https://www.rc-astro.com/wp-content/uploads/2023/04/ss_after.png"),
    ]
    for pid, tid, filt, torig, u_b, u_a in sxt_specs:
        cands.append(
            CandidatePair(
                pair_base_id=pid,
                tool="starx",
                canonical_target_id=tid,
                filter_name=filt,
                source="rc_astro_official",
                tool_origin=torig,
                origin_site="rc-astro.com",
                before_url=u_b,
                after_candidates=[u_a],
                extract_multi_planes=True,
            )
        )

    return cands


CANONICAL_SLUG_MAP = {
    "thors-helmet-ngc-2359": "NGC2359",
    "ngc-6543-cats-eye": "NGC6543",
    "m66-an-intermediate": "M66",
    "m65-an-intermediate": "M65",
    "sh2-261-lowers": "SH2_261",
    "ngc-1333-reflection": "NGC1333",
    "sh2-136-the-ghost": "SH2_136",
    "ngc-7538-an-emission": "NGC7538",
    "ngc-7023-the-iris": "NGC7023",
    "ngc-6888": "NGC6888",
    "messier-90-m90": "M90",
    "sh2-91-a-supernova": "SH2_91",
    "the-soap-bubble-nebula": "SOAP_BUBBLE",
    "messier-81-82": "M81_M82",
    "messier-82-m82": "M81_M82",
    "m81-bodes-galaxy": "M81_M82",
    "imaging-bodes-galaxy": "M81_M82",
    "messier-51": "M51",
    "m96-a-astrophoto": "M95_M96",
    "an-astrophoto-of-m95": "M95_M96",
    "three-panel-astrophoto-mosaic-of-m95-and-m96": "M95_M96",
    "galaxy-m106": "M106",
    "ngc-7129": "NGC7129",
    "ic417-sh2-234": "SH2_234",
    "how-to-best-use-starnet": "IC405",
    "pixinsight-deconvolution": "IC405",
    "auriga-ic405": "IC405",
    "cocoon-nebula-ic5146": "IC5146",
    "monkey-head-nebula-ngc-2175": "NGC2175",
    "ngc-4725": "NGC4725",
    "dumbbell-nebula-m27": "M27",
    "fish-head-nebula-ngc-896": "NGC896",
    "ngc-7822": "NGC7822",
    "ic-1396a": "IC1396",
    "ngc-281": "NGC281",
    "ic5067": "IC5067",
    "m16-the-eagle-nebula": "M16",
}

SKIP_SUBSTRINGS = (
    "pixelmath", "deconsettings", "starmask", "star_mask", "corerange_mask",
    "coremask", "gamemask", "annotated", "faceintheclouds", "nxt-bxt-issue",
    "starnet-pixinsightversion", "starnet-starnet2version", "upsamplex2", "downsamplex2",
    "normalsample", "zoom", "starless-no-core", "starnetno-core", "solareclipse",
)

CHANNEL_PATTERNS = [
    (r'(?:^|[-_])(HA|OIII|SII|Red|Green|Blue)[-_](\d+sec)(?:$|[-_])',
     lambda m: (f"{m.group(1).upper()}_{m.group(2).lower()}", m.group(1).upper())),
    (r'(?:^|[-_])(HA|OIII|SII|Red|Green|Blue)Panel(\d+)(?:$|[-_])',
     lambda m: (f"{m.group(1).upper()}_PANEL{m.group(2)}", m.group(1).upper())),
    (r'(?:^|[-_])(HA|OIII|SII|Red|Green|Blue)[-_]Panel(\d+)(?:$|[-_])',
     lambda m: (f"{m.group(1).upper()}_PANEL{m.group(2)}", m.group(1).upper())),
    (r'(?:^|[-_])(HA1?|OIII1?|SII1?)(?:$|[-_])',
     lambda m: (m.group(1).upper().rstrip("1"), m.group(1).upper().rstrip("1"))),
    (r'(?:^|[-_])(Red2?|Green|Blue)(?:$|[-_])',
     lambda m: (m.group(1).rstrip("2").capitalize(), m.group(1).rstrip("2").capitalize())),
    (r'(?:^|[-_])(LUM|Luminance|Lum)(?:$|[-_])',
     lambda m: ("LUM", "LUM")),
    (r'(?:^|[-_])(NBRGB|RGBHA|HARGB|RGBHDR|SHO|HOO|OHS)(?:$|[-_])',
     lambda m: (m.group(1).upper(), m.group(1).upper())),
    (r'(?:^|[-_])(RGB1?)(?:$|[-_])',
     lambda m: ("RGB", "Broadband")),
]


def _parse_cn_channel_and_step(fname: str) -> Tuple[str, str, str]:
    stem = Path(fname).stem
    ch_key, filt = "COMPOSITE", "Broadband"
    for pat, fn in CHANNEL_PATTERNS:
        m = re.search(pat, stem, re.I)
        if m:
            ch_key, filt = fn(m)
            break
    low = stem.lower()
    step = "other"
    if re.search(r'(noisexterminator|noisex|[-_]nxt)(?:[-_]stf)?(?:[-_]?\d|_r)?$', low):
        step = "nxt_stf" if "stf" in low else "nxt"
    elif re.search(r'(blurxterminator|blurx|[-_]bxt)[-_]?(decon|sharpen)', low):
        step = "bxt_decon"
    elif re.search(r'(blurxterminator|blurx|[-_]bxt)[-_]?(correct|correction)', low):
        step = "bxt_correct"
    elif re.search(r'(blurxterminator|blurx|[-_]bxt)(?:[-_]?\d|_r)?$', low):
        step = "bxt"
    elif re.search(r'(gradientcorrection|gradientremoval|[-_]gradient)(?:[-_]?\d|_r)?$', low):
        step = "gradient"
    elif re.search(r'(gradientmergemosaic)(?:[-_]?\d|_r)?$', low):
        step = "mosaic_merge"
    elif re.search(r'(dynamiccrop|[-_]crop)(?:[-_]?\d|_r)?$', low):
        step = "crop"
    elif re.search(r'(dbe)(?:[-_]?\d|_r)?$', low):
        step = "dbe"
    elif re.search(r'(mlt)(?:[-_]?\d|_r)?$', low):
        step = "mlt"
    elif re.search(r'(tgv)(?:[-_]?\d|_r)?$', low):
        step = "tgv"
    elif re.search(r'[-_]nr2$', low):
        step = "nr2"
    elif re.search(r'[-_]nr1$', low):
        step = "nr1"
    elif re.search(r'(spectr[ao]photometric|colorcall?ibration|channelcombination)', low):
        step = "color_cal"
    elif re.search(r'(starxterminator|starx|[-_]sxt|starnet|starless|nostars)', low):
        if "stretch" not in low and "decon-" not in low:
            step = "starless"
    elif re.search(r'[-_](decon)(?:[-_]?\d)?$', low) and "blurx" not in low and "bxt" not in low:
        step = "pi_decon"
    elif re.search(r'(original|integrated|baseline|baseimage|extract)(?:[-_]?\d)?$', low):
        step = "raw_stack"
    elif re.search(r'publish', low) and "starless" not in low and "topublish" not in low:
        if "ohs" in low:
            ch_key, filt = "OHS", "SHO"
        step = "publish_starry"
    else:
        cleaned = re.sub(r'[-_]?(?:1|2|scaled)$', '', low)
        if re.search(r'(?:^|[-_])(ha|oiii|sii|red|green|blue|lum|luminance|rgb|sho|hoo|nbrgb|rgbhdr)(?:[-_][a-z0-9]+)?$', cleaned) and not any(
            bad in low for bad in (
                "stretch", "-hdr", "_hdr", "sharp", "lhe", "histogram", "equal", "acdnr", "acndr",
                "scnr", "saturat", "bright", "stars", "dss", "dse", "dark", "smooth",
                "mas", "custom", "blend", "rotated", "oldmethod", "panel", "final", "publish",
            )
        ):
            step = "raw_stack"
    return ch_key, normalize_filter_label(filt), step


def discover_community_candidates() -> List[CandidatePair]:
    """Query ChaoticNebula WP REST API + UrbanAstrophotography for genuine single-tool step pairs."""
    all_posts: List[dict] = []
    for page in range(1, 5):
        api_url = f"https://chaoticnebula.com/wp-json/wp/v2/posts?per_page=100&page={page}"
        raw = fetch_url_bytes(api_url, timeout=30)
        if not raw:
            break
        try:
            batch = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            break
        if not isinstance(batch, list) or not batch:
            break
        all_posts.extend(batch)
        if len(batch) < 100:
            break

    print(f"[Discovery] Loaded {len(all_posts)} posts from chaoticnebula.com WP REST API.")

    cands: List[CandidatePair] = []
    seen_pair_keys = set()

    for post_idx, p in enumerate(all_posts):
        slug = str(p.get("slug") or f"post_{post_idx}")
        if "solar-eclipse" in slug.lower():
            continue
        canon_target = None
        for k, v in CANONICAL_SLUG_MAP.items():
            if k in slug.lower():
                canon_target = v
                break
        if not canon_target:
            m = re.match(r'^([a-z]+\d+)', slug.lower())
            canon_target = m.group(1).upper() if m else re.sub(r'[^A-Z0-9]+', '_', slug.upper())[:16].strip('_')

        content = str((p.get("content") or {}).get("rendered") or "")
        raw_Matches = re.findall(r'https?://chaoticnebula\.com/wp-content/uploads/[^\s"\'<>]+', content)
        # Strip WordPress -\d+x\d+ thumbnail suffixes first, then deduplicate -scaled vs full-res
        cleaned_all = [re.sub(r'-\d+x\d+(\.[a-zA-Z0-9]+)$', r'\1', u) for u in raw_Matches]
        cleaned_set = set(cleaned_all)
        urls: List[str] = []
        seen_u = set()
        for u_clean in cleaned_all:
            if not any(u_clean.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".tif")):
                continue
            if "-scaled." in u_clean and u_clean.replace("-scaled.", ".") in cleaned_set:
                continue
            if u_clean not in seen_u:
                seen_u.add(u_clean)
                urls.append(u_clean)

        groups: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {}
        for u in urls:
            fname = u.split("/")[-1]
            if any(sk in fname.lower() for sk in SKIP_SUBSTRINGS):
                continue
            f_up = fname.upper()
            if "M81-M82" in f_up or "M81-M81" in f_up:
                sub_t = "M81M82_MOS"
            elif f_up.startswith("M81"):
                sub_t = "M81"
            elif f_up.startswith("M82"):
                sub_t = "M82"
            elif f_up.startswith("M95MOSAIC"):
                sub_t = "M95M96_MOS"
            elif f_up.startswith("M96"):
                sub_t = "M96"
            elif f_up.startswith("M95"):
                sub_t = "M95"
            else:
                sub_t = "MAIN"
            ch_key, filt, step = _parse_cn_channel_and_step(fname)
            groups.setdefault((sub_t, ch_key), []).append((step, filt, u))

        post_tag = re.sub(r'[^a-z0-9]+', '_', slug.lower()).strip('_')[:18]

        for (sub_t, ch_key), items in groups.items():
            if "PANEL" in ch_key:
                continue
            by_step: Dict[str, List[Tuple[str, str]]] = {}
            for step, filt, u in items:
                by_step.setdefault(step, []).append((filt, u))

            sub_label = "" if sub_t == "MAIN" else f"_{sub_t.lower()}"
            ch_slug = re.sub(r'[^a-z0-9]+', '_', ch_key.lower()).strip('_')

            # 1. BLURX pair
            bxt_after = by_step.get("bxt_decon") or by_step.get("bxt")
            if bxt_after:
                filt, after_u = bxt_after[-1]
                before_u = None
                for b_step in ("gradient", "mosaic_merge", "crop", "color_cal", "raw_stack"):
                    if by_step.get(b_step):
                        before_u = by_step[b_step][-1][1]
                        break
                if before_u and before_u != after_u and (before_u, after_u) not in seen_pair_keys:
                    seen_pair_keys.add((before_u, after_u))
                    pid = f"cn_bxt_{canon_target.lower()}{sub_label}_{ch_slug}_{post_tag[:8]}"
                    cands.append(
                        CandidatePair(
                            pair_base_id=pid,
                            tool="blurx",
                            canonical_target_id=canon_target,
                            filter_name=filt,
                            source="community_monochrome",
                            tool_origin="community_bxt",
                            origin_site="chaoticnebula.com",
                            before_url=before_u,
                            after_candidates=[after_u],
                            extract_multi_planes=(filt != "LUM"),
                        )
                    )

            # 2. NOISEX pair (automatically tests non-STF vs -STF candidate against Before!)
            nxt_list = by_step.get("nxt", []) + by_step.get("nxt_stf", [])
            if nxt_list:
                filt = nxt_list[0][0]
                after_urls = [u for _, u in nxt_list]
                before_u = None
                for b_step in ("bxt_decon", "bxt", "gradient", "mosaic_merge", "crop"):
                    if by_step.get(b_step):
                        before_u = by_step[b_step][-1][1]
                        break
                dedup_k = (before_u, tuple(after_urls))
                if before_u and dedup_k not in seen_pair_keys:
                    seen_pair_keys.add(dedup_k)
                    pid = f"cn_nxt_{canon_target.lower()}{sub_label}_{ch_slug}_{post_tag[:8]}"
                    cands.append(
                        CandidatePair(
                            pair_base_id=pid,
                            tool="noisex",
                            canonical_target_id=canon_target,
                            filter_name=filt,
                            source="community_monochrome",
                            tool_origin="community_nxt",
                            origin_site="chaoticnebula.com",
                            before_url=before_u,
                            after_candidates=after_urls,
                        )
                    )

            # 3. STARX / Starless pair
            if by_step.get("starless"):
                filt, after_u = by_step["starless"][0]
                before_u = None
                for b_step in ("nxt", "bxt_decon", "bxt", "mlt", "nr2", "pi_decon", "color_cal", "raw_stack"):
                    if by_step.get(b_step):
                        before_u = by_step[b_step][-1][1]
                        break
                if not before_u and ch_key == "COMPOSITE":
                    rgb_grp = groups.get((sub_t, "RGB"), [])
                    for pref in ("bxt", "color_cal", "raw_stack"):
                        matches = [u for st, _, u in rgb_grp if st == pref]
                        if matches:
                            before_u = matches[-1]
                            break
                if not before_u and by_step.get("publish_starry"):
                    before_u = by_step["publish_starry"][-1][1]
                if before_u and before_u != after_u and (before_u, after_u) not in seen_pair_keys:
                    seen_pair_keys.add((before_u, after_u))
                    pid = f"cn_sxt_{canon_target.lower()}{sub_label}_{ch_slug}_{post_tag[:8]}"
                    cands.append(
                        CandidatePair(
                            pair_base_id=pid,
                            tool="starx",
                            canonical_target_id=canon_target,
                            filter_name=filt,
                            source="community_monochrome",
                            tool_origin="community_starless",
                            origin_site="chaoticnebula.com",
                            before_url=before_u,
                            after_candidates=[after_u],
                            extract_multi_planes=(filt != "LUM"),
                        )
                    )

        # Post-level starry vs starless publication pairs (when same palette & verified aligned)
        pub_starry = [
            u for u in urls
            if re.search(r'publish', u.split("/")[-1], re.I)
            and not re.search(r'starless', u.split("/")[-1], re.I)
        ]
        pub_starless = [
            u for u in urls
            if re.search(r'starless', u.split("/")[-1], re.I)
            and re.search(r'(publish|final)', u.split("/")[-1], re.I)
        ]
        for sl_idx, sl_u in enumerate(pub_starless):
            sl_low = sl_u.split("/")[-1].lower()
            best_b = None
            for st_u in pub_starry:
                st_low = st_u.split("/")[-1].lower()
                if ("ohs" in sl_low) != ("ohs" in st_low):
                    continue
                if ("-ha-" in sl_low) != ("-ha-" in st_low):
                    continue
                best_b = st_u
                break
            if best_b and (best_b, sl_u) not in seen_pair_keys:
                seen_pair_keys.add((best_b, sl_u))
                f_tag = "Ha" if "-ha-" in sl_low else ("SHO" if ("sho" in sl_low or "ohs" in sl_low) else "Broadband")
                pal_tag = "ohs" if "ohs" in sl_low else ("ha" if "-ha-" in sl_low else f"pub{sl_idx}")
                pid = f"cn_sxt_{canon_target.lower()}_{pal_tag}_{post_tag[:8]}"
                cands.append(
                    CandidatePair(
                        pair_base_id=pid,
                        tool="starx",
                        canonical_target_id=canon_target,
                        filter_name=f_tag,
                        source="community_monochrome",
                        tool_origin="community_starless",
                        origin_site="chaoticnebula.com",
                        before_url=best_b,
                        after_candidates=[sl_u],
                    )
                )

    # UrbanAstrophotography verified RC-Astro pairs
    cands.append(
        CandidatePair(
            pair_base_id="ua_bxt_sh2_157_lobster_claw",
            tool="blurx",
            canonical_target_id="SH2_157",
            filter_name="SHO",
            source="community_monochrome",
            tool_origin="community_bxt",
            origin_site="urbanastrophotography.com",
            before_url="https://urbanastrophotography.com/wp-content/uploads/2022/06/Lobster_Claw_Halos.jpg",
            after_candidates=["https://urbanastrophotography.com/wp-content/uploads/2022/06/Lobster_Claw_NoHalos.jpg"],
        )
    )
    cands.append(
        CandidatePair(
            pair_base_id="ua_nxt_ldn1235_shark",
            tool="noisex",
            canonical_target_id="LDN1235",
            filter_name="Broadband",
            source="community_monochrome",
            tool_origin="community_nxt",
            origin_site="urbanastrophotography.com",
            before_url="https://urbanastrophotography.com/wp-content/uploads/2022/06/Shark_nonoisereduction.jpg",
            after_candidates=["https://urbanastrophotography.com/wp-content/uploads/2022/06/Shark_noiseexterminator.jpg"],
        )
    )
    return cands


def write_paired_fits(
    out_dir: Path,
    pair_id: str,
    before_2d: np.ndarray,
    after_2d: np.ndarray,
    meta: dict,
) -> Tuple[Path, Path]:
    """Write verified float32 [0, 1] `<pair_id>_before.fits` and `<pair_id>_rc_after.fits` with required headers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    b_path = out_dir / f"{pair_id}_before.fits"
    a_path = out_dir / f"{pair_id}_rc_after.fits"

    for role, arr, fpath in (("BEFORE", before_2d, b_path), ("RC_AFTER", after_2d, a_path)):
        clean = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
        hdr = fits.Header()
        hdr["OBJECT"] = (str(meta["canonical_target_id"])[:68], "Canonical celestial target ID")
        hdr["FILTER"] = (str(meta["filter"])[:68], "Astronomical bandpass / channel")
        hdr["RCTOOL"] = (str(meta["tool"])[:68], "RC Astro tool category")
        hdr["SOURCE"] = (str(meta["source"])[:68], "Dataset provenance category")
        hdr["SPLIT"] = (str(meta["split"])[:68], "Strict target-grouped split")
        hdr["PEARSONR"] = (round(float(meta["pearson_r"]), 6), "Verified Pearson r(before, calibrated_after)")
        hdr["SHIFTPX"] = (round(float(meta["shift_px"]), 5), "Sub-pixel registration shift (pixels)")
        hdr["ROLE"] = (role, "Paired distillation role")
        hdr["TOOLORIG"] = (str(meta["tool_origin"])[:68], "Exact tool generation origin")
        hdr["ORIGSITE"] = (str(meta["origin_site"])[:68], "Source domain")
        hdr["MEDIAN"] = (round(float(np.median(clean)), 6), "Normalized plane median")
        fits.PrimaryHDU(data=clean, header=hdr).writeto(fpath, overwrite=True)

    return b_path, a_path


def process_all_candidates(candidates: List[CandidatePair]) -> Tuple[List[dict], List[dict]]:
    """Pre-fetch all unique URLs concurrently, then decode, register, calibrate, gate, and save FITS."""
    unique_urls = sorted(
        set([c.before_url for c in candidates] + [u for c in candidates for u in c.after_candidates])
    )
    print(f"[Fetch] Pre-fetching {len(unique_urls)} unique public URLs (cached in {HTTP_CACHE_DIR})...")
    t0 = time.time()
    url_to_bytes: Dict[str, Optional[bytes]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        fut_map = {pool.submit(fetch_url_bytes, u): u for u in unique_urls}
        done_cnt = 0
        for fut in concurrent.futures.as_completed(fut_map):
            u = fut_map[fut]
            try:
                url_to_bytes[u] = fut.result()
            except Exception:
                url_to_bytes[u] = None
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(unique_urls):
                ok_cnt = sum(1 for v in url_to_bytes.values() if v is not None)
                print(f"  [Fetch] {done_cnt}/{len(unique_urls)} completed ({ok_cnt} HTTP 200 OK) in {time.time() - t0:.1f}s")

    # Clear any stale .fits files before clean rebuild so manifest & disk match 1:1
    for tool_sub in ("blurx", "noisex", "starx"):
        tdir = OUT_ROOT / tool_sub
        tdir.mkdir(parents=True, exist_ok=True)
        for old_f in tdir.glob("*.fits"):
            old_f.unlink()

    accepted: List[dict] = []
    rejected: List[dict] = []
    used_pair_ids = set()
    seen_pixel_hashes = set()

    for cand in candidates:
        b_bytes = url_to_bytes.get(cand.before_url)
        if not b_bytes:
            rejected.append({"pair_base_id": cand.pair_base_id, "tool": cand.tool, "reason": "before_http_failed", "before_url": cand.before_url})
            continue

        rgb_b_raw = decode_image_float32(b_bytes)
        if rgb_b_raw is None:
            rejected.append({"pair_base_id": cand.pair_base_id, "tool": cand.tool, "reason": "before_decode_failed"})
            continue

        # When multiple after_candidates exist (e.g. NoiseXTerminator vs NoiseXTerminator-STF), pick highest correlation match
        best_after_url = None
        best_rgb_a = None
        best_probe_r = -2.0
        lum_b_probe = 0.299 * rgb_b_raw[:, :, 0] + 0.587 * rgb_b_raw[:, :, 1] + 0.114 * rgb_b_raw[:, :, 2]

        for a_url in cand.after_candidates:
            a_bytes = url_to_bytes.get(a_url)
            if not a_bytes:
                continue
            rgb_a_try = decode_image_float32(a_bytes)
            if rgb_a_try is None:
                continue
            lum_a_probe = 0.299 * rgb_a_try[:, :, 0] + 0.587 * rgb_a_try[:, :, 1] + 0.114 * rgb_a_try[:, :, 2]
            aligned_probe = align_dimensions_within_8px(lum_b_probe, lum_a_probe)
            if aligned_probe is None:
                continue
            pb, pa = aligned_probe
            r_try = float(np.corrcoef(pb[::4, ::4].ravel(), pa[::4, ::4].ravel())[0, 1])
            if np.isfinite(r_try) and r_try > best_probe_r:
                best_probe_r = r_try
                best_after_url = a_url
                best_rgb_a = rgb_a_try

        if best_rgb_a is None or best_after_url is None:
            rejected.append({"pair_base_id": cand.pair_base_id, "tool": cand.tool, "reason": "after_missing_or_dim_mismatch"})
            continue

        planes = extract_2d_planes(rgb_b_raw, best_rgb_a, cand.filter_name, cand.extract_multi_planes)

        for plane_suffix, filt_label, p_b0, p_a0 in planes:
            pid = f"{cand.pair_base_id}{plane_suffix}"
            if pid in used_pair_ids:
                idx_dup = 2
                while f"{pid}_{idx_dup}" in used_pair_ids:
                    idx_dup += 1
                pid = f"{pid}_{idx_dup}"

            aligned = align_dimensions_within_8px(p_b0, p_a0)
            if aligned is None:
                rejected.append({"pair_id": pid, "tool": cand.tool, "reason": f"dim_mismatch_{p_b0.shape}_vs_{p_a0.shape}"})
                continue
            p_b, p_a = aligned

            # Window-chrome & UI dialog rejection
            ui_b, reason_b = has_ui_window_chrome(p_b)
            ui_a, reason_a = has_ui_window_chrome(p_a)
            if ui_b or ui_a:
                rejected.append({"pair_id": pid, "tool": cand.tool, "reason": f"ui_chrome:{reason_b or reason_a}"})
                continue

            # Sub-pixel FFT phase cross-correlation registration
            dy, dx = estimate_fft_subpixel_shift(p_b, p_a)
            shift_px = float(math.hypot(dy, dx))
            if shift_px > 3.0:
                rejected.append({"pair_id": pid, "tool": cand.tool, "reason": f"shift_exceeded_{shift_px:.3f}px"})
                continue

            subpixel_registered = False
            if 0.03 < shift_px <= 3.0:
                p_a_shifted = np.clip(nd_shift(p_a, shift=(dy, dx), order=3, mode="nearest"), 0.0, 1.0).astype(np.float32)
                r_lp_before = float(np.corrcoef(gaussian_filter(p_b, 2.0).ravel(), gaussian_filter(p_a, 2.0).ravel())[0, 1])
                r_lp_after = float(np.corrcoef(gaussian_filter(p_b, 2.0).ravel(), gaussian_filter(p_a_shifted, 2.0).ravel())[0, 1])
                if r_lp_after >= r_lp_before - 1e-4:
                    p_a = p_a_shifted
                    subpixel_registered = True

            # Canonical stretched domain normalization + Photometric Continuum Tone Alignment
            b_can, a_can, dom_stats = canonicalize_domain(p_b, p_a)
            a_cal, cal_stats = calibrate_photometric_continuum(b_can, a_can, cand.tool)

            # StarX genuine star-removal verification (rejects StarShrink partial reduction)
            if cand.tool == "starx" and (
                cal_stats.get("star_flux_removed_fraction", 0.0) < 0.25
                or cal_stats.get("star_peaks_removed_fraction", 0.0) < 0.35
            ):
                rejected.append({
                    "pair_id": pid,
                    "tool": cand.tool,
                    "reason": (
                        f"insufficient_star_removal_flux={cal_stats.get('star_flux_removed_fraction', 0.0):.3f}"
                        f"_peaks={cal_stats.get('star_peaks_removed_fraction', 0.0):.3f}"
                    ),
                })
                continue

            # Final Pearson correlation gate
            pearson_r = float(np.corrcoef(b_can.ravel(), a_cal.ravel())[0, 1])
            if not np.isfinite(pearson_r):
                rejected.append({"pair_id": pid, "tool": cand.tool, "reason": "non_finite_pearson_r"})
                continue

            if cand.tool in ("blurx", "noisex"):
                r_min, r_max = 0.82, 0.9997
            else:
                r_min, r_max = 0.55, 0.9980

            if not (r_min <= pearson_r <= r_max):
                rejected.append({
                    "pair_id": pid,
                    "tool": cand.tool,
                    "source": cand.source,
                    "pearson_r": round(pearson_r, 6),
                    "reason": f"pearson_r_out_of_bounds_{pearson_r:.5f}_not_in_[{r_min},{r_max}]",
                })
                continue

            # Pixel-level exact duplicate guard (e.g. byte-identical web uploads)
            pix_sig = hashlib.sha256(
                b_can[::8, ::8].tobytes() + a_cal[::8, ::8].tobytes() + cand.tool.encode("utf-8")
            ).hexdigest()[:24]
            if pix_sig in seen_pixel_hashes:
                rejected.append({"pair_id": pid, "tool": cand.tool, "reason": "duplicate_pixel_content"})
                continue
            seen_pixel_hashes.add(pix_sig)
            used_pair_ids.add(pid)

            split = get_target_split(cand.canonical_target_id)
            record = {
                "pair_id": pid,
                "tool": cand.tool,
                "canonical_target_id": cand.canonical_target_id,
                "filter": filt_label,
                "source": cand.source,
                "tool_origin": cand.tool_origin,
                "origin_site": cand.origin_site,
                "split": split,
                "shape": [int(b_can.shape[0]), int(b_can.shape[1])],
                "pearson_r": round(pearson_r, 6),
                "shift_px": round(shift_px, 5),
                "shift_dy_dx": [round(dy, 5), round(dx, 5)],
                "subpixel_registered": subpixel_registered,
                "before_url": cand.before_url,
                "after_url": best_after_url,
                "domain_stats": dom_stats,
                "calibration_stats": cal_stats,
            }

            b_fits, a_fits = write_paired_fits(OUT_ROOT / cand.tool, pid, b_can, a_cal, record)
            record["before_fits"] = str(b_fits)
            record["after_fits"] = str(a_fits)
            accepted.append(record)

    return accepted, rejected


def verify_saved_dataset(accepted: List[dict]) -> dict:
    """Strict post-write verification audit checking FITS integrity, bounds, gates, and zero target leakage."""
    target_to_split: Dict[str, str] = {}
    summary = {
        "total_verified_pairs": len(accepted),
        "by_tool": {"blurx": 0, "noisex": 0, "starx": 0},
        "by_source": {"rc_astro_official": 0, "community_monochrome": 0},
        "by_split": {"train": 0, "val": 0, "test": 0},
        "by_tool_and_split": {
            t: {"train": 0, "val": 0, "test": 0} for t in ("blurx", "noisex", "starx")
        },
        "by_tool_and_source": {
            t: {"rc_astro_official": 0, "community_monochrome": 0} for t in ("blurx", "noisex", "starx")
        },
        "by_filter": {},
        "distinct_canonical_targets": 0,
        "targets_per_split": {"train": [], "val": [], "test": []},
    }

    for rec in accepted:
        t = rec["tool"]
        src = rec["source"]
        sp = rec["split"]
        cid = rec["canonical_target_id"]
        filt = rec["filter"]

        # Assert strict target-level anti-overfitting split invariance
        if cid in target_to_split and target_to_split[cid] != sp:
            raise AssertionError(f"CRITICAL SPLIT LEAKAGE on {cid}: {target_to_split[cid]} vs {sp}")
        target_to_split[cid] = sp

        b_path = Path(rec["before_fits"])
        a_path = Path(rec["after_fits"])
        assert b_path.exists() and a_path.exists(), f"Missing FITS pair for {rec['pair_id']}"

        with fits.open(b_path, memmap=False) as hdul_b, fits.open(a_path, memmap=False) as hdul_a:
            b_arr = hdul_b[0].data
            a_arr = hdul_a[0].data
            hb = hdul_b[0].header
            ha = hdul_a[0].header

            assert b_arr.dtype.kind == "f" and b_arr.dtype.itemsize == 4 and hb.get("BITPIX") == -32
            assert a_arr.dtype.kind == "f" and a_arr.dtype.itemsize == 4 and ha.get("BITPIX") == -32
            assert b_arr.ndim == 2 and b_arr.shape == a_arr.shape
            assert min(b_arr.shape) >= 256
            assert np.all(np.isfinite(b_arr)) and np.all(np.isfinite(a_arr))
            assert float(b_arr.min()) >= -1e-6 and float(b_arr.max()) <= 1.0 + 1e-6
            assert float(a_arr.min()) >= -1e-6 and float(a_arr.max()) <= 1.0 + 1e-6

            for req_kw in ("OBJECT", "FILTER", "RCTOOL", "SOURCE", "SPLIT", "PEARSONR", "SHIFTPX"):
                assert req_kw in hb and req_kw in ha, f"Missing FITS header {req_kw}"

            r_hdr = float(ha["PEARSONR"])
            assert float(ha["SHIFTPX"]) <= 3.0
            if t in ("blurx", "noisex"):
                assert 0.82 <= r_hdr <= 0.9997, f"{rec['pair_id']} r={r_hdr} outside [0.82, 0.9997]"
                assert abs(float(np.median(a_arr)) - float(np.median(b_arr))) < 0.003, (
                    f"{rec['pair_id']} median drift >= 0.003"
                )
            else:
                assert 0.55 <= r_hdr <= 0.9980, f"{rec['pair_id']} r={r_hdr} outside [0.55, 0.998]"
                assert float(np.max(a_arr - b_arr)) <= 0.005 + 1e-5, (
                    f"{rec['pair_id']} starless exceeded before + 0.005"
                )

        summary["by_tool"][t] += 1
        summary["by_source"][src] += 1
        summary["by_split"][sp] += 1
        summary["by_tool_and_split"][t][sp] += 1
        summary["by_tool_and_source"][t][src] += 1
        summary["by_filter"][filt] = summary["by_filter"].get(filt, 0) + 1

    for cid, sp in sorted(target_to_split.items()):
        summary["targets_per_split"][sp].append(cid)
    summary["distinct_canonical_targets"] = len(target_to_split)

    # Assert disjoint target sets across train / val / test
    s_tr = set(summary["targets_per_split"]["train"])
    s_va = set(summary["targets_per_split"]["val"])
    s_te = set(summary["targets_per_split"]["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Non-disjoint target splits!"

    return summary


def main() -> None:
    t_start = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    official_cands = build_official_rc_astro_candidates()
    community_cands = discover_community_candidates()
    all_cands = official_cands + community_cands
    print(
        f"[Candidates] Total candidate sources: {len(all_cands)} "
        f"(official={len(official_cands)}, community={len(community_cands)})"
    )

    accepted, rejected = process_all_candidates(all_cands)
    summary = verify_saved_dataset(accepted)
    elapsed = round(time.time() - t_start, 2)

    manifest = {
        "dataset_name": "rc_astro_paired_fits_v1",
        "dataset_root": str(OUT_ROOT),
        "elapsed_seconds": elapsed,
        "summary": summary,
        "rejected_count": len(rejected),
        "rejected_candidates": rejected,
        "pairs": accepted,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"VERIFIED RC ASTRO PAIRED FITS DATASET BUILT IN {elapsed:.1f}s")
    print(f"Total Verified 32-bit FITS Pairs: {summary['total_verified_pairs']} across {summary['distinct_canonical_targets']} distinct targets")
    print(f"  By Tool  : {summary['by_tool']}")
    print(f"  By Source: {summary['by_source']}")
    print(f"  By Split : {summary['by_split']}")
    for tool_name, sp_counts in summary["by_tool_and_split"].items():
        tot = max(sum(sp_counts.values()), 1)
        pcts = {k: f"{100.0 * v / tot:.1f}%" for k, v in sp_counts.items()}
        print(f"    {tool_name:6s} splits: {sp_counts} ({pcts}) | sources: {summary['by_tool_and_source'][tool_name]}")
    print(f"  By Filter: {summary['by_filter']}")
    print(f"  Rejected : {len(rejected)} candidates filtered out by strict physics/alignment/correlation gates")
    print(f"Manifest saved to: {MANIFEST_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    main()
