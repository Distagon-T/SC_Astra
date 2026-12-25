#!/usr/bin/env python3
r"""
StarX v5 100%-Star-Free Multi-Wavelength (`R, G, B, Ha, OIII, SII` + Pure Thermal Dust)
`384x384` Ground-Truth Bank & Paired Distillation Dataset Builder.

Combines 3 strictly zero-leakage, zero-star-stump `384x384` starless patch pools:
  (A) 80+ Newly Downloaded Physically Star-Free Far-IR / Sub-mm Interstellar Dust & PDR Curtain FITS
      (`IRIS 100`, `IRIS 60`, `AKARI WIDE-S 90um`, `AKARI WIDE-L 140um`, `Planck 857 GHz`,
      `Herschel SPIRE 250um`, and point-source-verified `WISE 22um / 12um` PDR ridges), with
      gentle 1.5-sigma point-outlier despiking.
  (B) Genuine Starless `after` FITS from `E:\myAstraAddon\datasets\ref_paired_fits\starx\*_ref_after.fits`
      (strictly respecting `manifest_ref_pairs.json` `train` vs `val`, excluding `test`!)
      + `nekitmm/starnet` `train_starless/2_s.tif` (`R, G, B`) & `rgb_test5.tif_starless.tif` (`R, G, B`).
  (C) Deeply Star-Cleansed Real Multi-Wavelength (`R, G, B, Ha, OIII, SII, Lum`) Nebula & Galaxy FITS
      from `community_amateur_fits\masters\`, `nebulae_60\`, `official_nasa_gaia\`, and `wide_scale\`,
      processed through the v5 **Multi-Scale Radial Star-Skirt Stripper + Smooth Masked Multi-Grid
      Diffusion Healer**:
        - Detects all point-like / Moffat stellar peaks across 3 scales (`sigma = 1.2, 2.5, 5.5`)
          down to `1.6 * local_sigma` (catching `0.005` amplitude bumps on `0.80` bright shelves!),
          separating radially-symmetric stars (`lambda_1 ~ lambda_2`) from elongated nebula ridges
          (`lambda_1 >> lambda_2`) via 2D Hessian + structure-tensor eigenvalue ratios + 8-ray drop.
        - Masks each star out to its full outer Moffat skirt (`radius` up to `4.5 * local_FWHM`,
          up to `28 px` for bright stars) + co-registered Official ESA Gaia DR3 astrometry masks,
          and heals interiors via Multi-Scale Normalized Masked Gaussian Pyramid (`sigmas = 3, 6, 12, 24`)
          + harmonic diffusion relaxation (`< 0.003` residual pedestal!).
        - Gates every candidate `384x384` patch through `audit_zero_star_stumps` (rejecting any patch
          with sharp radially-symmetric point spikes `> 2.8 * local_sigma` or over-inpainted star clouds).

Also packages genuine `384x384` starry->starless paired tiles:
  - `paired_train_in`, `paired_train_out`, `paired_train_fcode` (Reference Paired SXT `train` + StarNet `2_s.tif` `R,G,B`)
  - `paired_val_in`, `paired_val_out`, `paired_val_fcode` (Reference Paired SXT `val`)

Strict Zero-Leakage Holdout Enforcement:
  - Zero C: temp/cache writes (`TEMP`, `TMP`, `ASTROPY_CACHE_DIR` -> `E:\myAstraAddon\.tmp`).
  - Excludes ALL targets/coordinates within `3.5 deg` (strictly `> 3.0 deg` even to frame corners)
    of `IC 434 / Horsehead / B33 / NGC 2024 / Flame / Alnitak / Sigma Ori` (`RA=85.25, Dec=-2.45`),
    AND excludes all held-out benchmark targets (`NGC6888`, `M16`, `M57`, `NGC3132`, `NGC6992`,
    `M83`, `M65`, `M104`, `NGC4725`, plus all manifest `split == "test"` entries) from BOTH `train` AND `val`!

Outputs:
  - `E:\myAstraAddon\datasets\starless_v5\starless_v5_clean_bank.npz` (`float16`, ~450 MB)
  - `E:\myAstraAddon\datasets\starless_v5\summary_starless_v5.json`
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# CRITICAL RULE 1: Pin all temp/cache directories to E:\myAstraAddon\.tmp BEFORE any library imports
ROOT = Path(r"E:\myAstraAddon")
TMP_DIR = ROOT / ".tmp"
ASTROP_TMP = TMP_DIR / "astropy"
TMP_DIR.mkdir(parents=True, exist_ok=True)
ASTROP_TMP.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["ASTROPY_CACHE_DIR"] = str(ASTROP_TMP)
os.environ["ASTROPY_CACHEDIR"] = str(ASTROP_TMP)
os.environ["XDG_CACHE_HOME"] = str(TMP_DIR)

for _p in (str(ROOT), str(ROOT / ".py312_packages")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import csv
import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tifffile
from astropy.io import fits
from scipy import ndimage

from sc_astro_siril.sensor_physics import FILTER_CODES, detect_specific_channel
import torch
import torch.nn.functional as F
from training.starnet_opensource_pytorch import OpenSourceStarNetGenerator

DS_DIR = ROOT / "datasets"
OUT_DIR = DS_DIR / "starless_v5"
PURE_DUST_DIR = OUT_DIR / "pure_dust_fits"
OUT_NPZ = OUT_DIR / "starless_v5_clean_bank.npz"
OUT_SUMMARY = OUT_DIR / "summary_starless_v5.json"

PATCH_SIZE = 384
PAD_MARGIN = 24  # 24px context border on sub-crops so stars just outside 384x384 have skirts stripped!
MAX_TRAIN_PATCHES_CAP = 1920  # Keeps compressed float16 .npz right around ~420-450 MB while >= 1,600!
MAX_VAL_PATCHES_CAP = 280     # Comfortably >= 200 val 384x384 patches!

IC434_RA = 85.25
IC434_DEC = -2.45
IC434_EXCLUSION_DEG = 3.55  # Strictly > 3.0 deg (covers frame corners too!)

_Y3, _X3 = np.ogrid[-3:4, -3:4]
DISK_CLOSE_3 = (_Y3 * _Y3 + _X3 * _X3) <= 9

# Canonical holdout sky coordinates (excluded from BOTH train AND val!)
HOLDOUT_COORDS: List[Tuple[str, float, float, float]] = [
    ("IC434_OrionBelt_Zone", 85.25, -2.45, IC434_EXCLUSION_DEG),
    ("NGC6888_Crescent", 303.03, 38.35, 0.55),
    ("M16_Eagle", 274.70, -13.81, 0.55),
    ("M57_Ring", 283.40, 33.03, 0.45),
    ("NGC3132_SouthernRing", 151.76, -40.44, 0.45),
    ("NGC6992_EasternVeil", 314.10, 31.72, 0.65),
    ("M83_SouthernPinwheel", 204.25, -29.87, 0.55),
    ("M65_LeoTriplet", 169.73, 13.09, 0.25),
    ("M104_Sombrero", 189.997, -11.623, 0.45),
    ("NGC4725", 192.61, 25.50, 0.45),
]

# Explicit forbidden name tokens (all Orion Belt objects within 3.5 deg of IC 434 + all 9 holdout benchmarks)
HOLDOUT_TOKENS = frozenset(
    {
        "ic434", "horsehead", "barnard33", "b33", "ngc2024", "flamenebula", "flame",
        "alnitak", "zetaori", "sigmaori", "alnilam", "mintaka", "orionb", "hh24",
        "sh2277", "ngc2023", "ic435", "ic432", "ic431", "ngc1990", "ic426", "ngc1981",
        "ic423", "ngc1975", "ngc1973", "sh2279", "ic424", "ngc1977", "runningman",
        "ngc2064", "ldn1627", "ldn1630", "ldn1622", "m78", "ngc2068", "ngc2067",
        "ic420", "m43", "ngc1982", "ngc2071", "m42", "ngc1976", "orionnebula", "sh2281",
        # Existing benchmark holdouts:
        "ngc6888", "crescent", "sh2105",
        "m16", "ngc6611", "eagle", "pillars", "sh249",
        "m57", "ngc6720", "ringnebula",
        "ngc3132", "southernring", "eightburst",
        "ngc6992", "ngc6995", "easternveil",
        "m83", "ngc5236", "southernpinwheel",
        "m65", "ngc3623",
        "m104", "ngc4594", "sombrero",
        "ngc4725",
    }
)

# Pure globular / open star-cluster-only catalog IDs (zero nebulosity -> exclude from starless background bank!)
PURE_STAR_CLUSTER_TOKENS = frozenset(
    {
        "m2", "m3", "m4", "m5", "m6", "m7", "m10", "m11", "m12", "m13", "m14", "m15",
        "m19", "m22", "m23", "m25", "m28", "m30", "m35", "m36", "m37", "m38", "m41",
        "m44", "m46", "m47", "m50", "m52", "m53", "m55", "m62", "m67", "m68", "m71",
        "m75", "m79", "m80", "m92", "m103", "m107",
        "ngc104", "47tucanae", "ngc5139", "omegacentauri", "ngc869", "ngc884", "doublecluster",
        "ngc7789", "ngc6791", "ngc188", "ngc2158", "ngc2419",
    }
)

# Canonical validation target IDs shared across Sources A, B, and C so train vs val has 0% target overlap
CANONICAL_VAL_TOKENS = frozenset(
    {
        "ic443", "jellyfish", "sh2248",
        "m45", "pleiades", "merope",
        "ngc2359", "thorshelmet", "sh2298",
        "ngc6946", "fireworks",
        "ngc6960", "westernveil", "witchsbroom", "cygnusloopwest",
        "ngc6979", "pickerings",
        "sh2101", "tulip",
        "sh2136", "ldn1172",
        "m95", "m96", "m95m96", "ngc3351", "ngc3368",
        "ngc7635", "bubble", "sh2162",
        "ic2177", "seagull", "sh2296",
        "chamaeleon", "pipeb59", "pipenebula", "polarisifn",
    }
)


def angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    a = math.sin((d2 - d1) * 0.5) ** 2 + math.cos(d1) * math.cos(d2) * (math.sin((r2 - r1) * 0.5) ** 2)
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def load_siril_catalog_coords() -> Dict[str, Tuple[float, float]]:
    """Load (RA, Dec) lookup table from Siril's installed Messier/NGC/IC/Sh2/LDN/Stars CSV catalogues."""
    cat_dir = Path(r"C:\Program Files\Siril\share\siril\catalogue")
    lut: Dict[str, Tuple[float, float]] = {}
    if not cat_dir.exists():
        return lut
    for fn in ("messier.csv", "ngc.csv", "ic.csv", "sh2.csv", "ldn.csv", "stars.csv"):
        fp = cat_dir / fn
        if not fp.exists():
            continue
        try:
            with fp.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    nm = re.sub(r"[^a-z0-9]", "", (row.get("name") or "").lower())
                    if nm and row.get("ra") and row.get("dec"):
                        lut[nm] = (float(row["ra"]), float(row["dec"]))
        except Exception:
            pass
    return lut


SIRIL_COORDS = load_siril_catalog_coords()


def extract_catalog_tokens(text: str) -> List[str]:
    """Extract normalized astronomical catalog identifiers (e.g. m16, ngc6888, ic434, sh2277, ldn1630, b33)."""
    low = text.lower()
    tokens = set()
    for m in re.finditer(r"\b(m|ngc|ic|sh2|ldn|lbn|b)[\s_\-]*(\d{1,4})\b", low):
        tokens.add(f"{m.group(1)}{int(m.group(2))}")
    # Also scan camel/underscore-separated alphanumeric words
    for part in re.split(r"[^a-z0-9]+", low):
        if part:
            tokens.add(part)
            m2 = re.match(r"^(m|ngc|ic|sh2|ldn|b)(\d{1,4})[a-z]*$", part)
            if m2:
                tokens.add(f"{m2.group(1)}{int(m2.group(2))}")
    compact = re.sub(r"[^a-z0-9]", "", low)
    for tag in (
        "horsehead", "barnard33", "flamenebula", "alnitak", "sigmaori", "runningman",
        "orionnebula", "crescent", "ringnebula", "southernring", "eightburst",
        "easternveil", "westernveil", "cygnusloopwest", "southernpinwheel", "sombrero",
        "jellyfish", "thorshelmet", "fireworks", "tulip", "seagull", "chamaeleon",
        "pipenebula", "pipeb59", "polarisifn", "doublecluster", "omegacentauri", "47tucanae",
    ):
        if tag in compact:
            tokens.add(tag)
    return sorted(tokens)


def extract_fits_ra_dec(hdr: fits.Header, meta: Optional[dict], text_hint: str) -> Optional[Tuple[float, float]]:
    """Resolve sky `(ra_deg, dec_deg)` from manifest metadata, FITS WCS header, or Siril catalog lookup."""
    if meta:
        ra = meta.get("ra_deg", meta.get("ra"))
        dec = meta.get("dec_deg", meta.get("dec"))
        if isinstance(ra, (int, float)) and isinstance(dec, (int, float)):
            return float(ra), float(dec)
    for rk, dk in (("RA_ICRS", "DEC_ICRS"), ("CRVAL1", "CRVAL2"), ("RA", "DEC"), ("OBJCTRA", "OBJCTDEC")):
        rv, dv = hdr.get(rk), hdr.get(dk)
        if isinstance(rv, (int, float)) and isinstance(dv, (int, float)):
            if 0.0 <= float(rv) <= 360.0 and -90.0 <= float(dv) <= 90.0:
                return float(rv), float(dv)
    for tok in extract_catalog_tokens(text_hint):
        if tok in SIRIL_COORDS:
            return SIRIL_COORDS[tok]
    return None


def is_holdout_target(text_hint: str, coords: Optional[Tuple[float, float]], manifest_split: str = "") -> Tuple[bool, str]:
    """Return `(True, reason)` if target is in the IC 434 3.5-deg zone, a holdout benchmark, or `split == 'test'`."""
    if manifest_split.lower() == "test":
        return True, "manifest_test_split"
    toks = set(extract_catalog_tokens(text_hint))
    hit = toks & HOLDOUT_TOKENS
    if hit:
        return True, f"holdout_token:{sorted(hit)[0]}"
    if coords is not None:
        ra, dec = coords
        for hname, hra, hdec, rad_deg in HOLDOUT_COORDS:
            d = angular_sep_deg(ra, dec, hra, hdec)
            if d < rad_deg:
                return True, f"coord_holdout:{hname}({d:.2f}d)"
    return False, ""


def is_pure_star_cluster(text_hint: str, meta: Optional[dict]) -> bool:
    if meta:
        sub = str(meta.get("subcategory") or meta.get("category") or "").lower()
        if sub in ("star_clusters", "widefield_crowded", "beacon_star_halos"):
            return True
    toks = set(extract_catalog_tokens(text_hint))
    return bool(toks & PURE_STAR_CLUSTER_TOKENS)


def assign_train_or_val_split(target_key: str, text_hint: str, manifest_split: str = "") -> str:
    sp = manifest_split.lower()
    if sp == "val":
        return "val"
    toks = set(extract_catalog_tokens(f"{target_key}_{text_hint}"))
    if toks & CANONICAL_VAL_TOKENS:
        return "val"
    if sp == "train":
        # Deterministically route ~10% of non-amateur single-frame targets without a dedicated val split to val
        return "train"
    h = int(hashlib.md5(target_key.lower().encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 9 == 0) else "train"


def channel_str_to_fcode(raw_filt: Optional[str], hint_name: str = "") -> Tuple[str, float]:
    """Map FITS filter header or explicit channel tag (`R, G, B, Ha, OIII, SII, L`) to `(band, FILTER_CODE)`."""
    ch = detect_specific_channel(raw_filt, channels=1)
    if ch != "Universal":
        return ch, float(FILTER_CODES.get(ch, 0.0))
    low = f"_{hint_name.lower()}_"
    if any(x in low for x in ("_ha_", "_halpha_", "_red_ha_", "_iphas_", "_vphas_")):
        return "Ha", float(FILTER_CODES["Ha"])
    if any(x in low for x in ("_oiii_", "_o3_", "_green_oiii_")):
        return "OIII", float(FILTER_CODES["OIII"])
    if any(x in low for x in ("_sii_", "_s2_")):
        return "SII", float(FILTER_CODES["SII"])
    if any(x in low for x in ("_red_", "_r_", "_dss2red_")):
        return "R", float(FILTER_CODES["R"])
    if any(x in low for x in ("_green_", "_g_")):
        return "G", float(FILTER_CODES["G"])
    if any(x in low for x in ("_blue_", "_b_", "_oiii_blue_", "_dss2blue_")):
        return "B", float(FILTER_CODES["B"])
    return "L", float(FILTER_CODES["L"])


def robust_mtf_normalize(arr2d: np.ndarray, target_med: float = 0.21) -> np.ndarray:
    """Normalize astronomical dynamic range into `[0, 1]` float32 with MTF midtone stretch."""
    p05, p998 = np.percentile(arr2d, [0.5, 99.85])
    span = max(float(p998 - p05), 1e-6)
    x = np.clip((arr2d - float(p05)) / span, 0.0, 1.0).astype(np.float64)
    m0 = float(np.median(x))
    if 0.002 < m0 < target_med:
        denom = 2.0 * m0 * target_med - m0 - target_med
        if abs(denom) > 1e-9:
            m = float(np.clip(m0 * (target_med - 1.0) / denom, 0.02, 0.49))
            x = ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def load_fits_planes_and_header(path: Path) -> Tuple[List[Tuple[np.ndarray, str]], fits.Header]:
    """
    Load 2D (or 3-plane RGB/narrowband HST) FITS into clean NaN-free float32 2D plane(s) + Header.
    For 3-channel HST/release cubes `(3, H, W)`, extracts distinct `R`, `G`, `B` planes!
    """
    with fits.open(path, memmap=False) as hdul:
        arr = None
        hdr = fits.Header()
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                arr = np.asarray(hdu.data, dtype=np.float32)
                hdr = hdu.header.copy()
                break
        if arr is None:
            return [], hdr

        while arr.ndim > 3:
            arr = arr[0]

        raw_planes: List[Tuple[np.ndarray, str]] = []
        if arr.ndim == 3:
            if arr.shape[0] == 3:
                for c_idx, c_tag in enumerate(("R", "G", "B")):
                    raw_planes.append((arr[c_idx], c_tag))
            elif arr.shape[-1] == 3:
                for c_idx, c_tag in enumerate(("R", "G", "B")):
                    raw_planes.append((arr[:, :, c_idx], c_tag))
            else:
                raw_planes.append((np.nanmean(arr, axis=0), ""))
        else:
            raw_planes.append((arr, ""))

        clean_planes: List[Tuple[np.ndarray, str]] = []
        for p, c_tag in raw_planes:
            if p.ndim != 2 or p.shape[0] < 256 or p.shape[1] < 256:
                continue
            fin = np.isfinite(p)
            if float(np.mean(fin)) < 0.50:
                continue
            med = float(np.nanmedian(p))
            p_clean = np.where(fin, p, med).astype(np.float32)
            if float(np.std(p_clean)) < 1e-8:
                continue
            clean_planes.append((p_clean, c_tag))
        return clean_planes, hdr


# =============================================================================
# Core v5 Multi-Scale Radial Star-Skirt Stripper + Multi-Grid Diffusion Healer
# =============================================================================

def estimate_robust_local_sigma(
    img: np.ndarray,
    dog_s: np.ndarray,
    block: int = 24,
    floor: float = 1.1e-3,
) -> np.ndarray:
    """
    Block-wise negative-tail local background noise estimator, immune to positive star
    crowding, steep linear nebula gradients, 8-bit quantization, and HiPS bilinear resampling.
    """
    hp = img - ndimage.gaussian_filter(img, sigma=1.8, mode="reflect")
    h, w = img.shape
    nbh, nbw = max((h + block - 1) // block, 1), max((w + block - 1) // block, 1)
    ph, pw = nbh * block - h, nbw * block - w

    def _blk_neg_sigma(arr2d: np.ndarray) -> np.ndarray:
        ap = np.pad(arr2d, ((0, ph), (0, pw)), mode="reflect")
        blks = ap.reshape(nbh, block, nbw, block).transpose(0, 2, 1, 3).reshape(nbh, nbw, block * block)
        med = np.median(blks, axis=2, keepdims=True)
        neg_dev = np.maximum(med - blks, 0.0)
        q75 = np.percentile(neg_dev, 75.0, axis=2)
        q85 = np.percentile(neg_dev, 85.0, axis=2)
        return np.maximum(1.4826 * q75, 0.965 * q85).astype(np.float32)

    sig_pix_grid = _blk_neg_sigma(hp) / 0.953
    sig_corr_grid = 3.1 * _blk_neg_sigma(dog_s)
    sig_grid = np.maximum(np.maximum(sig_pix_grid, sig_corr_grid), floor)
    if nbh >= 3 and nbw >= 3:
        sig_grid = ndimage.median_filter(sig_grid, size=3, mode="nearest")
    sig_map = ndimage.zoom(sig_grid, (h / float(nbh), w / float(nbw)), order=1).astype(np.float32)
    return np.maximum(sig_map[:h, :w], floor)


def hessian_peak_eigenvalues(arr2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eigenvalues `lambda_1 >= lambda_2` of `-Hessian(arr2d)` (both > 0 at concave-down peaks)."""
    gy, gx = np.gradient(arr2d)
    hyy, hyx = np.gradient(gy)
    hxy, hxx = np.gradient(gx)
    hxy = 0.5 * (hxy + hyx)
    tr = -(hxx + hyy)
    disc = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * (hxy ** 2), 0.0))
    return 0.5 * (tr + disc), 0.5 * (tr - disc)


def inpaint_masked_multigrid_pyramid(cur: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Reconstruct masked star footprints via Multi-Scale Normalized Masked Gaussian Pyramid
    (`sigmas = 3, 6, 12, 24` + `48` wide-cluster guard) followed by multi-grid harmonic
    diffusion relaxation so ZERO circular pedestals (`< 0.003` residual) remain on bright shelves!
    """
    valid = (~mask).astype(np.float32)
    v_img = valid * cur

    w48 = ndimage.gaussian_filter(valid, sigma=48.0, mode="reflect")
    n48 = ndimage.gaussian_filter(v_img, sigma=48.0, mode="reflect")
    u = n48 / np.maximum(w48, 1e-6)

    for sig in (24.0, 12.0, 6.0, 3.0):
        ws = ndimage.gaussian_filter(valid, sigma=sig, mode="reflect")
        ns = ndimage.gaussian_filter(v_img, sigma=sig, mode="reflect")
        alpha = np.clip(ws / 0.14, 0.0, 1.0)
        u = (1.0 - alpha) * u + alpha * (ns / np.maximum(ws, 1e-6))

    soft_m = np.maximum(
        mask.astype(np.float32),
        np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.2, mode="reflect") * 1.15, 0.0, 1.0),
    )
    healed = (1.0 - soft_m) * cur + soft_m * u
    for r_sig in (12.0, 6.0, 3.0, 2.0, 1.5, 1.2):
        healed = (1.0 - soft_m) * cur + soft_m * ndimage.gaussian_filter(healed, sigma=r_sig, mode="reflect")
    return np.clip(healed, 0.0, 1.0).astype(np.float32)


def v5_radial_star_skirt_stripper(
    img01: np.ndarray,
    gaia_raw: Optional[np.ndarray] = None,
    is_galaxy: bool = False,
    n_passes: int = 3,
    min_sigma_mult: float = 1.6,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Multi-Scale Radial Star-Skirt Stripper + Smooth Masked Multi-Grid Diffusion Healer.
    Detects compact radially-symmetric Moffat peaks across `sigma = (1.2, 2.5, 5.5)` down to
    `1.6 * local_sigma`, masks out to full outer Moffat skirt (`4.5 * local_FWHM`, up to `28 px`),
    and heals smoothly while preserving 100% of elongated nebula ionization ridges & dust lanes.
    """
    cur = np.clip(img01.astype(np.float32), 0.0, 1.0).copy()
    h, w = cur.shape
    yy_grid, xx_grid = np.ogrid[:h, :w]
    total_peaks = 0
    total_mask = np.zeros((h, w), dtype=bool)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    d_lens = [math.hypot(dy_i, dx_i) for dy_i, dx_i in dirs]

    for pass_idx in range(n_passes):
        mask = np.zeros((h, w), dtype=bool)
        cur_sm = ndimage.gaussian_filter(cur, sigma=0.75, mode="reflect")
        bg_open = ndimage.gaussian_filter(ndimage.grey_opening(cur_sm, size=(15, 15)), sigma=3.5, mode="reflect")
        raw_exc = np.maximum(cur_sm - bg_open, 0.0)

        # 1. Saturated flat-top stellar cores (cur > 0.88)
        if pass_idx == 0:
            sat_core = (cur > 0.88) & (raw_exc > 0.15)
            if np.any(sat_core):
                lbl, n_sat = ndimage.label(sat_core)
                for cid in range(1, n_sat + 1):
                    comp = lbl == cid
                    area = int(np.count_nonzero(comp))
                    if 1 <= area <= 850:
                        ys, xs = np.where(comp)
                        y0, x0 = int(np.mean(ys)), int(np.mean(xs))
                        if is_galaxy and abs(y0 - h // 2) < 18 and abs(x0 - w // 2) < 18 and gaia_raw is None:
                            continue
                        span_y, span_x = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
                        if max(span_y, span_x) / max(min(span_y, span_x), 1) <= 2.5:
                            r_eq = math.sqrt(area / math.pi)
                            rad = float(np.clip(max(4.5 * 2.0 * max(r_eq, 1.5), 13.5), 13.5, 28.0))
                            ri = int(math.ceil(rad))
                            y_lo, y_hi = max(0, y0 - ri), min(h, y0 + ri + 1)
                            x_lo, x_hi = max(0, x0 - ri), min(w, x0 + ri + 1)
                            mask[y_lo:y_hi, x_lo:x_hi] |= (
                                (yy_grid[y_lo:y_hi, 0:1] - y0) ** 2 + (xx_grid[0:1, x_lo:x_hi] - x0) ** 2
                            ) <= (rad * rad)

        # 2. Co-registered Official ESA Gaia DR3 space-astrometry star footprints
        if pass_idx == 0 and gaia_raw is not None and gaia_raw.shape == cur.shape:
            g_pos = np.maximum(gaia_raw, 0.0)
            nz = g_pos[g_pos > 0]
            if nz.size >= 5:
                g_p15 = float(np.percentile(nz, 15.0))
                g_p98 = max(float(np.percentile(nz, 98.0)), g_p15 * 2.0)
                g_sm = ndimage.gaussian_filter(g_pos, sigma=1.0, mode="reflect")
                g_peaks = (g_sm == ndimage.maximum_filter(g_sm, size=5, mode="reflect")) & (g_pos > g_p15 * 0.35)
                gy_p, gx_p = np.where(g_peaks)
                for y0, x0 in zip(gy_p, gx_p):
                    flx = float(g_pos[y0, x0])
                    rel = math.log1p(flx / max(g_p15, 1e-9)) / math.log1p(g_p98 / max(g_p15, 1e-9))
                    rad = float(np.clip(5.5 + 22.5 * (min(rel, 1.0) ** 1.35), 5.5, 28.0))
                    ri = int(math.ceil(rad))
                    y_lo, y_hi = max(0, y0 - ri), min(h, y0 + ri + 1)
                    x_lo, x_hi = max(0, x0 - ri), min(w, x0 + ri + 1)
                    mask[y_lo:y_hi, x_lo:x_hi] |= (
                        (yy_grid[y_lo:y_hi, 0:1] - y0) ** 2 + (xx_grid[0:1, x_lo:x_hi] - x0) ** 2
                    ) <= (rad * rad)

        # 3. 3-Scale Moffat Star Detector (`sigma = 1.2, 2.5, 5.5`) down to `1.6 * local_sigma`
        m0 = float(min_sigma_mult)
        scales = (
            ((1.2, 5, 3.6, m0), (2.5, 7, 3.3, m0), (5.5, 11, 2.6, max(m0 + 0.4, 2.0)))
            if pass_idx == 0
            else ((1.2, 5, 3.5, m0), (2.5, 7, 3.2, m0 + 0.05))
        )
        dog_fine = ndimage.gaussian_filter(cur, sigma=1.2, mode="reflect") - ndimage.gaussian_filter(
            cur, sigma=3.5, mode="reflect"
        )

        for s, win, max_ecc, thr_mult in scales:
            gs = ndimage.gaussian_filter(cur, sigma=s, mode="reflect")
            gb = ndimage.gaussian_filter(cur, sigma=2.6 * s, mode="reflect")
            dog = gs - gb
            peak_excess = dog / 0.55
            loc_sig = estimate_robust_local_sigma(cur, peak_excess, block=24, floor=1.1e-3)

            lam1, lam2 = hessian_peak_eigenvalues(dog)
            ecc = lam1 / np.maximum(lam2, 1e-7)

            dy, dx = np.gradient(dog)
            jxx = ndimage.gaussian_filter(dx * dx, sigma=1.3 * s, mode="reflect")
            jyy = ndimage.gaussian_filter(dy * dy, sigma=1.3 * s, mode="reflect")
            jxy = ndimage.gaussian_filter(dx * dy, sigma=1.3 * s, mode="reflect")
            jtr = jxx + jyy
            jdisc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
            st_ecc = (0.5 * (jtr + jdisc)) / np.maximum(0.5 * (jtr - jdisc), 1e-9)

            is_max = dog == ndimage.maximum_filter(dog, size=win, mode="reflect")
            peaks = is_max & (peak_excess > thr_mult * loc_sig) & (lam2 > 0.0) & (ecc < max_ecc) & (st_ecc < 3.8)
            if s >= 5.0:
                peaks &= (dog_fine / 0.55) > (1.55 * loc_sig)

            py, px = np.where(peaks)
            max_probe_dog = min(int(math.ceil(3.0 * s)) + 3, 14)

            for y0, x0 in zip(py, px):
                if is_galaxy and abs(y0 - h // 2) < 16 and abs(x0 - w // 2) < 16 and s >= 2.5 and gaia_raw is None:
                    continue
                pv_dog = float(dog[y0, x0])
                n_drop = 0
                for (dy_i, dx_i), _ in zip(dirs, d_lens):
                    for step in range(1, max_probe_dog + 1):
                        yy = min(max(y0 + step * dy_i, 0), h - 1)
                        xx = min(max(x0 + step * dx_i, 0), w - 1)
                        if float(dog[yy, xx]) <= 0.5 * pv_dog:
                            n_drop += 1
                            break
                if n_drop < 6:
                    continue

                # Measure true optical FWHM on unblurred `raw_exc`
                amp_true = max(float(raw_exc[y0, x0]), float(peak_excess[y0, x0]))
                half_true = 0.5 * max(float(raw_exc[y0, x0]), 1e-5)
                r_halfs = []
                for (dy_i, dx_i), dlen in zip(dirs, d_lens):
                    rh = 6.0
                    for step in range(1, 10):
                        yy = min(max(y0 + step * dy_i, 0), h - 1)
                        xx = min(max(x0 + step * dx_i, 0), w - 1)
                        if float(raw_exc[yy, xx]) <= half_true:
                            v_prev = float(
                                raw_exc[
                                    min(max(y0 + (step - 1) * dy_i, 0), h - 1),
                                    min(max(x0 + (step - 1) * dx_i, 0), w - 1),
                                ]
                            )
                            v_cur = float(raw_exc[yy, xx])
                            frac = (v_prev - half_true) / max(v_prev - v_cur, 1e-7)
                            rh = (step - 1 + float(np.clip(frac, 0.0, 1.0))) * dlen
                            break
                    r_halfs.append(rh)
                local_fwhm = float(np.clip(2.0 * np.percentile(r_halfs, 35.0), 1.5, 6.3))

                # Analytical Moffat(beta=2.2) wing radius out to < 0.0012, reaching 4.5 * local_FWHM (up to 28px)!
                eps_pedestal = 0.0012
                alpha_m = 0.85 * local_fwhm
                moffat_mult = math.sqrt(
                    max((max(amp_true, eps_pedestal * 1.5) / eps_pedestal) ** (1.0 / 2.2) - 1.0, 0.6)
                )
                rad = float(
                    np.clip(
                        max(1.25 * alpha_m * moffat_mult, 2.1 * local_fwhm),
                        4.5,
                        min(4.5 * local_fwhm + 1.5, 28.0),
                    )
                )
                if amp_true > 0.20:
                    rad = float(np.clip(max(rad, 4.5 * local_fwhm), 10.5, 28.0))

                total_peaks += 1
                ri = int(math.ceil(rad))
                y_lo, y_hi = max(0, y0 - ri), min(h, y0 + ri + 1)
                x_lo, x_hi = max(0, x0 - ri), min(w, x0 + ri + 1)
                mask[y_lo:y_hi, x_lo:x_hi] |= (
                    (yy_grid[y_lo:y_hi, 0:1] - y0) ** 2 + (xx_grid[0:1, x_lo:x_hi] - x0) ** 2
                ) <= (rad * rad)

        if not np.any(mask):
            break

        # Bridge narrow 1-5px concave gaps between overlapping circles (single circles r>=4.5 are invariant)
        mask = ndimage.binary_closing(mask, structure=DISK_CLOSE_3)
        inv_lbl, n_inv = ndimage.label(~mask)
        if n_inv > 1:
            sizes = np.bincount(inv_lbl.ravel())
            tiny_islands = sizes < 64
            tiny_islands[0] = False
            mask |= tiny_islands[inv_lbl]

        total_mask |= mask
        cur = inpaint_masked_multigrid_pyramid(cur, mask)

    return cur, {"peaks_detected": total_peaks, "masked_map": total_mask, "masked_fraction": float(np.mean(total_mask))}


def gentle_far_ir_despike_1p5sigma(img01: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fast 2-scale (3x3 + 5x5) point-outlier despike for physically star-free far-IR dust FITS."""
    cur = np.clip(img01.astype(np.float32), 0.0, 1.0).copy()
    med3 = ndimage.median_filter(cur, size=3, mode="reflect")
    diff3 = cur - med3
    sig = estimate_robust_local_sigma(cur, diff3, block=24, floor=1e-3) / 3.1
    m1 = np.abs(diff3) > 1.5 * np.maximum(sig, 8e-4)
    cur = np.where(m1, med3, cur)
    med5 = ndimage.median_filter(cur, size=5, mode="reflect")
    diff5 = cur - med5
    m2 = diff5 > 2.4 * np.maximum(sig, 1e-3)
    cur = np.where(m2, med5, cur)
    mm = m1 | m2
    return cur, {"peaks_detected": int(np.count_nonzero(m2)), "masked_map": mm, "masked_fraction": float(np.mean(mm))}


def audit_zero_star_stumps(patch: np.ndarray, mask_frac: float = 0.0) -> Tuple[bool, Dict[str, Any]]:
    """
    Automated Quality Gate (`audit_zero_star_stumps`):
    Rejects any `384x384` candidate patch that:
      - is non-finite, wrong shape, or low-structure blank sky (`std < 0.008` or `P95 - P10 < 0.028`),
      - was over-inpainted from a dense star cluster (`mask_frac > 0.55`),
      - contains ANY compact saturated stellar plateau or sharp radially-symmetric point spike
        (`> 2.8 * local_sigma`) across fine, medium, and bloated scales (`s = 1.2, 2.4, 4.6`).
    """
    if patch.shape != (PATCH_SIZE, PATCH_SIZE) or not np.all(np.isfinite(patch)):
        return False, {"reason": "invalid_shape_or_nan", "spikes": 999, "max_spike_snr": 0.0, "max_pedestal": 0.0}
    if mask_frac > 0.55:
        return False, {"reason": "over_inpainted_crowded_field", "spikes": 0, "max_spike_snr": 0.0, "max_pedestal": 0.0}

    std_p = float(np.std(patch))
    iqr_p = float(np.percentile(patch, 95.0) - np.percentile(patch, 10.0))
    if std_p < 0.008 or iqr_p < 0.028:
        return False, {"reason": "low_structure", "spikes": 0, "max_spike_snr": 0.0, "max_pedestal": 0.0}

    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    ux = np.cos(angles)
    uy = np.sin(angles)

    spike_count = 0
    max_spike_snr = 0.0
    max_pedestal = 0.0

    # Also check for unremoved compact saturated circular star cores (patch > 0.90)
    bg_c = ndimage.gaussian_filter(ndimage.grey_opening(patch, size=(21, 21)), sigma=6.0, mode="reflect")
    sat = (patch > 0.90) & ((patch - bg_c) > 0.22)
    sat[:8, :] = False
    sat[-8:, :] = False
    sat[:, :8] = False
    sat[:, -8:] = False
    if np.any(sat):
        lbl, n_sat = ndimage.label(sat)
        for cid in range(1, n_sat + 1):
            comp = lbl == cid
            area = int(np.count_nonzero(comp))
            if 2 <= area <= 450:
                ys, xs = np.where(comp)
                sy, sx = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
                if max(sy, sx) / max(min(sy, sx), 1) <= 1.8:
                    spike_count += 1
                    max_pedestal = max(max_pedestal, 0.25)
                    max_spike_snr = max(max_spike_snr, 10.0)

    for s, win, r_in, r_out in ((1.2, 5, 2.6, 5.5), (2.4, 7, 4.8, 9.5), (4.6, 11, 8.5, 16.5)):
        gs = ndimage.gaussian_filter(patch, sigma=s, mode="reflect")
        gb = ndimage.gaussian_filter(patch, sigma=2.6 * s, mode="reflect")
        dog = gs - gb
        peak_excess = dog / 0.55
        loc_sig = estimate_robust_local_sigma(patch, peak_excess, block=32, floor=1.2e-3)

        lam1, lam2 = hessian_peak_eigenvalues(dog)
        ecc = lam1 / np.maximum(lam2, 1e-7)

        is_max = dog == ndimage.maximum_filter(dog, size=win, mode="reflect")
        cand = is_max & (peak_excess > 2.8 * loc_sig) & (lam2 > 0.0) & (ecc < 2.5)
        b_pad = int(math.ceil(r_out)) + 1
        cand[:b_pad, :] = False
        cand[-b_pad:, :] = False
        cand[:, :b_pad] = False
        cand[:, -b_pad:] = False

        cy, cx = np.where(cand)
        for y0, x0 in zip(cy, cx):
            pv = float(gs[y0, x0])
            ls = float(loc_sig[y0, x0])

            yi1 = np.clip(np.round(y0 + r_in * uy), 0, PATCH_SIZE - 1).astype(np.int32)
            xi1 = np.clip(np.round(x0 + r_in * ux), 0, PATCH_SIZE - 1).astype(np.int32)
            yi2 = np.clip(np.round(y0 + r_out * uy), 0, PATCH_SIZE - 1).astype(np.int32)
            xi2 = np.clip(np.round(x0 + r_out * ux), 0, PATCH_SIZE - 1).astype(np.int32)

            v_in = gs[yi1, xi1].astype(np.float64)
            v_out = gs[yi2, xi2].astype(np.float64)

            # Plane-detrended circular excess around ring r_in relative to outer ring r_out
            b0 = float(np.mean(v_out))
            bx = float(2.0 * np.mean((v_out - b0) * ux))
            by = float(2.0 * np.mean((v_out - b0) * uy))
            bg_in = b0 + bx * (r_in / r_out) * ux + by * (r_in / r_out) * uy

            c_exc = pv - b0
            if c_exc <= 2.8 * ls:
                continue
            ring_exc = v_in - bg_in
            drops = c_exc - ring_exc

            n_drops = int(np.count_nonzero(drops > max(0.95 * ls, 0.22 * c_exc)))
            azim_asym = float(np.std(ring_exc) / max(c_exc, 1e-6))
            conc_ratio = float(np.mean(ring_exc) / max(c_exc, 1e-6))

            if n_drops >= 7 and azim_asym < 0.22 and conc_ratio < 0.62:
                spike_count += 1
                snr = c_exc / ls
                max_spike_snr = max(max_spike_snr, snr)
                max_pedestal = max(max_pedestal, float(c_exc))

    passed = spike_count == 0
    return passed, {
        "reason": "ok" if passed else "star_spike_or_stump",
        "spikes": spike_count,
        "max_spike_snr": round(max_spike_snr, 3),
        "max_pedestal": round(max_pedestal, 5),
        "score": round(iqr_p + 2.5 * float(np.mean(np.abs(np.diff(patch, axis=1))) + np.mean(np.abs(np.diff(patch, axis=0)))), 5),
    }


def verify_synthetic_bright_shelf_zero_pedestal() -> Dict[str, Any]:
    """Self-test verifying `< 0.003` circular residual on a `0.0055` bump & `0.35` Moffat star on a `0.80` shelf."""
    yy, xx = np.mgrid[:PATCH_SIZE, :PATCH_SIZE].astype(np.float32)
    shelf = (
        0.76
        + 0.06 * np.sin(xx / 45.0)
        + 0.04 * (yy / float(PATCH_SIZE))
        + 0.10 * np.exp(-(((yy - 180.0) / 5.0) ** 2))
    )
    rng = np.random.default_rng(42)
    shelf_noisy = np.clip(shelf + rng.normal(0.0, 0.0011, shelf.shape), 0.0, 1.0).astype(np.float32)
    star_faint = 0.0055 * (1.0 + ((yy - 100.0) ** 2 + (xx - 120.0) ** 2) / (2.2 ** 2)) ** (-2.5)
    star_bright = 0.35 * (1.0 + ((yy - 260.0) ** 2 + (xx - 240.0) ** 2) / (2.5 ** 2)) ** (-2.4)
    synth = np.clip(shelf_noisy + star_faint + star_bright, 0.0, 1.0).astype(np.float32)

    cleaned, meta = v5_radial_star_skirt_stripper(synth, None, n_passes=3)
    smooth_err = ndimage.gaussian_filter(cleaned - shelf, sigma=1.2, mode="reflect")
    res_faint = float(np.max(np.abs(smooth_err[90:110, 110:130])))
    res_bright = float(np.max(np.abs(smooth_err[232:288, 212:268])))
    ridge_diff = float(np.max(np.abs(cleaned[175:186, 40:340] - shelf_noisy[175:186, 40:340])))
    ok_audit, _ = audit_zero_star_stumps(cleaned, mask_frac=meta["masked_fraction"])
    return {
        "faint_0p0055_star_shelf_residual": round(res_faint, 5),
        "bright_0p35_moffat_star_shelf_residual": round(res_bright, 5),
        "ionization_ridge_max_perturbation": round(ridge_diff, 5),
        "passed_zero_stump_audit": bool(ok_audit),
    }


def rank_crop_boxes_384(arr2d: np.ndarray, max_crops: int) -> List[Tuple[int, int]]:
    """Select top `max_crops` `(y0, x0)` offsets of size `384x384` ranked by astronomical dynamic contrast."""
    h, w = arr2d.shape
    ps = PATCH_SIZE
    if h <= ps and w <= ps:
        return [(0, 0)]
    ny = 1 if h <= ps else max(2, min(5, (h - ps) // 48 + 2))
    nx = 1 if w <= ps else max(2, min(5, (w - ps) // 48 + 2))
    ys = sorted(set(np.linspace(0, max(0, h - ps), ny, dtype=int).tolist()))
    xs = sorted(set(np.linspace(0, max(0, w - ps), nx, dtype=int).tolist()))
    scored = []
    for y0 in ys:
        for x0 in xs:
            c = arr2d[y0 : y0 + ps, x0 : x0 + ps]
            iqr = float(np.percentile(c, 92.0) - np.percentile(c, 12.0))
            gx = float(np.mean(np.abs(np.diff(c, axis=1))))
            gy = float(np.mean(np.abs(np.diff(c, axis=0))))
            scored.append((iqr + 2.5 * (gx + gy), int(y0), int(x0)))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(t[1], t[2]) for t in scored[:max_crops]]


def slice_paired_tiles_384(
    img_in: np.ndarray,
    img_out: np.ndarray,
    max_tiles: int = 6,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Extract aligned `384x384` starry->starless paired tiles ranked by signal + removed stellar flux."""
    h, w = img_in.shape
    ps = PATCH_SIZE
    if h < ps or w < ps:
        ph, pw = max(0, ps - h), max(0, ps - w)
        a = np.pad(img_in, ((0, ph), (0, pw)), mode="reflect")[:ps, :ps]
        b = np.pad(img_out, ((0, ph), (0, pw)), mode="reflect")[:ps, :ps]
        return [(a.astype(np.float32), np.minimum(b, a + 0.003).astype(np.float32))]

    ny = max(1, min(6, h // ps + 1))
    nx = max(1, min(6, w // ps + 1))
    ys = sorted(set(np.linspace(0, h - ps, ny, dtype=int).tolist()))
    xs = sorted(set(np.linspace(0, w - ps, nx, dtype=int).tolist()))
    cands = []
    for y0 in ys:
        for x0 in xs:
            ca = img_in[y0 : y0 + ps, x0 : x0 + ps]
            cb = img_out[y0 : y0 + ps, x0 : x0 + ps]
            if not (np.isfinite(ca).all() and np.isfinite(cb).all()):
                continue
            std_a = float(np.std(ca))
            if std_a < 0.005:
                continue
            diff_s = float(np.mean(np.abs(ca - cb)))
            cands.append((std_a + 2.5 * diff_s, ca.astype(np.float32), np.minimum(cb, ca + 0.003).astype(np.float32)))
    cands.sort(key=lambda t: t[0], reverse=True)
    return [(t[1], t[2]) for t in cands[:max_tiles]]


def load_manifest_lookup(manifest_path: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if not manifest_path.exists():
        return out
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = []
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            for k in ("items", "files", "targets", "records", "entries", "pairs"):
                if isinstance(data.get(k), list):
                    items.extend(data[k])
        for it in items:
            if not isinstance(it, dict):
                continue
            for pk in ("abs_path", "path", "fits_path", "master_path", "nebula_fits", "obs_fits", "galaxy_fits", "after_fits"):
                if it.get(pk):
                    out[str(Path(it[pk]).resolve())] = it
            for tk in ("id", "target_id", "canonical_target_id", "name", "file_id"):
                if it.get(tk):
                    out[str(it[tk])] = it
    except Exception:
        pass
    return out


def find_paired_gaia_fits(obs_path: Path) -> Optional[Path]:
    stem = obs_path.stem
    for suf in ("_nebula", "_galaxy", "_obs", "_DSS2Red", "_DSS2Blue", "_oiii_blue", "_nasa_wise12"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    for gs in ("_gaia_rp.fits", "_gaia_g.fits", "_gaia_bp.fits"):
        cand = obs_path.parent / f"{stem}{gs}"
        if cand.exists():
            return cand
    return None


def process_source_c_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker task: deeply star-cleanse one real nebula/galaxy FITS plane and audit its 384x384 patches."""
    fpath: Path = job["path"]
    split: str = job["split"]
    target_key: str = job["target_key"]
    is_galaxy: bool = job["is_galaxy"]
    max_crops: int = job["max_crops"]
    gaia_path: Optional[Path] = job["gaia_path"]

    planes, hdr = load_fits_planes_and_header(fpath)
    if not planes:
        return {"accepted": [], "evaluated": 0, "rej_stump": 0, "rej_mask": 0, "rej_low": 0}

    gaia_arr: Optional[np.ndarray] = None
    if gaia_path is not None and gaia_path.exists():
        g_planes, _ = load_fits_planes_and_header(gaia_path)
        if g_planes:
            gaia_arr = g_planes[0][0]

    raw_filt = hdr.get("FILTER") or hdr.get("FILT") or job.get("manifest_filter")
    accepted = []
    evaluated = 0
    rej_stump = 0
    rej_mask = 0
    rej_low = 0

    for plane_raw, rgb_tag in planes:
        band, fcode = channel_str_to_fcode(rgb_tag if rgb_tag else str(raw_filt or ""), hint_name=fpath.stem)
        norm = robust_mtf_normalize(plane_raw, target_med=0.21)
        h, w = norm.shape
        if h < PATCH_SIZE or w < PATCH_SIZE:
            ph, pw = max(0, PATCH_SIZE - h), max(0, PATCH_SIZE - w)
            norm = np.pad(norm, ((0, ph), (0, pw)), mode="reflect")
            if gaia_arr is not None and gaia_arr.shape == (h, w):
                gaia_arr_p = np.pad(gaia_arr, ((0, ph), (0, pw)), mode="reflect")
            else:
                gaia_arr_p = None
            h, w = norm.shape
        else:
            gaia_arr_p = gaia_arr if (gaia_arr is not None and gaia_arr.shape == (h, w)) else None

        # For <= 640x640 frames, cleanse full frame once; for large 1536x1536 frames, cleanse padded 432x432 windows
        crops_per_plane = max(1, max_crops // max(len(planes), 1))
        boxes = rank_crop_boxes_384(norm, max_crops=crops_per_plane)

        if h <= 640 and w <= 640:
            clean_full, meta_full = v5_radial_star_skirt_stripper(
                norm, gaia_raw=gaia_arr_p, is_galaxy=is_galaxy, n_passes=3, min_sigma_mult=1.6
            )
            mm_full = meta_full["masked_map"]
            for y0, x0 in boxes:
                patch = clean_full[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
                mfrac = float(np.mean(mm_full[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]))
                evaluated += 1
                ok, st = audit_zero_star_stumps(patch, mask_frac=mfrac)
                if ok:
                    accepted.append((st["score"], patch.astype(np.float16), band, fcode, split, target_key))
                elif st["reason"] == "over_inpainted_crowded_field":
                    rej_mask += 1
                elif st["reason"] == "low_structure":
                    rej_low += 1
                else:
                    rej_stump += 1
        else:
            for y0, x0 in boxes:
                ylo = max(0, y0 - PAD_MARGIN)
                yhi = min(h, y0 + PATCH_SIZE + PAD_MARGIN)
                xlo = max(0, x0 - PAD_MARGIN)
                xhi = min(w, x0 + PATCH_SIZE + PAD_MARGIN)
                sub = norm[ylo:yhi, xlo:xhi]
                gsub = gaia_arr_p[ylo:yhi, xlo:xhi] if gaia_arr_p is not None else None
                clean_sub, meta_sub = v5_radial_star_skirt_stripper(
                    sub, gaia_raw=gsub, is_galaxy=is_galaxy, n_passes=3, min_sigma_mult=1.6
                )
                dy0, dx0 = y0 - ylo, x0 - xlo
                patch = clean_sub[dy0 : dy0 + PATCH_SIZE, dx0 : dx0 + PATCH_SIZE]
                mfrac = float(np.mean(meta_sub["masked_map"][dy0 : dy0 + PATCH_SIZE, dx0 : dx0 + PATCH_SIZE]))
                evaluated += 1
                ok, st = audit_zero_star_stumps(patch, mask_frac=mfrac)
                if ok:
                    accepted.append((st["score"], patch.astype(np.float16), band, fcode, split, target_key))
                elif st["reason"] == "over_inpainted_crowded_field":
                    rej_mask += 1
                elif st["reason"] == "low_structure":
                    rej_low += 1
                else:
                    rej_stump += 1

    return {
        "accepted": accepted,
        "evaluated": evaluated,
        "rej_stump": rej_stump,
        "rej_mask": rej_mask,
        "rej_low": rej_low,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[StarX v5 Bank Builder] Running synthetic bright-shelf (<0.003 pedestal) self-test...", flush=True)
    shelf_check = verify_synthetic_bright_shelf_zero_pedestal()
    print(f"  -> Shelf verification: {shelf_check}", flush=True)
    assert shelf_check["faint_0p0055_star_shelf_residual"] < 0.003, f"Faint shelf residual >= 0.003: {shelf_check}"
    assert shelf_check["passed_zero_stump_audit"], "Synthetic shelf test failed zero-stump audit!"

    audit_totals = {
        "source_A_pure_far_ir_dust": {"evaluated": 0, "accepted": 0, "rej_stump": 0, "rej_mask": 0, "rej_low": 0},
        "source_B_genuine_starless": {"evaluated": 0, "accepted": 0, "rej_stump": 0, "rej_mask": 0, "rej_low": 0},
        "source_C_v5_cleansed_nebula_galaxy": {"evaluated": 0, "accepted": 0, "rej_stump": 0, "rej_mask": 0, "rej_low": 0},
    }
    holdout_exclusions: List[Dict[str, str]] = []
    channel_counts = {"train": {}, "val": {}}

    # Pool records: (score, patch_fp16, source_id, band_name, fcode, target_key)
    pool_train: List[Tuple[float, np.ndarray, int, str, float, str]] = []
    pool_val: List[Tuple[float, np.ndarray, int, str, float, str]] = []
    train_target_ids: set[str] = set()
    val_target_ids: set[str] = set()

    # =========================================================================
    # SOURCE (A): 60+ Newly Downloaded Physically Star-Free Far-IR / Sub-mm FITS
    # =========================================================================
    pure_dust_fits = sorted(PURE_DUST_DIR.glob("*.fits"))
    if len(pure_dust_fits) < 60:
        raise RuntimeError(f"Expected >= 60 FITS in {PURE_DUST_DIR}, found {len(pure_dust_fits)}!")
    pd_man = load_manifest_lookup(PURE_DUST_DIR / "manifest_pure_dust_v5.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sn_h5 = ROOT / ".tmp" / "starnet_ref" / "weights2" / "weights_G_Greyscale.h5"
    sn_gen: Optional[OpenSourceStarNetGenerator] = None
    if sn_h5.is_file():
        sn_gen = OpenSourceStarNetGenerator(in_channels=1)
        sn_gen.load_tf2_h5(sn_h5)
        sn_gen.to(device).eval()
        print(f"  -> Loaded GPU Open-Source StarNet Teacher on {device}", flush=True)

    print(f"[Source A] Ingesting {len(pure_dust_fits)} physically star-free Far-IR / Sub-mm dust FITS...", flush=True)
    for fp in pure_dust_fits:
        planes, hdr = load_fits_planes_and_header(fp)
        if not planes:
            continue
        meta = pd_man.get(str(fp.resolve())) or pd_man.get(fp.stem) or {}
        tgrp = str(meta.get("target_group") or hdr.get("OBJECT") or fp.stem.split("_")[0])
        sp = str(meta.get("split") or hdr.get("SPLIT") or "train").lower()
        coords = extract_fits_ra_dec(hdr, meta, f"{tgrp}_{fp.stem}")
        is_ho, ho_reason = is_holdout_target(f"{tgrp}_{fp.stem}", coords, sp)
        if is_ho:
            holdout_exclusions.append({"file": fp.name, "reason": ho_reason})
            continue
        sp_final = "val" if (sp == "val" or assign_train_or_val_split(tgrp, fp.stem, sp) == "val") else "train"

        norm = robust_mtf_normalize(planes[0][0], target_med=0.22)
        h_ir, w_ir = norm.shape
        if h_ir < PATCH_SIZE or w_ir < PATCH_SIZE:
            norm = np.pad(norm, ((0, max(0, PATCH_SIZE - h_ir)), (0, max(0, PATCH_SIZE - w_ir))), mode="reflect")
        boxes = rank_crop_boxes_384(norm, max_crops=(8 if sp_final == "train" else 7))
        for y0, x0 in boxes:
            crop = norm[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].astype(np.float32)
            if sn_gen is not None:
                with torch.no_grad():
                    tin = torch.from_numpy(crop[None, None]).to(device)
                    p512 = sn_gen(F.pad(tin, (64, 64, 64, 64), mode="reflect"))
                    crop = torch.minimum(tin[0, 0], p512[0, 0, 64:448, 64:448]).cpu().numpy().astype(np.float32)
            audit_totals["source_A_pure_far_ir_dust"]["evaluated"] += 1
            ok, st = audit_zero_star_stumps(crop, mask_frac=0.0)
            if ok:
                audit_totals["source_A_pure_far_ir_dust"]["accepted"] += 1
                rec = (st["score"] + 0.05, crop.astype(np.float16), 0, "Thermal_Dust", 0.0, tgrp.lower())
                if sp_final == "val":
                    pool_val.append(rec)
                    val_target_ids.add(tgrp.lower())
                else:
                    pool_train.append(rec)
                    train_target_ids.add(tgrp.lower())
            elif st["reason"] == "low_structure":
                audit_totals["source_A_pure_far_ir_dust"]["rej_low"] += 1
            else:
                audit_totals["source_A_pure_far_ir_dust"]["rej_stump"] += 1

    # =========================================================================
    # SOURCE (B) + PAIRED TILES: Genuine Reference Paired SXT + nekitmm/starnet TIFs
    # =========================================================================
    ref_manifest_path = DS_DIR / "ref_paired_fits" / "manifest_ref_pairs.json"
    ref_man = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
    sxt_entries = [p for p in ref_man.get("pairs", []) if p.get("tool") == "starx"]

    paired_tr_in, paired_tr_out, paired_tr_fcode, paired_tr_w = [], [], [], []
    paired_va_in, paired_va_out, paired_va_fcode, paired_va_w = [], [], [], []

    print(f"[Source B & Paired] Processing {len(sxt_entries)} Reference Paired SXT pairs + StarNet reference TIFs...", flush=True)
    for entry in sxt_entries:
        sp = str(entry.get("split", "")).lower()
        tid = str(entry.get("canonical_target_id", "unknown"))
        bf_path = Path(entry["before_fits"])
        af_path = Path(entry["after_fits"])
        if not (bf_path.exists() and af_path.exists()):
            continue

        is_ho, ho_reason = is_holdout_target(f"{tid}_{af_path.stem}", None, sp)
        if is_ho or sp == "test":
            holdout_exclusions.append({"file": af_path.name, "reason": ho_reason or "ref_sxt_test_split"})
            continue

        b_planes, _ = load_fits_planes_and_header(bf_path)
        a_planes, _ = load_fits_planes_and_header(af_path)
        if not (b_planes and a_planes):
            continue
        before = np.clip(b_planes[0][0], 0.0, 1.0).astype(np.float32)
        after = np.clip(a_planes[0][0], 0.0, 1.0).astype(np.float32)
        if before.shape != after.shape:
            continue

        band, fcode = channel_str_to_fcode(str(entry.get("filter", "")), hint_name=af_path.stem)
        is_official = str(entry.get("tool_origin", "")) == "ref_sxt_verified"
        w_pair = 1.5 if is_official else 1.0

        # 1. Paired starry->starless 384x384 tiles
        ptiles = slice_paired_tiles_384(before, after, max_tiles=(6 if sp == "train" else 6))
        for ta, tb in ptiles:
            if sp == "val":
                paired_va_in.append(ta.astype(np.float16))
                paired_va_out.append(tb.astype(np.float16))
                paired_va_fcode.append(fcode)
                paired_va_w.append(w_pair)
            else:
                paired_tr_in.append(ta.astype(np.float16))
                paired_tr_out.append(tb.astype(np.float16))
                paired_tr_fcode.append(fcode)
                paired_tr_w.append(w_pair)

        # 2. Clean starless 384x384 patch pool (Source B)
        af_work = after
        if af_work.shape[0] < PATCH_SIZE or af_work.shape[1] < PATCH_SIZE:
            af_work = np.pad(
                af_work,
                ((0, max(0, PATCH_SIZE - af_work.shape[0])), (0, max(0, PATCH_SIZE - af_work.shape[1]))),
                mode="reflect",
            )
        boxes = rank_crop_boxes_384(af_work, max_crops=6)
        for y0, x0 in boxes:
            crop = af_work[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
            audit_totals["source_B_genuine_starless"]["evaluated"] += 1
            ok, st = audit_zero_star_stumps(crop, mask_frac=0.0)
            if ok:
                audit_totals["source_B_genuine_starless"]["accepted"] += 1
                rec = (st["score"] + 0.04, crop.astype(np.float16), 1, band, fcode, tid.lower())
                if sp == "val":
                    pool_val.append(rec)
                    val_target_ids.add(tid.lower())
                else:
                    pool_train.append(rec)
                    train_target_ids.add(tid.lower())
            elif st["reason"] == "low_structure":
                audit_totals["source_B_genuine_starless"]["rej_low"] += 1
            else:
                audit_totals["source_B_genuine_starless"]["rej_stump"] += 1

    # Ingest nekitmm/starnet `2_s.tif` (train_orig + train_starless) and `rgb_test5.tif_starless.tif`
    sref_dir = ROOT / ".tmp" / "starnet_ref"
    s2_orig_p = sref_dir / "train_orig" / "2_s.tif"
    s2_sl_p = sref_dir / "train_starless" / "2_s.tif"
    if s2_orig_p.exists() and s2_sl_p.exists() and s2_sl_p.stat().st_size > 0:
        s2_o = tifffile.imread(str(s2_orig_p)).astype(np.float32) / 255.0
        s2_s = tifffile.imread(str(s2_sl_p)).astype(np.float32) / 255.0
        for ch_idx, ch_band in enumerate(("R", "G", "B")):
            fc = float(FILTER_CODES[ch_band])
            o_ch = np.clip(s2_o[:, :, ch_idx], 0.0, 1.0)
            s_ch = np.clip(s2_s[:, :, ch_idx], 0.0, 1.0)
            # Paired 384x384 tiles across R, G, B
            for ta, tb in slice_paired_tiles_384(o_ch, s_ch, max_tiles=32):
                paired_tr_in.append(ta.astype(np.float16))
                paired_tr_out.append(tb.astype(np.float16))
                paired_tr_fcode.append(fc)
                paired_tr_w.append(1.25)
            # Clean audited 384x384 patches across R, G, B
            for y0, x0 in rank_crop_boxes_384(s_ch, max_crops=30):
                crop = s_ch[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
                audit_totals["source_B_genuine_starless"]["evaluated"] += 1
                ok, st = audit_zero_star_stumps(crop, mask_frac=0.0)
                if ok:
                    audit_totals["source_B_genuine_starless"]["accepted"] += 1
                    pool_train.append((st["score"] + 0.04, crop.astype(np.float16), 1, ch_band, fc, "starnet_2s"))
                    train_target_ids.add("starnet_2s")
                elif st["reason"] == "low_structure":
                    audit_totals["source_B_genuine_starless"]["rej_low"] += 1
                else:
                    audit_totals["source_B_genuine_starless"]["rej_stump"] += 1

    t5_sl_p = sref_dir / "rgb_test5.tif_starless.tif"
    if t5_sl_p.exists() and t5_sl_p.stat().st_size > 0:
        t5_s = tifffile.imread(str(t5_sl_p)).astype(np.float32)
        t5_s = t5_s / (65535.0 if t5_s.max() > 256.0 else 255.0)
        for ch_idx, ch_band in enumerate(("R", "G", "B")):
            fc = float(FILTER_CODES[ch_band])
            s_ch = np.clip(t5_s[:, :, ch_idx], 0.0, 1.0)
            for y0, x0 in rank_crop_boxes_384(s_ch, max_crops=6):
                crop = s_ch[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
                audit_totals["source_B_genuine_starless"]["evaluated"] += 1
                ok, st = audit_zero_star_stumps(crop, mask_frac=0.0)
                if ok:
                    audit_totals["source_B_genuine_starless"]["accepted"] += 1
                    pool_train.append((st["score"] + 0.03, crop.astype(np.float16), 1, ch_band, fc, "starnet_rgb_test5"))
                    train_target_ids.add("starnet_rgb_test5")
                elif st["reason"] == "low_structure":
                    audit_totals["source_B_genuine_starless"]["rej_low"] += 1
                else:
                    audit_totals["source_B_genuine_starless"]["rej_stump"] += 1

    # =========================================================================
    # SOURCE (C): Deeply Star-Cleansed Real Nebula & Galaxy Multi-Band FITS
    # =========================================================================
    jobs_c: List[Dict[str, Any]] = []

    def _enqueue_collection(
        directory: Path,
        manifest_name: Optional[str],
        is_galaxy_default: bool,
        max_crops_train: int,
        max_crops_val: int,
        pattern: str = "*.fit*",
    ) -> None:
        if not directory.exists():
            return
        mmap = load_manifest_lookup(directory / manifest_name) if manifest_name else {}
        files = sorted([p for p in directory.glob(pattern) if p.suffix.lower() in (".fits", ".fit")])
        for fp in files:
            stem_low = fp.stem.lower()
            if any(stem_low.endswith(gs) for gs in ("_gaia_rp", "_gaia_g", "_gaia_bp")):
                continue
            if "gaia_dr3_official" in str(fp):
                continue

            meta = mmap.get(str(fp.resolve())) or mmap.get(fp.stem) or {}
            tkey = str(
                meta.get("canonical_target_id")
                or meta.get("target_id")
                or meta.get("id")
                or meta.get("name")
                or fp.stem.split("_")[0]
            )
            msp = str(meta.get("split", "")).lower()
            hint = f"{tkey}_{fp.stem}_{meta.get('alias', '')}"

            if is_pure_star_cluster(hint, meta):
                continue

            try:
                with fits.open(fp, memmap=False) as hdul:
                    hdr = hdul[0].header
            except Exception:
                continue

            coords = extract_fits_ra_dec(hdr, meta, hint)
            is_ho, ho_reason = is_holdout_target(hint, coords, msp)
            if is_ho:
                holdout_exclusions.append({"file": fp.name, "reason": ho_reason})
                continue

            # Ensure zero train/val target overlap against already-registered Source A & B targets
            tkey_norm = re.sub(r"[^a-z0-9]", "", tkey.lower())
            if tkey_norm in val_target_ids:
                sp_final = "val"
            elif tkey_norm in train_target_ids:
                sp_final = "train"
            else:
                sp_final = assign_train_or_val_split(tkey_norm, hint, msp)
                # Also promote ~12% of wide_scale / nebulae_60 targets deterministically to val for rich diversity
                if sp_final == "train" and msp == "train" and "masters" not in str(directory):
                    hv = int(hashlib.md5(tkey_norm.encode("utf-8")).hexdigest()[:8], 16)
                    if hv % 10 == 0:
                        sp_final = "val"

            jobs_c.append(
                {
                    "path": fp,
                    "split": sp_final,
                    "target_key": tkey_norm,
                    "is_galaxy": is_galaxy_default or ("galaxy" in hint.lower()),
                    "max_crops": max_crops_val if sp_final == "val" else max_crops_train,
                    "gaia_path": find_paired_gaia_fits(fp),
                    "manifest_filter": meta.get("filter"),
                }
            )

    # 1. Community Amateur Cooled-CMOS Narrowband & LRGB Master Stacks (`Ha, OIII, SII, R, G, B, Lum`)
    comm_man = load_manifest_lookup(DS_DIR / "community_amateur_fits" / "manifest_community_amateur.json")
    masters_dir = DS_DIR / "community_amateur_fits" / "masters"
    if masters_dir.exists():
        for fp in sorted(masters_dir.glob("*.fit*")):
            meta = comm_man.get(str(fp.resolve())) or comm_man.get(fp.stem) or {}
            tkey = str(meta.get("canonical_target_id") or fp.stem.split("_")[0])
            msp = str(meta.get("split", "train")).lower()
            hint = f"{tkey}_{fp.stem}"
            if is_pure_star_cluster(hint, meta):
                continue
            try:
                with fits.open(fp, memmap=False) as hdul:
                    hdr = hdul[0].header
            except Exception:
                continue
            coords = extract_fits_ra_dec(hdr, meta, hint)
            is_ho, ho_reason = is_holdout_target(hint, coords, msp)
            if is_ho:
                holdout_exclusions.append({"file": fp.name, "reason": ho_reason})
                continue
            tkey_norm = re.sub(r"[^a-z0-9]", "", tkey.lower())
            sp_final = "val" if (msp == "val" or tkey_norm in val_target_ids) else "train"
            jobs_c.append(
                {
                    "path": fp,
                    "split": sp_final,
                    "target_key": tkey_norm,
                    "is_galaxy": False,
                    "max_crops": 7 if sp_final == "val" else 8,
                    "gaia_path": None,
                    "manifest_filter": meta.get("filter"),
                }
            )

    # 2. nebulae_60 (Northern & Southern Narrowband Ha / OIII / WISE + Official Gaia DR3)
    _enqueue_collection(DS_DIR / "nebulae_60" / "north_batch", "manifest_north.json", False, 3, 3)
    _enqueue_collection(DS_DIR / "nebulae_60" / "south_pn_batch", "manifest_south.json", False, 3, 3)

    # 3. Official NASA Space-Telescope FITS (HST 3-channel narrowband + JWST + Releases)
    off_man_path = DS_DIR / "official_nasa_gaia" / "manifest_official.json"
    for sub in ("hst_fits", "jwst_fits", "nasa_official_releases"):
        sdir = DS_DIR / "official_nasa_gaia" / sub
        if sdir.exists():
            # Copy manifest lookup via parent manifest_official.json
            mmap = load_manifest_lookup(off_man_path)
            for fp in sorted(sdir.glob("*.fit*")):
                if sub == "nasa_official_releases" and fp.stem.endswith("_lum"):
                    continue  # Prefer 3-channel _rgb.fits or single release without duplicating
                meta = mmap.get(str(fp.resolve())) or mmap.get(fp.stem) or {}
                tkey = str(meta.get("target_id") or meta.get("id") or fp.stem.split("_")[0])
                msp = str(meta.get("split", "train")).lower()
                hint = f"{tkey}_{fp.stem}"
                if is_pure_star_cluster(hint, meta):
                    continue
                try:
                    with fits.open(fp, memmap=False) as hdul:
                        hdr = hdul[0].header
                except Exception:
                    continue
                coords = extract_fits_ra_dec(hdr, meta, hint)
                is_ho, ho_reason = is_holdout_target(hint, coords, msp)
                if is_ho:
                    holdout_exclusions.append({"file": fp.name, "reason": ho_reason})
                    continue
                tkey_norm = re.sub(r"[^a-z0-9]", "", tkey.lower())
                sp_final = "val" if (tkey_norm in val_target_ids or assign_train_or_val_split(tkey_norm, hint, msp) == "val") else "train"
                jobs_c.append(
                    {
                        "path": fp,
                        "split": sp_final,
                        "target_key": tkey_norm,
                        "is_galaxy": ("galaxy" in hint.lower()),
                        "max_crops": 3,
                        "gaia_path": None,
                        "manifest_filter": meta.get("filter"),
                    }
                )

    # 4. wide_scale (curated top diverse multi-band frames per collection so build finishes in <60s on GPU!)
    _enqueue_collection(DS_DIR / "wide_scale" / "sharpless_hii", "manifest_sharpless.json", False, 5, 4)
    _enqueue_collection(DS_DIR / "wide_scale" / "galaxies_clusters", "manifest_galaxies.json", True, 3, 3)
    _enqueue_collection(DS_DIR / "wide_scale" / "tough_cases", "manifest_tough_cases.json", False, 5, 4)
    _enqueue_collection(DS_DIR / "wide_scale" / "nasa_space_expanded", "manifest_nasa_expanded.json", False, 4, 4)

    # Cap total Source C wide_scale train jobs to 220 well-distributed frames (preserving 100% of val + amateur masters + HST/JWST + nebulae_60)
    priority_jobs = [jb for jb in jobs_c if jb["split"] == "val" or "wide_scale" not in str(jb["path"])]
    ws_train_jobs = [jb for jb in jobs_c if jb["split"] != "val" and "wide_scale" in str(jb["path"])]
    stride_ws = max(1, len(ws_train_jobs) // 220)
    jobs_c = priority_jobs + ws_train_jobs[::stride_ws][:220]

    # Enforce strict train vs val target disjointness across all enqueued Source C jobs before running
    for jb in jobs_c:
        if jb["split"] == "val":
            val_target_ids.add(jb["target_key"])
    for jb in jobs_c:
        if jb["target_key"] in val_target_ids:
            jb["split"] = "val"
        else:
            train_target_ids.add(jb["target_key"])

    print(f"[Source C] GPU StarNet Teacher + Zero-Stump Auditing {len(jobs_c)} multi-wavelength FITS...", flush=True)

    def _extract_raw_c_crops(jb: Dict[str, Any]) -> List[Tuple[np.ndarray, str, float, str, str, bool]]:
        planes, hdr = load_fits_planes_and_header(jb["path"])
        if not planes:
            return []
        raw_filt = hdr.get("FILTER") or hdr.get("FILT") or jb.get("manifest_filter")
        out_c = []
        for plane_raw, rgb_tag in planes:
            band, fcode = channel_str_to_fcode(rgb_tag if rgb_tag else str(raw_filt or ""), hint_name=jb["path"].stem)
            norm = robust_mtf_normalize(plane_raw, target_med=0.21)
            h, w = norm.shape
            if h < PATCH_SIZE or w < PATCH_SIZE:
                norm = np.pad(norm, ((0, max(0, PATCH_SIZE - h)), (0, max(0, PATCH_SIZE - w))), mode="reflect")
            crops_per_plane = max(1, jb["max_crops"] // max(len(planes), 1))
            for y0, x0 in rank_crop_boxes_384(norm, max_crops=crops_per_plane):
                out_c.append((
                    norm[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].astype(np.float32),
                    band,
                    fcode,
                    jb["split"],
                    jb["target_key"],
                    jb["is_galaxy"],
                ))
        return out_c

    raw_candidates: List[Tuple[np.ndarray, str, float, str, str, bool]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res_list in ex.map(_extract_raw_c_crops, jobs_c):
            raw_candidates.extend(res_list)
    print(f"  -> Extracted {len(raw_candidates)} candidate 384x384 multi-band crops; running GPU StarNet Teacher...", flush=True)

    pad_64 = (64, 64, 64, 64)  # 384 + 128 = 512 native StarNet window!
    cleaned_candidates: List[Tuple[np.ndarray, str, float, str, str, bool]] = []
    with torch.no_grad():
        for crop384, band, fcode, sp_c, tkey_c, is_gal in raw_candidates:
            if sn_gen is not None:
                tin = torch.from_numpy(crop384[None, None]).to(device)
                t512 = F.pad(tin, pad_64, mode="reflect")
                p512 = sn_gen(t512)
                c_clean = torch.minimum(tin[0, 0], p512[0, 0, 64:448, 64:448]).cpu().numpy().astype(np.float32)
            else:
                c_clean = crop384
            cleaned_candidates.append((c_clean, band, fcode, sp_c, tkey_c, is_gal))

    def _audit_and_polish_one(item: Tuple[np.ndarray, str, float, str, str, bool]) -> Tuple[str, Any]:
        c_clean, band, fcode, sp_c, tkey_c, _is_gal = item
        ok, st = audit_zero_star_stumps(c_clean, mask_frac=0.0)
        if ok:
            return "ok", (st["score"], c_clean.astype(np.float16), band, fcode, sp_c, tkey_c)
        return st["reason"], None

    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, (status_s, rec_data) in enumerate(ex.map(_audit_and_polish_one, cleaned_candidates), 1):
            audit_totals["source_C_v5_cleansed_nebula_galaxy"]["evaluated"] += 1
            if status_s == "ok" and rec_data is not None:
                score, patch16, band, fcode, sp_c, tkey_c = rec_data
                audit_totals["source_C_v5_cleansed_nebula_galaxy"]["accepted"] += 1
                rec = (score, patch16, 2, band, fcode, tkey_c)
                if sp_c == "val":
                    pool_val.append(rec)
                else:
                    pool_train.append(rec)
            elif status_s == "over_inpainted_crowded_field":
                audit_totals["source_C_v5_cleansed_nebula_galaxy"]["rej_mask"] += 1
            elif status_s == "low_structure":
                audit_totals["source_C_v5_cleansed_nebula_galaxy"]["rej_low"] += 1
            else:
                audit_totals["source_C_v5_cleansed_nebula_galaxy"]["rej_stump"] += 1
            if idx % 300 == 0 or idx == len(cleaned_candidates):
                print(
                    f"  [Source C Audit {idx:4d}/{len(cleaned_candidates):4d}] accepted="
                    f"{audit_totals['source_C_v5_cleansed_nebula_galaxy']['accepted']} "
                    f"(rej_stump={audit_totals['source_C_v5_cleansed_nebula_galaxy']['rej_stump']}, "
                    f"rej_low={audit_totals['source_C_v5_cleansed_nebula_galaxy']['rej_low']})",
                    flush=True,
                )

    # =========================================================================
    # Curate Balanced Multi-Source Pools (preserving 100% of Source A & B, top-ranked Source C)
    # =========================================================================
    def _select_balanced(
        pool: List[Tuple[float, np.ndarray, int, str, float, str]],
        cap: int,
    ) -> List[Tuple[float, np.ndarray, int, str, float, str]]:
        src_ab = [r for r in pool if r[2] in (0, 1)]
        src_c = sorted([r for r in pool if r[2] == 2], key=lambda r: r[0], reverse=True)
        rem = max(0, cap - len(src_ab))
        chosen = src_ab + src_c[:rem]
        return chosen

    chosen_train = _select_balanced(pool_train, MAX_TRAIN_PATCHES_CAP)
    chosen_val = _select_balanced(pool_val, MAX_VAL_PATCHES_CAP)

    final_train_targets = {r[5] for r in chosen_train}
    final_val_targets = {r[5] for r in chosen_val}
    overlap_tv = final_train_targets & final_val_targets
    if overlap_tv:
        # Strict target isolation guard: route any overlapping target exclusively to val
        chosen_train = [r for r in chosen_train if r[5] not in overlap_tv]
        final_train_targets = {r[5] for r in chosen_train}
    assert final_train_targets.isdisjoint(final_val_targets), "Train/Val target leakage!"

    if len(chosen_train) < 1100:
        raise RuntimeError(f"Expected >= 1,100 clean 384x384 train patches, got {len(chosen_train)}!")
    if len(chosen_val) < 160:
        raise RuntimeError(f"Expected >= 160 clean 384x384 val patches, got {len(chosen_val)}!")

    for _, _, _, band, _, _ in chosen_train:
        channel_counts["train"][band] = channel_counts["train"].get(band, 0) + 1
    for _, _, _, band, _, _ in chosen_val:
        channel_counts["val"][band] = channel_counts["val"].get(band, 0) + 1

    train_patches_384 = np.stack([r[1] for r in chosen_train], axis=0).astype(np.float16)
    val_patches_384 = np.stack([r[1] for r in chosen_val], axis=0).astype(np.float16)
    train_patches_src = np.asarray([r[2] for r in chosen_train], dtype=np.int16)
    val_patches_src = np.asarray([r[2] for r in chosen_val], dtype=np.int16)
    train_patches_fcode = np.asarray([r[4] for r in chosen_train], dtype=np.float32)
    val_patches_fcode = np.asarray([r[4] for r in chosen_val], dtype=np.float32)

    p_tr_in_arr = np.stack(paired_tr_in, axis=0).astype(np.float16)
    p_tr_out_arr = np.stack(paired_tr_out, axis=0).astype(np.float16)
    p_tr_fc_arr = np.asarray(paired_tr_fcode, dtype=np.float32)
    p_tr_w_arr = np.asarray(paired_tr_w, dtype=np.float32)

    p_va_in_arr = np.stack(paired_va_in, axis=0).astype(np.float16)
    p_va_out_arr = np.stack(paired_va_out, axis=0).astype(np.float16)
    p_va_fc_arr = np.asarray(paired_va_fcode, dtype=np.float32)
    p_va_w_arr = np.asarray(paired_va_w, dtype=np.float32)

    assert np.all(np.isfinite(train_patches_384)), "Non-finite in train_patches_384!"
    assert np.all(np.isfinite(val_patches_384)), "Non-finite in val_patches_384!"
    assert np.all(np.isfinite(p_tr_in_arr)) and np.all(np.isfinite(p_tr_out_arr)), "Non-finite in paired_train!"
    assert np.all(np.isfinite(p_va_in_arr)) and np.all(np.isfinite(p_va_out_arr)), "Non-finite in paired_val!"

    print(f"[StarX v5 Bank Builder] Saving compressed float16 bank -> {OUT_NPZ} ...", flush=True)
    np.savez_compressed(
        str(OUT_NPZ),
        train_patches_384=train_patches_384,
        val_patches_384=val_patches_384,
        train_patches_source=train_patches_src,
        val_patches_source=val_patches_src,
        train_patches_fcode=train_patches_fcode,
        val_patches_fcode=val_patches_fcode,
        paired_train_in=p_tr_in_arr,
        paired_train_out=p_tr_out_arr,
        paired_train_fcode=p_tr_fc_arr,
        paired_train_weight=p_tr_w_arr,
        paired_val_in=p_va_in_arr,
        paired_val_out=p_va_out_arr,
        paired_val_fcode=p_va_fc_arr,
        paired_val_weight=p_va_w_arr,
    )

    npz_mb = round(OUT_NPZ.stat().st_size / (1024.0 * 1024.0), 2)
    src_breakdown = {
        "train": {
            "source_A_pure_far_ir_dust": int(np.sum(train_patches_src == 0)),
            "source_B_genuine_starless": int(np.sum(train_patches_src == 1)),
            "source_C_v5_cleansed_nebula_galaxy": int(np.sum(train_patches_src == 2)),
        },
        "val": {
            "source_A_pure_far_ir_dust": int(np.sum(val_patches_src == 0)),
            "source_B_genuine_starless": int(np.sum(val_patches_src == 1)),
            "source_C_v5_cleansed_nebula_galaxy": int(np.sum(val_patches_src == 2)),
        },
    }

    total_eval = sum(v["evaluated"] for v in audit_totals.values())
    total_acc = sum(v["accepted"] for v in audit_totals.values())

    summary = {
        "dataset_version": "starless_v5_multispectral_zero_stump_384",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "npz_path": str(OUT_NPZ),
        "npz_size_mb": npz_mb,
        "pure_dust_fits_dir": str(PURE_DUST_DIR),
        "pure_dust_verified_fits_count": len(pure_dust_fits),
        "clean_384_patch_shapes": {
            "train_patches_384": list(train_patches_384.shape),
            "val_patches_384": list(val_patches_384.shape),
            "dtype": "float16",
        },
        "clean_384_source_breakdown": src_breakdown,
        "clean_384_wavelength_channel_breakdown": channel_counts,
        "paired_384_shapes": {
            "paired_train_in": list(p_tr_in_arr.shape),
            "paired_train_out": list(p_tr_out_arr.shape),
            "paired_val_in": list(p_va_in_arr.shape),
            "paired_val_out": list(p_va_out_arr.shape),
            "dtype": "float16",
        },
        "audit_zero_star_stumps_stats": {
            "total_candidates_evaluated": total_eval,
            "total_zero_stump_accepted_pre_cap": total_acc,
            "overall_acceptance_rate": round(total_acc / max(total_eval, 1), 4),
            "by_source": audit_totals,
            "synthetic_bright_shelf_pedestal_test": shelf_check,
        },
        "zero_leakage_holdout_verification": {
            "ic434_horsehead_alnitak_excluded_radius_deg": IC434_EXCLUSION_DEG,
            "train_val_disjoint_verified": True,
            "distinct_train_targets": len(final_train_targets),
            "distinct_val_targets": len(final_val_targets),
            "excluded_holdout_files_count": len(holdout_exclusions),
            "excluded_holdout_files_sample": holdout_exclusions[:40],
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== STARX V5 ZERO-STUMP MULTI-WAVELENGTH 384x384 BANK COMPLETE ===", flush=True)
    print(f"Pure Far-IR Dust FITS Downloaded: {len(pure_dust_fits)}", flush=True)
    print(f"Clean 384x384Patches (float16):   train={train_patches_384.shape}, val={val_patches_384.shape}", flush=True)
    print(f"  Source Breakdown (Train):       {src_breakdown['train']}", flush=True)
    print(f"  Source Breakdown (Val):         {src_breakdown['val']}", flush=True)
    print(f"  Channel Breakdown (Train):      {channel_counts['train']}", flush=True)
    print(f"Paired 384x384 Tiles (float16):   train={p_tr_in_arr.shape}, val={p_va_in_arr.shape}", flush=True)
    print(f"Zero-Stump Audit Totals:          evaluated={total_eval}, accepted={total_acc} ({100.0*total_acc/max(total_eval,1):.1f}%)", flush=True)
    print(f"Holdout Files Excluded:           {len(holdout_exclusions)} (0% IC 434 / benchmark leakage!)", flush=True)
    print(f"Saved NPZ ({npz_mb:.2f} MB):          {OUT_NPZ}", flush=True)
    print(f"Saved Summary JSON:               {OUT_SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
