#!/usr/bin/env python3
r"""
Official NASA (Hubble HST, James Webb JWST, NASA Image Archive) &
Official ESA Gaia DR3 Space-Photometry Benchmark Downloader.

Exclusive outputs:
  - E:\myAstraAddon\datasets\official_nasa_gaia\hst_fits\*.fits
  - E:\myAstraAddon\datasets\official_nasa_gaia\jwst_fits\*.fits
  - E:\myAstraAddon\datasets\official_nasa_gaia\nasa_official_releases\*.fits
  - E:\myAstraAddon\datasets\official_nasa_gaia\gaia_dr3_official\*.fits
  - E:\myAstraAddon\datasets\official_nasa_gaia\manifest_official.json

Strict disk & integrity rules:
  - Zero writes to C:\ (TEMP/TMP/ASTROPY_CACHE_DIR pinned to E:\myAstraAddon\.tmp).
  - Parallel HTTP downloads (timeout=25s), graceful retry/skip, NEVER solves CAPTCHAs.
  - Every FITS verified for valid pixel coverage > 40% and nanstd > 1e-6 before saving,
    then written as NaN-free float32 FITS and re-verified with astropy.io.fits.
  - Target-grouped leak-free train (~75%) vs strictly held-out test (~25%) split.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce strict disk rule BEFORE importing astropy, scipy, requests, or PyQt6
ROOT_DIR = Path(r"E:\myAstraAddon")
TMP_DIR = ROOT_DIR / ".tmp"
ASTROP_TMP = TMP_DIR / "astropy"
TMP_DIR.mkdir(parents=True, exist_ok=True)
ASTROP_TMP.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["ASTROPY_CACHE_DIR"] = str(ASTROP_TMP)
os.environ["ASTROPY_CACHEDIR"] = str(ASTROP_TMP)
os.environ["XDG_CACHE_HOME"] = str(TMP_DIR)

import numpy as np
import requests
from astropy.io import fits
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage
from scipy import ndimage

OUT_ROOT = ROOT_DIR / "datasets" / "official_nasa_gaia"
HST_DIR = OUT_ROOT / "hst_fits"
JWST_DIR = OUT_ROOT / "jwst_fits"
NASA_REL_DIR = OUT_ROOT / "nasa_official_releases"
GAIA_DIR = OUT_ROOT / "gaia_dr3_official"
MANIFEST_PATH = OUT_ROOT / "manifest_official.json"

HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
NASA_IMAGES_SEARCH_URL = "https://images-api.nasa.gov/search"
HTTP_TIMEOUT = 25
USER_AGENT = "RC-Astro-Siril-Official-NASA-Gaia-Benchmark/1.0 (Astropy; Scientific Research)"

# Strictly held-out sky target groups (~25% of every collection, zero sky overlap with train!)
HELD_OUT_TEST_GROUPS = {
    "M16_Pillars",
    "NGC3132_SouthernRing",
    "M57_Ring",
    "NGC6888_Crescent",
    "NGC6992_Veil",
    "IC434_Horsehead",
}


def get_split_for_group(field_group: str) -> str:
    return "test" if field_group in HELD_OUT_TEST_GROUPS else "train"


def sanitize_ascii(text: Any, max_len: int = 68) -> str:
    """Convert Unicode text to clean printable ASCII safe for FITS header cards."""
    if text is None:
        return ""
    s = str(text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = " ".join(s.split())
    s = "".join(ch for ch in s if 32 <= ord(ch) <= 126)
    return s[:max_len]


def is_captcha_or_html_block(resp: requests.Response) -> bool:
    """Detect anti-bot/CAPTCHA HTML challenges; NEVER attempt to solve or bypass."""
    ct = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ct:
        snippet = resp.text[:2048].lower()
        if any(tok in snippet for tok in ("captcha", "turnstile", "verify you are human", "cloudflare", "hcaptcha")):
            return True
        return True
    return False


def http_get_bytes(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = HTTP_TIMEOUT,
    retries: int = 1,
) -> Optional[bytes]:
    """Thread-safe GET returning raw bytes or None on error/block."""
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if is_captcha_or_html_block(resp):
                return None
            if resp.status_code == 200 and len(resp.content) > 256:
                return resp.content
            if resp.status_code in (400, 403, 404, 422):
                return None
        except requests.RequestException:
            pass
        if attempt < retries:
            time.sleep(0.8 * (attempt + 1))
    return None


WCS_PRESERVE_KEYS = (
    "WCSAXES",
    "CRPIX1",
    "CRPIX2",
    "CDELT1",
    "CDELT2",
    "CD1_1",
    "CD1_2",
    "CD2_1",
    "CD2_2",
    "PC1_1",
    "PC1_2",
    "PC2_1",
    "PC2_2",
    "CROTA2",
    "CTYPE1",
    "CTYPE2",
    "CRVAL1",
    "CRVAL2",
    "LONPOLE",
    "LATPOLE",
    "RADESYS",
    "EQUINOX",
    "BUNIT",
)


def copy_wcs_cards(src_hdr: fits.Header, dst_hdr: fits.Header) -> None:
    for key in WCS_PRESERVE_KEYS:
        if key in src_hdr:
            val = src_hdr[key]
            if isinstance(val, str):
                val = sanitize_ascii(val)
            try:
                dst_hdr[key] = val
            except Exception:
                pass


def smooth_fill_nonfinite_2d(raw: np.ndarray, valid_mask: np.ndarray, zero_fill: bool = False) -> np.ndarray:
    """Guarantee zero NaN/Inf pixels while preserving 100% of valid detector pixels verbatim."""
    arr = np.asarray(raw, dtype=np.float32)
    if bool(valid_mask.all()):
        return np.ascontiguousarray(arr, dtype=np.float32)
    if zero_fill:
        out = np.where(valid_mask, arr, 0.0).astype(np.float32)
        return np.ascontiguousarray(out, dtype=np.float32)

    valid_vals = arr[valid_mask]
    sky_bg = float(np.percentile(valid_vals, 10.0))
    dist, idx = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    nearest_vals = arr[tuple(idx)]
    alpha = np.clip(dist / 12.0, 0.0, 1.0).astype(np.float32)
    filled = (1.0 - alpha) * nearest_vals + alpha * sky_bg
    out = np.where(valid_mask, arr, filled).astype(np.float32)
    out = np.nan_to_num(out, nan=sky_bg, posinf=sky_bg, neginf=sky_bg).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def verify_saved_fits(path: Path) -> Tuple[bool, Optional[Tuple[int, ...]], str]:
    """Open FITS from disk with astropy.io.fits and assert zero NaN/Inf corruption."""
    if not path.exists() or path.stat().st_size < 2880:
        return False, None, "missing_or_too_small"
    try:
        with fits.open(path, memmap=False) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                return False, None, "empty_primary_hdu"
            for idx, hdu in enumerate(hdul):
                if hdu.data is None:
                    continue
                arr = np.asarray(hdu.data)
                if arr.size == 0:
                    return False, None, f"empty_hdu_{idx}"
                if int(np.isnan(arr).sum()) != 0 or int(np.isinf(arr).sum()) != 0:
                    return False, None, f"nan_or_inf_in_hdu_{idx}"
                if float(np.std(arr.astype(np.float64))) <= 1e-6:
                    return False, None, f"zero_variance_hdu_{idx}"
            return True, tuple(int(s) for s in hdul[0].data.shape), "ok"
    except Exception as exc:
        return False, None, f"fits_open_error:{exc}"


# ============================================================================
# 1. Official NASA/ESA Hubble Space Telescope (HST) Pointings
# ============================================================================

HST_POINTINGS: List[Dict[str, Any]] = [
    {
        "stem": "HST_M16_Pillars_f045",
        "field_group": "M16_Pillars",
        "object": "M16 Eagle Nebula Pillars of Creation (fov=0.045)",
        "ra": 274.7007,
        "dec": -13.8067,
        "fov": 0.045,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_M16_Pillars_f080",
        "field_group": "M16_Pillars",
        "object": "M16 Eagle Nebula Pillars Wide (fov=0.08)",
        "ra": 274.7007,
        "dec": -13.8067,
        "fov": 0.080,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_M42_Orion_Core_f080",
        "field_group": "M42_Orion",
        "object": "M42 Orion Nebula Trapezium Core (fov=0.08)",
        "ra": 83.8186,
        "dec": -5.3897,
        "fov": 0.080,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_M42_Orion_Core_f180",
        "field_group": "M42_Orion",
        "object": "M42 Great Orion Nebula Wide (fov=0.18)",
        "ra": 83.8186,
        "dec": -5.3897,
        "fov": 0.180,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_M1_Crab_SNR",
        "field_group": "M1_Crab",
        "object": "M1 Crab Supernova Remnant Filaments",
        "ra": 83.6331,
        "dec": 22.0145,
        "fov": 0.090,
        "bands": [("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO"), ("Halpha", "CDS/P/HST/Halpha")],
    },
    {
        "stem": "HST_NGC3372_Carina_Keyhole",
        "field_group": "NGC3372_Carina",
        "object": "NGC 3372 Carina Keyhole Nebula",
        "ra": 161.1060,
        "dec": -59.6870,
        "fov": 0.080,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_NGC3372_Mystic_Mountain",
        "field_group": "NGC3372_Carina",
        "object": "NGC 3372 Carina Mystic Mountain Pillar",
        "ra": 161.0020,
        "dec": -59.5480,
        "fov": 0.060,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_NGC3372_Mystic_Mountain_f040",
        "field_group": "NGC3372_Carina",
        "object": "NGC 3372 Carina Mystic Mountain Tip (fov=0.04)",
        "ra": 161.0020,
        "dec": -59.5480,
        "fov": 0.040,
        "bands": [("Halpha", "CDS/P/HST/Halpha")],
    },
    {
        "stem": "HST_M57_Ring_Nebula",
        "field_group": "M57_Ring",
        "object": "M57 Ring Planetary Nebula",
        "ra": 283.3962,
        "dec": 33.0292,
        "fov": 0.035,
        "bands": [
            ("Halpha", "CDS/P/HST/Halpha"),
            ("OIII", "CDS/P/HST/OIII"),
            ("EPO", "CDS/P/HST/EPO"),
            ("NII", "CDS/P/HST/NII"),
        ],
    },
    {
        "stem": "HST_NGC6302_Butterfly",
        "field_group": "NGC6302_Butterfly",
        "object": "NGC 6302 Butterfly Bipolar Planetary Nebula",
        "ra": 258.4342,
        "dec": -37.1031,
        "fov": 0.035,
        "bands": [
            ("Halpha", "CDS/P/HST/Halpha"),
            ("OIII", "CDS/P/HST/OIII"),
            ("EPO", "CDS/P/HST/EPO"),
            ("OII", "CDS/P/HST/OII"),
        ],
    },
    {
        "stem": "HST_NGC7635_Bubble",
        "field_group": "NGC7635_Bubble",
        "object": "NGC 7635 Bubble Wolf-Rayet Nebula",
        "ra": 350.1900,
        "dec": 61.2020,
        "fov": 0.090,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_NGC2070_Tarantula_30Dor",
        "field_group": "NGC2070_Tarantula",
        "object": "NGC 2070 Tarantula Nebula / 30 Doradus R136",
        "ra": 84.6760,
        "dec": -69.1010,
        "fov": 0.080,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_M8_Lagoon_Hourglass",
        "field_group": "M8_Lagoon",
        "object": "M8 Lagoon Nebula Hourglass Core",
        "ra": 270.9040,
        "dec": -24.3780,
        "fov": 0.050,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_NGC6543_CatsEye",
        "field_group": "NGC6543_CatsEye",
        "object": "NGC 6543 Cat's Eye Concentric Shells",
        "ra": 269.6392,
        "dec": 66.6330,
        "fov": 0.025,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("OIII", "CDS/P/HST/OIII"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_IC434_Horsehead",
        "field_group": "IC434_Horsehead",
        "object": "IC 434 / Barnard 33 Horsehead Nebula",
        "ra": 85.2460,
        "dec": -2.4580,
        "fov": 0.070,
        "bands": [("EPO", "CDS/P/HST/EPO"), ("Halpha", "CDS/P/HST/Halpha")],
    },
    {
        "stem": "HST_M51_Whirlpool",
        "field_group": "M51_Whirlpool",
        "object": "M51 Whirlpool Spiral Galaxy & HII Regions",
        "ra": 202.4696,
        "dec": 47.1952,
        "fov": 0.140,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_M51_Whirlpool_Core",
        "field_group": "M51_Whirlpool",
        "object": "M51 Whirlpool Inner Spiral H-alpha Knots (fov=0.065)",
        "ra": 202.4696,
        "dec": 47.1952,
        "fov": 0.065,
        "bands": [("Halpha", "CDS/P/HST/Halpha")],
    },
    {
        "stem": "HST_NGC2264_Cone",
        "field_group": "NGC2264_Cone",
        "object": "NGC 2264 Cone Nebula Pillar",
        "ra": 100.2870,
        "dec": 9.5660,
        "fov": 0.060,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("EPO", "CDS/P/HST/EPO")],
    },
    {
        "stem": "HST_NGC2264_Cone_Tip",
        "field_group": "NGC2264_Cone",
        "object": "NGC 2264 Cone Nebula ACS Tip",
        "ra": 100.2750,
        "dec": 9.4320,
        "fov": 0.055,
        "bands": [("Halpha", "CDS/P/HST/Halpha"), ("EPO", "CDS/P/HST/EPO")],
    },
]


# ============================================================================
# 2. Official NASA James Webb Space Telescope (JWST) Pointings
# ============================================================================

JWST_POINTINGS: List[Dict[str, Any]] = [
    # NGC 3324 Cosmic Cliffs
    {
        "stem": "JWST_NGC3324_CosmicCliffs_f080",
        "field_group": "NGC3324_CosmicCliffs",
        "object": "NGC 3324 Carina Cosmic Cliffs (fov=0.08)",
        "ra": 159.2130,
        "dec": -58.6200,
        "fov": 0.080,
        "bands": [
            ("NIRCam", "CDS/P/JWST/Carina-Nebula/NIRCam"),
            ("F200W", "CDS/P/JWST/F200W"),
            ("F444W", "CDS/P/JWST/F444W"),
            ("OPEN", "CDS/P/JWST/OPEN"),
        ],
    },
    {
        "stem": "JWST_NGC3324_CosmicCliffs_f130",
        "field_group": "NGC3324_CosmicCliffs",
        "object": "NGC 3324 Carina Cosmic Cliffs Wide (fov=0.13)",
        "ra": 159.2130,
        "dec": -58.6200,
        "fov": 0.130,
        "bands": [("NIRCam", "CDS/P/JWST/Carina-Nebula/NIRCam")],
    },
    {
        "stem": "JWST_NGC3324_CosmicCliffs_East",
        "field_group": "NGC3324_CosmicCliffs",
        "object": "NGC 3324 Carina Cosmic Cliffs Eastern Ridge",
        "ra": 159.2450,
        "dec": -58.6180,
        "fov": 0.080,
        "bands": [("NIRCam", "CDS/P/JWST/Carina-Nebula/NIRCam"), ("F200W", "CDS/P/JWST/F200W")],
    },
    # Southern Ring NGC 3132
    {
        "stem": "JWST_NGC3132_SouthernRing",
        "field_group": "NGC3132_SouthernRing",
        "object": "NGC 3132 Southern Ring Planetary Nebula",
        "ra": 151.7570,
        "dec": -40.4360,
        "fov": 0.032,
        "bands": [
            ("NIRCam", "CDS/P/JWST/Southern-Ring-Nebula/NIRCam"),
            ("F212N", "CDS/P/JWST/F212N"),
            ("F444W", "CDS/P/JWST/F444W"),
            ("OPEN", "CDS/P/JWST/OPEN"),
        ],
    },
    {
        "stem": "JWST_NGC3132_SouthernRing_Wide",
        "field_group": "NGC3132_SouthernRing",
        "object": "NGC 3132 Southern Ring Outer H2 Halo",
        "ra": 151.7559,
        "dec": -40.4360,
        "fov": 0.040,
        "bands": [("NIRCam", "CDS/P/JWST/Southern-Ring-Nebula/NIRCam")],
    },
    # Tarantula 30 Doradus NGC 2070
    {
        "stem": "JWST_NGC2070_Tarantula_30Dor",
        "field_group": "NGC2070_Tarantula",
        "object": "NGC 2070 Tarantula Nebula 30 Doradus",
        "ra": 84.6760,
        "dec": -69.1010,
        "fov": 0.080,
        "bands": [
            ("EPO", "CDS/P/JWST/EPO"),
            ("F200W", "CDS/P/JWST/F200W"),
            ("F444W", "CDS/P/JWST/F444W"),
            ("OPEN", "CDS/P/JWST/OPEN"),
        ],
    },
    # Orion Bar & M42 Core
    {
        "stem": "JWST_M42_OrionBar",
        "field_group": "M42_Orion",
        "object": "M42 Orion Bar PDR Molecular H2 Front",
        "ra": 83.8350,
        "dec": -5.4150,
        "fov": 0.050,
        "bands": [
            ("F212N", "CDS/P/JWST/F212N"),
            ("EPO", "CDS/P/JWST/EPO"),
            ("F200W", "CDS/P/JWST/F200W"),
        ],
    },
    {
        "stem": "JWST_M42_OrionCore",
        "field_group": "M42_Orion",
        "object": "M42 Orion Inner Nebula F444W",
        "ra": 83.8200,
        "dec": -5.3900,
        "fov": 0.075,
        "bands": [("F444W", "CDS/P/JWST/F444W")],
    },
    # M16 Pillars of Creation
    {
        "stem": "JWST_M16_Pillars",
        "field_group": "M16_Pillars",
        "object": "M16 Eagle Nebula Pillars of Creation JWST",
        "ra": 274.7007,
        "dec": -13.8067,
        "fov": 0.050,
        "bands": [
            ("EPO", "CDS/P/JWST/EPO"),
            ("F200W", "CDS/P/JWST/F200W"),
            ("F444W", "CDS/P/JWST/F444W"),
            ("OPEN", "CDS/P/JWST/OPEN"),
        ],
    },
    # Stephan's Quintet
    {
        "stem": "JWST_StephansQuintet",
        "field_group": "Stephans_Quintet",
        "object": "Stephan's Quintet Interacting Galaxies & Shock Arc",
        "ra": 339.0060,
        "dec": 33.9600,
        "fov": 0.068,
        "bands": [
            ("MIRI", "CDS/P/JWST/Stephans-Quintet/MIRI"),
            ("NIRCam_MIRI", "CDS/P/JWST/Stephans-Quintet/NIRCam-MIRI"),
            ("F200W", "CDS/P/JWST/F200W"),
            ("F444W", "CDS/P/JWST/F444W"),
        ],
    },
    # Cartwheel Ring Galaxy
    {
        "stem": "JWST_Cartwheel",
        "field_group": "Cartwheel_Galaxy",
        "object": "Cartwheel Starburst Ring Galaxy",
        "ra": 9.4245,
        "dec": -33.7138,
        "fov": 0.038,
        "bands": [
            ("NIRCam_MIRI", "CDS/P/JWST/Cartwheel/NIRCam-MIRI"),
            ("F200W", "CDS/P/JWST/F200W"),
            ("F444W", "CDS/P/JWST/F444W"),
        ],
    },
    # SMACS 0723 First Deep Field + JWST F212N H2 Jet + JWST OPEN LMC Star-Forming Field
    {
        "stem": "JWST_SMACS0723_DeepField",
        "field_group": "SMACS0723_DeepField",
        "object": "SMACS J0723.3-7327 Webb First Deep Field",
        "ra": 110.8278,
        "dec": -73.4539,
        "fov": 0.035,
        "bands": [("NIRCam", "CDS/P/JWST/Deep-Field-SMAC0723/NIRCam")],
    },
    {
        "stem": "JWST_SouthernH2_F212N",
        "field_group": "Carina_H2_Jet",
        "object": "JWST NIRCam F212N 2.12um Molecular Hydrogen Field",
        "ra": 159.3661,
        "dec": -69.6575,
        "fov": 0.035,
        "bands": [("F212N", "CDS/P/JWST/F212N")],
    },
    {
        "stem": "JWST_LMC_OPEN_Field",
        "field_group": "LMC_StarForming",
        "object": "JWST OPEN Archive LMC Star-Forming Region",
        "ra": 80.00003,
        "dec": -69.61116,
        "fov": 0.038,
        "bands": [("OPEN", "CDS/P/JWST/OPEN")],
    },
]


# ============================================================================
# 3. Official NASA Image & Video Library Releases (16 Curated Releases -> 32 FITS)
# ============================================================================

NASA_OFFICIAL_QUERIES: List[Dict[str, Any]] = [
    {
        "slug": "NASA_JWST_Carina_Cosmic_Cliffs",
        "field_group": "NGC3324_CosmicCliffs",
        "telescope": "JWST",
        "queries": ["Carina Nebula Cosmic Cliffs JWST", "carina_nebula", "Carina Nebula Webb"],
    },
    {
        "slug": "NASA_JWST_Southern_Ring_Nebula",
        "field_group": "NGC3132_SouthernRing",
        "telescope": "JWST",
        "queries": ["Southern Ring Nebula JWST", "southern_ring_nebula", "Southern Ring Nebula Webb"],
    },
    {
        "slug": "NASA_JWST_SMACS0723_Deep_Field",
        "field_group": "SMACS0723_DeepField",
        "telescope": "JWST",
        "queries": ["webb_first_deep_field", "SMACS 0723 Webb"],
    },
    {
        "slug": "NASA_Pillars_of_Creation_M16",
        "field_group": "M16_Pillars",
        "telescope": "HST",
        "queries": ["Pillars of Creation JWST", "Pillars of Creation Hubble", "Eagle Nebula Pillars Hubble"],
    },
    {
        "slug": "NASA_Tarantula_Nebula_30Dor",
        "field_group": "NGC2070_Tarantula",
        "telescope": "HST",
        "queries": ["Tarantula Nebula JWST", "Tarantula Nebula Hubble", "30 Doradus Hubble"],
    },
    {
        "slug": "NASA_Orion_Nebula_M42",
        "field_group": "M42_Orion",
        "telescope": "HST",
        "queries": ["Orion Nebula JWST", "Orion Nebula Hubble"],
    },
    {
        "slug": "NASA_Ring_Nebula_M57",
        "field_group": "M57_Ring",
        "telescope": "HST",
        "queries": ["Ring Nebula M57 JWST", "Ring Nebula M57 Hubble", "Ring Nebula Hubble"],
    },
    {
        "slug": "NASA_Crab_Nebula_M1",
        "field_group": "M1_Crab",
        "telescope": "HST",
        "queries": ["Crab Nebula JWST", "Crab Nebula Hubble"],
    },
    {
        "slug": "NASA_Veil_Nebula_NGC6992",
        "field_group": "NGC6992_Veil",
        "telescope": "HST",
        "queries": ["Veil Nebula Hubble"],
    },
    {
        "slug": "NASA_Bubble_Nebula_Hubble",
        "field_group": "NGC7635_Bubble",
        "telescope": "HST",
        "queries": ["Hubble Captures Bubbles And Baby Stars", "Bubble Nebula Hubble"],
    },
    {
        "slug": "NASA_Lagoon_Nebula_M8",
        "field_group": "M8_Lagoon",
        "telescope": "HST",
        "queries": ["Lagoon Nebula Hubble"],
    },
    {
        "slug": "NASA_Horsehead_Nebula_IC434",
        "field_group": "IC434_Horsehead",
        "telescope": "HST",
        "queries": ["Horsehead Nebula Hubble"],
    },
    {
        "slug": "NASA_Butterfly_Nebula_NGC6302",
        "field_group": "NGC6302_Butterfly",
        "telescope": "HST",
        "queries": ["Butterfly Nebula Hubble"],
    },
    {
        "slug": "NASA_Mystic_Mountain_Carina",
        "field_group": "NGC3372_Carina",
        "telescope": "HST",
        "queries": ["Mystic Mountain Hubble"],
    },
    {
        "slug": "NASA_Cats_Eye_Nebula_NGC6543",
        "field_group": "NGC6543_CatsEye",
        "telescope": "HST",
        "queries": ["Cat Eye Nebula Hubble"],
    },
    {
        "slug": "NASA_Helix_Nebula_NGC7293",
        "field_group": "NGC7293_Helix",
        "telescope": "HST",
        "queries": ["Helix Nebula Hubble"],
    },
    {
        "slug": "NASA_Trifid_Nebula_M20",
        "field_group": "M20_Trifid",
        "telescope": "HST",
        "queries": ["Trifid Nebula Hubble"],
    },
    {
        "slug": "NASA_Cone_Nebula_NGC2264",
        "field_group": "NGC2264_Cone",
        "telescope": "HST",
        "queries": ["Cone Nebula Hubble"],
    },
    {
        "slug": "NASA_Rosette_Nebula_NGC2237",
        "field_group": "NGC2237_Rosette",
        "telescope": "NASA",
        "queries": ["Rosette Nebula"],
    },
    {
        "slug": "NASA_Ant_Nebula_Mz3",
        "field_group": "Mz3_AntNebula",
        "telescope": "HST",
        "queries": ["Ant Nebula Hubble", "PIA04216"],
    },
]


# ============================================================================
# 4. Official ESA Gaia DR3 3-Band Sky Maps + Co-Registered Narrowband/Optical
#    (16 Iconic Fields: 12 Train + 4 Strictly Held-Out Test = 64 FITS!)
# ============================================================================

GAIA_DR3_BANDS: List[Tuple[str, str]] = [
    ("flux_G", "CDS/P/DM/flux-G/I/355/gaiadr3"),
    ("flux_Rp", "CDS/P/DM/flux-Rp/I/355/gaiadr3"),
    ("flux_Bp", "CDS/P/DM/flux-Bp/I/355/gaiadr3"),
]

GAIA_BENCHMARK_FIELDS: List[Dict[str, Any]] = [
    {
        "field_id": "M16_Eagle_Pillars",
        "field_group": "M16_Pillars",
        "object": "M16 Eagle Nebula & Pillars of Creation",
        "ra": 274.7007,
        "dec": -13.8067,
        "fov": 0.35,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "M42_Orion_Nebula",
        "field_group": "M42_Orion",
        "object": "M42 Great Orion Nebula",
        "ra": 83.8186,
        "dec": -5.3897,
        "fov": 0.40,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC3372_Carina_Nebula",
        "field_group": "NGC3372_Carina",
        "object": "NGC 3372 Carina Keyhole & Eta Carinae",
        "ra": 161.1060,
        "dec": -59.6870,
        "fov": 0.45,
        "coreg_candidates": [("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC6888_Crescent_Nebula",
        "field_group": "NGC6888_Crescent",
        "object": "NGC 6888 Crescent Wolf-Rayet Shell",
        "ra": 303.0270,
        "dec": 38.3550,
        "fov": 0.40,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "IC1805_Heart_Melotte15",
        "field_group": "IC1805_Heart",
        "object": "IC 1805 Heart Nebula & Melotte 15",
        "ra": 38.1750,
        "dec": 61.4570,
        "fov": 0.45,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC6992_Eastern_Veil",
        "field_group": "NGC6992_Veil",
        "object": "NGC 6992 Eastern Veil Supernova Remnant",
        "ra": 314.0500,
        "dec": 31.7200,
        "fov": 0.45,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "IC1396_Elephants_Trunk",
        "field_group": "IC1396_ElephantsTrunk",
        "object": "IC 1396 Elephant's Trunk Globule",
        "ra": 324.2500,
        "dec": 57.4900,
        "fov": 0.45,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC2237_Rosette_Nebula",
        "field_group": "NGC2237_Rosette",
        "object": "NGC 2237 Rosette Nebula & Central Cavity",
        "ra": 97.9800,
        "dec": 4.9500,
        "fov": 0.50,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "M8_Lagoon_Nebula",
        "field_group": "M8_Lagoon",
        "object": "M8 Lagoon Nebula Emission Complex",
        "ra": 270.9040,
        "dec": -24.3780,
        "fov": 0.40,
        "coreg_candidates": [("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC2070_Tarantula_30Dor",
        "field_group": "NGC2070_Tarantula",
        "object": "NGC 2070 Tarantula Nebula 30 Doradus",
        "ra": 84.6760,
        "dec": -69.1010,
        "fov": 0.30,
        "coreg_candidates": [("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC3324_Cosmic_Cliffs",
        "field_group": "NGC3324_CosmicCliffs",
        "object": "NGC 3324 Cosmic Cliffs JWST Co-Registered Field",
        "ra": 159.2130,
        "dec": -58.6200,
        "fov": 0.09,
        "coreg_candidates": [("JWST_F200W", "CDS/P/JWST/F200W"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC7000_Cygnus_Wall",
        "field_group": "NGC7000_CygnusWall",
        "object": "NGC 7000 North America Nebula Cygnus Wall",
        "ra": 314.7500,
        "dec": 43.7500,
        "fov": 0.45,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "IC434_Horsehead_Nebula",
        "field_group": "IC434_Horsehead",
        "object": "IC 434 Horsehead & Flame Emission Front",
        "ra": 85.2460,
        "dec": -2.4580,
        "fov": 0.35,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "NGC7635_Bubble_Nebula",
        "field_group": "NGC7635_Bubble",
        "object": "NGC 7635 Bubble Nebula Wide Field",
        "ra": 350.1900,
        "dec": 61.2020,
        "fov": 0.35,
        "coreg_candidates": [("NSNS_Halpha", "simg.de/P/NSNS/DR0_2/halpha"), ("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "M17_Omega_Swan_Nebula",
        "field_group": "M17_Omega",
        "object": "M17 Omega / Swan HII Star-Forming Region",
        "ra": 275.1960,
        "dec": -16.1720,
        "fov": 0.40,
        "coreg_candidates": [("DSS2_Red", "CDS/P/DSS2/red")],
    },
    {
        "field_id": "M20_Trifid_Nebula",
        "field_group": "M20_Trifid",
        "object": "M20 Trifid Emission & Reflection Nebula",
        "ra": 270.6000,
        "dec": -23.0300,
        "fov": 0.38,
        "coreg_candidates": [("DSS2_Red", "CDS/P/DSS2/red")],
    },
]


# ============================================================================
# Download Workers
# ============================================================================

def download_hips2fits_cutout(
    dest_path: Path,
    category: str,
    telescope: str,
    stem_id: str,
    field_group: str,
    obj_name: str,
    band_label: str,
    hips_id: str,
    ra: float,
    dec: float,
    fov: float,
    min_valid_cov: float = 0.40,
    zero_fill_nonfinite: bool = False,
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Fetch a 512x512 TAN-projected FITS from CDS hips2fits, validate >40% coverage, and write NaN-free float32 FITS."""
    split = get_split_for_group(field_group)

    if not force and dest_path.exists():
        ok, shape, _ = verify_saved_fits(dest_path)
        if ok and shape is not None:
            with fits.open(dest_path, mode="update", memmap=False) as hdul:
                arr = np.asarray(hdul[0].data, dtype=np.float32)
                hdr = hdul[0].header
                if hdr.get("SPLIT") != split:
                    hdr["SPLIT"] = split
                    hdul.flush()
                valid_cov = float(hdr.get("VALIDCOV", 1.0))
                raw_std = float(hdr.get("RAW_STD", float(np.std(arr))))
            if valid_cov > min_valid_cov and raw_std > 1e-6:
                return {
                    "id": stem_id,
                    "category": category,
                    "split": split,
                    "field_group": field_group,
                    "object": obj_name,
                    "filename": dest_path.name,
                    "rel_path": str(dest_path.relative_to(OUT_ROOT)).replace("\\", "/"),
                    "abs_path": str(dest_path),
                    "telescope_or_survey": telescope,
                    "band_or_modality": band_label,
                    "hips_id": hips_id,
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "fov_deg": fov,
                    "shape": list(shape),
                    "dtype": "float32",
                    "valid_pixel_coverage": round(valid_cov, 4),
                    "raw_nanstd": float(f"{raw_std:.6g}"),
                    "min": round(float(np.min(arr)), 6),
                    "max": round(float(np.max(arr)), 6),
                    "mean": round(float(np.mean(arr)), 6),
                    "std": round(float(np.std(arr)), 6),
                }

    params = {
        "hips": hips_id,
        "width": 512,
        "height": 512,
        "projection": "TAN",
        "coordsys": "icrs",
        "ra": ra,
        "dec": dec,
        "fov": fov,
        "format": "fits",
    }
    raw_bytes = http_get_bytes(HIPS2FITS_URL, params=params, timeout=HTTP_TIMEOUT, retries=1)
    if raw_bytes is None:
        return None

    try:
        with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                return None
            raw_data = hdul[0].data
            src_hdr = hdul[0].header.copy()
    except Exception:
        return None

    # Case A: 3-channel or 4-channel uint8 color HiPS (e.g. HST/EPO, JWST/NIRCam, JWST/EPO)
    if raw_data.ndim == 3 and raw_data.dtype == np.uint8 and raw_data.shape[0] in (3, 4):
        if raw_data.shape[0] == 4:
            valid_mask = (raw_data[3] > 0) & (raw_data[:3].sum(axis=0) > 0)
        else:
            valid_mask = raw_data[:3].sum(axis=0) > 0
        valid_cov = float(valid_mask.mean())
        if valid_cov <= min_valid_cov:
            return None
        rgb = np.ascontiguousarray(raw_data[:3].astype(np.float32) / 255.0, dtype=np.float32)
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
        raw_std = float(np.std(rgb[:, valid_mask])) if np.any(valid_mask) else 0.0
        if raw_std <= 1e-6:
            return None
        clean_data = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    # Case B: 2D physical science FITS (HST Halpha/OIII/NII/OII, JWST F212N/F200W/F444W/OPEN, Gaia DR3 G/Rp/Bp, NSNS, DSS2)
    else:
        plane = np.asarray(raw_data, dtype=np.float32)
        while plane.ndim > 2:
            plane = plane[0]
        if plane.ndim != 2 or plane.shape[0] < 256 or plane.shape[1] < 256:
            return None
        valid_mask = np.isfinite(plane)
        valid_cov = float(valid_mask.mean())
        if valid_cov <= min_valid_cov:
            return None
        raw_std = float(np.nanstd(plane))
        if not np.isfinite(raw_std) or raw_std <= 1e-6:
            return None
        clean_data = smooth_fill_nonfinite_2d(plane, valid_mask, zero_fill=zero_fill_nonfinite)
        if float(np.std(clean_data.astype(np.float64))) <= 1e-6:
            return None

    # Build clean FITS with preserved WCS + authoritative metadata
    hdu = fits.PrimaryHDU(data=clean_data)
    copy_wcs_cards(src_hdr, hdu.header)
    hdu.header["TELESCOP"] = sanitize_ascii(telescope, 40)
    hdu.header["OBJECT"] = sanitize_ascii(obj_name, 60)
    hdu.header["BAND"] = sanitize_ascii(band_label, 40)
    hdu.header["HIPS_ID"] = sanitize_ascii(hips_id, 68)
    hdu.header["RA_DEG"] = float(ra)
    hdu.header["DEC_DEG"] = float(dec)
    hdu.header["FOV_DEG"] = float(fov)
    hdu.header["VALIDCOV"] = round(valid_cov, 5)
    hdu.header["RAW_STD"] = float(f"{raw_std:.6g}")
    hdu.header["SPLIT"] = split
    hdu.header["FLDGROUP"] = sanitize_ascii(field_group, 40)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(dest_path, overwrite=True)

    ok, shape, reason = verify_saved_fits(dest_path)
    if not ok or shape is None:
        try:
            dest_path.unlink(missing_ok=True)
        except Exception:
            pass
        print(f"  [WARN] Verification failed on {dest_path.name}: {reason}")
        return None

    return {
        "id": stem_id,
        "category": category,
        "split": split,
        "field_group": field_group,
        "object": obj_name,
        "filename": dest_path.name,
        "rel_path": str(dest_path.relative_to(OUT_ROOT)).replace("\\", "/"),
        "abs_path": str(dest_path),
        "telescope_or_survey": telescope,
        "band_or_modality": band_label,
        "hips_id": hips_id,
        "ra_deg": ra,
        "dec_deg": dec,
        "fov_deg": fov,
        "shape": list(shape),
        "dtype": "float32",
        "valid_pixel_coverage": round(valid_cov, 4),
        "raw_nanstd": float(f"{raw_std:.6g}"),
        "min": round(float(np.min(clean_data)), 6),
        "max": round(float(np.max(clean_data)), 6),
        "mean": round(float(np.mean(clean_data)), 6),
        "std": round(float(np.std(clean_data)), 6),
    }


NON_ASTRO_EXCLUSION_KEYWORDS = (
    "town hall",
    "engineer",
    "cleanroom",
    "auditorium",
    "panel",
    "podium",
    "administrator",
    "keynote",
    "artist concept",
    "artist's concept",
    "illustration",
    "full-scale model",
    "mirror deployment",
    "transmission_spectrum",
)


def decode_image_bytes_to_rgb_and_lum(img_bytes: bytes) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Decode JPEG/PNG bytes via PyQt6.QtGui.QImage into clean 768x768 or 512x512 float32 [0,1] RGB & Luminance."""
    qimg = QImage.fromData(img_bytes)
    if qimg.isNull():
        return None
    w, h = qimg.width(), qimg.height()
    if w < 160 or h < 160:
        return None

    side = min(w, h)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    cropped = qimg.copy(x0, y0, side, side)
    target_px = 768 if side >= 640 else 512

    resized = cropped.scaled(
        target_px,
        target_px,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    ).convertToFormat(QImage.Format.Format_RGBA8888)

    bpl = resized.bytesPerLine()
    ptr = resized.constBits()
    ptr.setsize(target_px * bpl)
    rgba = (
        np.frombuffer(ptr, dtype=np.uint8)
        .reshape((target_px, bpl))[:, : target_px * 4]
        .reshape((target_px, target_px, 4))
        .copy()
    )

    # Flip vertically to standard bottom-up FITS image orientation
    rgba = rgba[::-1, :, :]
    rgb_chw = np.ascontiguousarray(
        np.transpose(rgba[:, :, :3].astype(np.float32) / 255.0, (2, 0, 1)),
        dtype=np.float32,
    )
    rgb_chw = np.clip(np.nan_to_num(rgb_chw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    lum_hw = np.ascontiguousarray(
        0.2126 * rgb_chw[0] + 0.7152 * rgb_chw[1] + 0.0722 * rgb_chw[2],
        dtype=np.float32,
    )
    if float(np.std(lum_hw)) <= 1e-4:
        return None
    return rgb_chw, lum_hw


def fetch_single_nasa_release(
    spec: Dict[str, Any],
    used_nasa_ids: set,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Query official NASA Image & Video Library API and save clean RGB + Luminance FITS files."""
    slug = spec["slug"]
    field_group = spec["field_group"]
    telescope = spec["telescope"]
    split = get_split_for_group(field_group)

    rgb_path = NASA_REL_DIR / f"{slug}_rgb.fits"
    lum_path = NASA_REL_DIR / f"{slug}_lum.fits"

    if not force and rgb_path.exists() and lum_path.exists():
        ok_rgb, shape_rgb, _ = verify_saved_fits(rgb_path)
        ok_lum, shape_lum, _ = verify_saved_fits(lum_path)
        if ok_rgb and ok_lum and shape_rgb is not None and shape_lum is not None:
            out_records = []
            for mode, pth, shp in (("Release_RGB", rgb_path, shape_rgb), ("Release_Luminance", lum_path, shape_lum)):
                with fits.open(pth, mode="update", memmap=False) as hdul:
                    arr = np.asarray(hdul[0].data, dtype=np.float32)
                    hdr = hdul[0].header
                    if hdr.get("SPLIT") != split:
                        for h in hdul:
                            h.header["SPLIT"] = split
                        hdul.flush()
                    nid = str(hdr.get("NASA_ID", ""))
                    title = str(hdr.get("TITLE", slug))
                    center = str(hdr.get("CENTER", "NASA"))
                    src_url = str(hdr.get("SRC_URL", ""))
                if nid:
                    used_nasa_ids.add(nid)
                out_records.append(
                    {
                        "id": f"{slug}_{'rgb' if 'RGB' in mode else 'lum'}",
                        "category": "nasa_official_releases",
                        "split": split,
                        "field_group": field_group,
                        "object": title,
                        "filename": pth.name,
                        "rel_path": str(pth.relative_to(OUT_ROOT)).replace("\\", "/"),
                        "abs_path": str(pth),
                        "telescope_or_survey": f"NASA_{telescope}_Release",
                        "band_or_modality": mode,
                        "hips_id": None,
                        "ra_deg": None,
                        "dec_deg": None,
                        "fov_deg": None,
                        "shape": list(shp),
                        "dtype": "float32",
                        "valid_pixel_coverage": 1.0,
                        "raw_nanstd": round(float(np.std(arr)), 6),
                        "min": round(float(np.min(arr)), 6),
                        "max": round(float(np.max(arr)), 6),
                        "mean": round(float(np.mean(arr)), 6),
                        "std": round(float(np.std(arr)), 6),
                        "nasa_metadata": {
                            "nasa_id": nid,
                            "title": title,
                            "center": center,
                            "source_url": src_url,
                        },
                    }
                )
            return out_records

    chosen_meta: Optional[Dict[str, str]] = None
    matched_query = ""

    for q in spec["queries"]:
        raw_json = http_get_bytes(
            NASA_IMAGES_SEARCH_URL,
            params={"q": q, "media_type": "image"},
            timeout=HTTP_TIMEOUT,
            retries=1,
        )
        if raw_json is None:
            continue
        try:
            payload = json.loads(raw_json.decode("utf-8", errors="replace"))
            items = payload.get("collection", {}).get("items", [])
        except Exception:
            continue

        for it in items[:10]:
            data_list = it.get("data") or []
            links_list = it.get("links") or []
            if not data_list or not links_list:
                continue
            d0 = data_list[0]
            nid = str(d0.get("nasa_id") or "").strip()
            if not nid or nid in used_nasa_ids:
                continue
            title = str(d0.get("title") or "")
            desc = str(d0.get("description") or "")
            center = str(d0.get("center") or "NASA")
            date_created = str(d0.get("date_created") or "")
            combined_low = (title + " " + desc).lower()
            if any(bad in combined_low for bad in NON_ASTRO_EXCLUSION_KEYWORDS):
                continue
            preview_href = str(links_list[0].get("href") or "").strip()
            if not preview_href.startswith("https://"):
                continue
            chosen_meta = {
                "nasa_id": nid,
                "title": title,
                "center": center,
                "date_created": date_created,
                "preview_href": preview_href,
            }
            matched_query = q
            break
        if chosen_meta is not None:
            break

    if chosen_meta is None:
        print(f"  [SKIP] No clean NASA Image API match for {slug}")
        return []

    preview_url = chosen_meta["preview_href"]
    candidate_urls = []
    if preview_url.endswith("~thumb.jpg") or preview_url.endswith("~small.jpg"):
        base_prefix = preview_url.rsplit("~", 1)[0]
        candidate_urls.append(base_prefix + "~medium.jpg")
        candidate_urls.append(base_prefix + "~large.jpg")
    candidate_urls.append(preview_url)

    decoded: Optional[Tuple[np.ndarray, np.ndarray]] = None
    final_img_url = preview_url
    for img_url in candidate_urls:
        # Space-encode URL safely if filename contains spaces
        safe_url = img_url.replace(" ", "%20")
        img_bytes = http_get_bytes(safe_url, timeout=HTTP_TIMEOUT, retries=1)
        if img_bytes is None:
            continue
        decoded = decode_image_bytes_to_rgb_and_lum(img_bytes)
        if decoded is not None:
            final_img_url = safe_url
            break

    if decoded is None:
        print(f"  [SKIP] Image decode failed for {slug} ({chosen_meta['nasa_id']})")
        return []

    rgb_chw, lum_hw = decoded
    used_nasa_ids.add(chosen_meta["nasa_id"])

    NASA_REL_DIR.mkdir(parents=True, exist_ok=True)
    clean_nid = sanitize_ascii(chosen_meta["nasa_id"], 64)
    clean_title = sanitize_ascii(chosen_meta["title"], 68)
    clean_center = sanitize_ascii(chosen_meta["center"], 40)
    clean_date = sanitize_ascii(chosen_meta["date_created"], 32)
    clean_query = sanitize_ascii(matched_query, 56)
    clean_url = sanitize_ascii(final_img_url, 68)

    def stamp_nasa_header(hdr: fits.Header, modality: str) -> None:
        hdr["NASA_ID"] = clean_nid
        hdr["TITLE"] = clean_title
        hdr["CENTER"] = clean_center
        hdr["TELESCOP"] = sanitize_ascii(telescope, 32)
        hdr["DATE_OBS"] = clean_date
        hdr["MODALITY"] = modality
        hdr["QUERY"] = clean_query
        hdr["SRC_URL"] = clean_url
        hdr["VALIDCOV"] = 1.0
        hdr["SPLIT"] = split
        hdr["FLDGROUP"] = sanitize_ascii(field_group, 40)

    # Save (3, H, W) RGB FITS (plus LUMINANCE extension for convenience)
    hdu_rgb = fits.PrimaryHDU(data=rgb_chw)
    stamp_nasa_header(hdu_rgb.header, "RGB_CHW_FLOAT32")
    hdu_rgb_lum_ext = fits.ImageHDU(data=lum_hw, name="LUMINANCE")
    stamp_nasa_header(hdu_rgb_lum_ext.header, "LUMINANCE_HW_FLOAT32")
    fits.HDUList([hdu_rgb, hdu_rgb_lum_ext]).writeto(rgb_path, overwrite=True)

    # Save (H, W) Luminance PrimaryHDU FITS
    hdu_lum = fits.PrimaryHDU(data=lum_hw)
    stamp_nasa_header(hdu_lum.header, "LUMINANCE_HW_FLOAT32")
    hdu_lum.writeto(lum_path, overwrite=True)

    out_records = []
    for mode, pth, arr in (
        ("Release_RGB", rgb_path, rgb_chw),
        ("Release_Luminance", lum_path, lum_hw),
    ):
        ok, shp, reason = verify_saved_fits(pth)
        if not ok or shp is None:
            print(f"  [WARN] NASA release FITS verification failed on {pth.name}: {reason}")
            continue
        out_records.append(
            {
                "id": f"{slug}_{'rgb' if 'RGB' in mode else 'lum'}",
                "category": "nasa_official_releases",
                "split": split,
                "field_group": field_group,
                "object": clean_title,
                "filename": pth.name,
                "rel_path": str(pth.relative_to(OUT_ROOT)).replace("\\", "/"),
                "abs_path": str(pth),
                "telescope_or_survey": f"NASA_{telescope}_Release",
                "band_or_modality": mode,
                "hips_id": None,
                "ra_deg": None,
                "dec_deg": None,
                "fov_deg": None,
                "shape": list(shp),
                "dtype": "float32",
                "valid_pixel_coverage": 1.0,
                "raw_nanstd": round(float(np.std(arr)), 6),
                "min": round(float(np.min(arr)), 6),
                "max": round(float(np.max(arr)), 6),
                "mean": round(float(np.mean(arr)), 6),
                "std": round(float(np.std(arr)), 6),
                "nasa_metadata": {
                    "nasa_id": clean_nid,
                    "title": clean_title,
                    "center": clean_center,
                    "source_url": final_img_url,
                },
            }
        )
    return out_records


def fetch_gaia_dr3_field_bundle(
    field_spec: Dict[str, Any],
    force: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Download all 3 Official ESA Gaia DR3 flux bands (G, Rp, Bp) + co-registered optical/narrowband FITS."""
    fid = field_spec["field_id"]
    fgroup = field_spec["field_group"]
    obj = field_spec["object"]
    ra = float(field_spec["ra"])
    dec = float(field_spec["dec"])
    fov = float(field_spec["fov"])
    split = get_split_for_group(fgroup)

    band_records: Dict[str, Dict[str, Any]] = {}
    items: List[Dict[str, Any]] = []

    for band_tag, hips_id in GAIA_DR3_BANDS:
        fname = f"{fid}_gaia_dr3_{band_tag}.fits"
        dest = GAIA_DIR / fname
        rec = download_hips2fits_cutout(
            dest_path=dest,
            category="gaia_dr3_official",
            telescope="ESA_Gaia_DR3",
            stem_id=f"{fid}_gaia_dr3_{band_tag}",
            field_group=fgroup,
            obj_name=obj,
            band_label=f"Gaia_DR3_{band_tag}",
            hips_id=hips_id,
            ra=ra,
            dec=dec,
            fov=fov,
            min_valid_cov=0.40,
            zero_fill_nonfinite=True,
            force=force,
        )
        if rec is None:
            return None, []
        band_records[band_tag] = rec
        items.append(rec)

    # Co-registered optical / narrowband observation at EXACT same (ra, dec, fov, 512x512)
    coreg_rec: Optional[Dict[str, Any]] = None
    for survey_tag, coreg_hips in field_spec["coreg_candidates"]:
        fname = f"{fid}_coreg_{survey_tag}.fits"
        dest = GAIA_DIR / fname
        rec = download_hips2fits_cutout(
            dest_path=dest,
            category="gaia_dr3_official",
            telescope=survey_tag,
            stem_id=f"{fid}_coreg_{survey_tag}",
            field_group=fgroup,
            obj_name=obj,
            band_label=f"Coreg_{survey_tag}",
            hips_id=coreg_hips,
            ra=ra,
            dec=dec,
            fov=fov,
            min_valid_cov=0.65,
            zero_fill_nonfinite=False,
            force=force,
        )
        if rec is not None:
            coreg_rec = rec
            items.append(rec)
            break

    if coreg_rec is None:
        return None, []

    bundle = {
        "field_id": fid,
        "field_group": fgroup,
        "object": obj,
        "split": split,
        "ra_deg": ra,
        "dec_deg": dec,
        "fov_deg": fov,
        "width": 512,
        "height": 512,
        "projection": "TAN",
        "coordsys": "icrs",
        "gaia_flux_G": band_records["flux_G"]["rel_path"],
        "gaia_flux_Rp": band_records["flux_Rp"]["rel_path"],
        "gaia_flux_Bp": band_records["flux_Bp"]["rel_path"],
        "coreg_observation": coreg_rec["rel_path"],
        "coreg_survey": coreg_rec["telescope_or_survey"],
        "coreg_hips_id": coreg_rec["hips_id"],
    }
    return bundle, items


# ============================================================================
# Orchestration & Full Audit
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="Official NASA (HST, JWST, Archive) & ESA Gaia DR3 Downloader")
    parser.add_argument("--force", action="store_true", help="Re-download all files even if cached")
    parser.add_argument("--workers", type=int, default=8, help="Parallel download worker threads")
    args = parser.parse_args()

    t0 = time.time()
    for d in (OUT_ROOT, HST_DIR, JWST_DIR, NASA_REL_DIR, GAIA_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Official NASA (HST, JWST, NASA Archive) & ESA Gaia DR3 Benchmark Downloader")
    print(f"Temp/Cache Dir : {TMP_DIR} (zero C: writes)")
    print(f"Output Dir     : {OUT_ROOT}")
    print("=" * 78)

    all_items: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------------
    # Phase 1 & 2: Parallel HST + JWST HiPS2FITS Downloads
    # ------------------------------------------------------------------------
    hips_jobs: List[Dict[str, Any]] = []
    for pt in HST_POINTINGS:
        for band_label, hips_id in pt["bands"]:
            fname = f"{pt['stem']}_{band_label}.fits"
            hips_jobs.append(
                {
                    "dest_path": HST_DIR / fname,
                    "category": "hst_fits",
                    "telescope": "HST",
                    "stem_id": f"{pt['stem']}_{band_label}",
                    "field_group": pt["field_group"],
                    "obj_name": pt["object"],
                    "band_label": f"HST_{band_label}",
                    "hips_id": hips_id,
                    "ra": pt["ra"],
                    "dec": pt["dec"],
                    "fov": pt["fov"],
                    "force": args.force,
                }
            )

    for pt in JWST_POINTINGS:
        for band_label, hips_id in pt["bands"]:
            fname = f"{pt['stem']}_{band_label}.fits"
            hips_jobs.append(
                {
                    "dest_path": JWST_DIR / fname,
                    "category": "jwst_fits",
                    "telescope": "JWST",
                    "stem_id": f"{pt['stem']}_{band_label}",
                    "field_group": pt["field_group"],
                    "obj_name": pt["object"],
                    "band_label": f"JWST_{band_label}",
                    "hips_id": hips_id,
                    "ra": pt["ra"],
                    "dec": pt["dec"],
                    "fov": pt["fov"],
                    "force": args.force,
                }
            )

    print(f"\n[1/4] Probing & downloading {len(hips_jobs)} Official HST & JWST FITS cutouts (workers={args.workers})...")
    hst_kept, jwst_kept = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(download_hips2fits_cutout, **job): job for job in hips_jobs}
        for fut in as_completed(future_map):
            job = future_map[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"  [ERR] {job['stem_id']}: {exc}")
                continue
            if rec is not None:
                all_items.append(rec)
                if rec["category"] == "hst_fits":
                    hst_kept += 1
                else:
                    jwst_kept += 1
                print(
                    f"  [OK] {rec['category']:9s} | {rec['split']:5s} | {rec['filename']:44s} "
                    f"| shape={rec['shape']} | cov={rec['valid_pixel_coverage']*100:5.1f}%"
                )

    print(f"  -> Kept {hst_kept} Official HST FITS and {jwst_kept} Official JWST FITS (all >40% valid coverage).")

    # ------------------------------------------------------------------------
    # Phase 3: Official NASA Image & Video Library Releases
    # ------------------------------------------------------------------------
    print(f"\n[2/4] Downloading {len(NASA_OFFICIAL_QUERIES)} Official NASA Image Library Releases (QImage decode -> RGB & Lum FITS)...")
    used_nasa_ids: set = set()
    nasa_release_count = 0
    for spec in NASA_OFFICIAL_QUERIES:
        recs = fetch_single_nasa_release(spec, used_nasa_ids=used_nasa_ids, force=args.force)
        if recs:
            nasa_release_count += 1
            all_items.extend(recs)
            meta = recs[0]["nasa_metadata"]
            print(
                f"  [OK] nasa_rel  | {recs[0]['split']:5s} | {spec['slug']:34s} "
                f"| NASA_ID={meta['nasa_id']} | shape={recs[0]['shape']}"
            )
    print(f"  -> Saved {nasa_release_count} Official NASA Releases ({nasa_release_count * 2} FITS files: RGB + Luminance).")

    # ------------------------------------------------------------------------
    # Phase 4: Official ESA Gaia DR3 3-Band Sky Maps + Co-Registered Narrowband
    # ------------------------------------------------------------------------
    print(f"\n[3/4] Downloading {len(GAIA_BENCHMARK_FIELDS)} Official ESA Gaia DR3 3-Band + Co-Registered Benchmark Fields...")
    gaia_bundles: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(args.workers, 6)) as pool:
        fut_to_field = {
            pool.submit(fetch_gaia_dr3_field_bundle, fspec, args.force): fspec
            for fspec in GAIA_BENCHMARK_FIELDS
        }
        for fut in as_completed(fut_to_field):
            fspec = fut_to_field[fut]
            try:
                bundle, f_items = fut.result()
            except Exception as exc:
                print(f"  [ERR] Gaia DR3 bundle {fspec['field_id']}: {exc}")
                continue
            if bundle is not None and len(f_items) == 4:
                gaia_bundles.append(bundle)
                all_items.extend(f_items)
                print(
                    f"  [OK] gaia_dr3  | {bundle['split']:5s} | {bundle['field_id']:26s} "
                    f"| G+Rp+Bp + {bundle['coreg_survey']} (512x512)"
                )

    gaia_bundles.sort(key=lambda b: b["field_id"])
    all_items.sort(key=lambda x: (x["category"], x["split"], x["filename"]))

    # ------------------------------------------------------------------------
    # Phase 5: Strict Astropy Verification Across Every Saved FITS File
    # ------------------------------------------------------------------------
    print("\n[4/4] Running strict astropy.io.fits zero-NaN integrity audit across all FITS files...")
    manifest_paths = {Path(it["abs_path"]).resolve() for it in all_items}
    # Remove any orphan FITS not in manifest
    for sub in (HST_DIR, JWST_DIR, NASA_REL_DIR, GAIA_DIR):
        for p in sub.glob("*.fits"):
            if p.resolve() not in manifest_paths:
                p.unlink(missing_ok=True)

    verified_count = 0
    total_nan_pixels = 0
    total_inf_pixels = 0
    corrupt_files: List[str] = []

    for it in all_items:
        p = Path(it["abs_path"])
        try:
            with fits.open(p, memmap=False) as hdul:
                for hdu in hdul:
                    if hdu.data is None:
                        continue
                    arr = np.asarray(hdu.data)
                    n_nan = int(np.isnan(arr).sum())
                    n_inf = int(np.isinf(arr).sum())
                    total_nan_pixels += n_nan
                    total_inf_pixels += n_inf
                    if n_nan > 0 or n_inf > 0 or float(np.std(arr.astype(np.float64))) <= 1e-6:
                        corrupt_files.append(str(p))
            verified_count += 1
        except Exception as exc:
            corrupt_files.append(f"{p} ({exc})")

    if corrupt_files or total_nan_pixels > 0 or total_inf_pixels > 0:
        print(f"  [FATAL] Integrity check failed on: {corrupt_files}")
        return 1

    # Compute exact summary counts
    categories = ["hst_fits", "jwst_fits", "nasa_official_releases", "gaia_dr3_official"]
    cat_summary: Dict[str, Dict[str, int]] = {}
    for cat in categories:
        cat_items = [x for x in all_items if x["category"] == cat]
        cat_train = [x for x in cat_items if x["split"] == "train"]
        cat_test = [x for x in cat_items if x["split"] == "test"]
        cat_summary[cat] = {
            "total": len(cat_items),
            "train": len(cat_train),
            "test": len(cat_test),
        }

    total_files = len(all_items)
    total_train = sum(1 for x in all_items if x["split"] == "train")
    total_test = sum(1 for x in all_items if x["split"] == "test")

    gaia_train_bundles = sum(1 for b in gaia_bundles if b["split"] == "train")
    gaia_test_bundles = sum(1 for b in gaia_bundles if b["split"] == "test")

    manifest = {
        "dataset_name": "Official NASA (Hubble HST, James Webb JWST, NASA Archive) & Official ESA Gaia DR3 Benchmark Suite",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root_dir": str(OUT_ROOT),
        "split_policy": "Target-grouped leak-free split (~75% train, ~25% strictly held-out test with zero sky overlap)",
        "held_out_test_groups": sorted(HELD_OUT_TEST_GROUPS),
        "summary": {
            "total_fits_files": total_files,
            "train_fits_files": total_train,
            "test_fits_files": total_test,
            "train_fraction": round(total_train / max(total_files, 1), 4),
            "test_fraction": round(total_test / max(total_files, 1), 4),
            "by_category": cat_summary,
            "nasa_unique_releases": nasa_release_count,
            "gaia_dr3_benchmark_fields": {
                "total": len(gaia_bundles),
                "train": gaia_train_bundles,
                "test": gaia_test_bundles,
            },
            "verification": {
                "verified_fits_files": verified_count,
                "all_fits_open_cleanly": True,
                "total_nan_pixels": total_nan_pixels,
                "total_inf_pixels": total_inf_pixels,
            },
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "gaia_dr3_benchmark_bundles": gaia_bundles,
        "items": all_items,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("OFFICIAL NASA & ESA GAIA DR3 BENCHMARK SUITE COMPLETE")
    print("=" * 78)
    print(f"Total Valid FITS Files : {total_files} (Train: {total_train} [{total_train/max(total_files,1)*100:.1f}%] | Held-Out Test: {total_test} [{total_test/max(total_files,1)*100:.1f}%])")
    for cat in categories:
        cs = cat_summary[cat]
        print(f"  - {cat:24s}: {cs['total']:3d} FITS (train={cs['train']:3d}, test={cs['test']:3d})")
    print(f"  - NASA Unique Releases    : {nasa_release_count} official releases (RGB + Luminance FITS with NASA_ID/TITLE/CENTER)")
    print(f"  - Gaia DR3 3-Band Fields  : {len(gaia_bundles)} co-registered fields (train={gaia_train_bundles}, test={gaia_test_bundles})")
    print(f"  - Astropy Zero-NaN Audit  : {verified_count}/{total_files} FITS verified, {total_nan_pixels} NaNs, {total_inf_pixels} Infs")
    print(f"  - Manifest Written        : {MANIFEST_PATH}")
    print(f"  - Elapsed Time            : {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
