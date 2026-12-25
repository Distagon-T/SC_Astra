#!/usr/bin/env python3
r"""
Expanded Official NASA Space-Telescope FITS Downloader (Subagent R4).

Downloads 100+ additional verified 384x384 float32 TAN ICRS Official NASA Space-Telescope
FITS files via CDS hips2fits across three mission families:
  1. Official NASA GALEX Space Telescope Ultraviolet FITS
     (CDS/P/GALEXGR6_7/NUV & CDS/P/GALEXGR6_7/FUV, coverage >= 0.55, ~35+ files)
  2. Official NASA AllWISE Space Telescope Infrared Narrowband-Dust/Shock FITS
     (CDS/P/allWISE/W3 12um PAH & CDS/P/allWISE/W4 22um warm dust, coverage >= 0.55, ~40+ files)
  3. Additional Official NASA Hubble (CDS/P/HST/EPO, CDS/P/HST/I, CDS/P/HST/B, CDS/P/HST/Hbeta)
     & James Webb (CDS/P/JWST/EPO, CDS/P/JWST/OPEN) Galaxy, Cluster & Herbig-Haro FITS
     (coverage >= 0.40, ~30+ files)

Strict disk & integrity rules:
  - Zero writes to C:\ (TEMP/TMP/ASTROPY_CACHE_DIR pinned to E:\myAstraAddon\.tmp).
  - Parallel downloads via ThreadPoolExecutor(max_workers=8), timeout=20, NEVER solves CAPTCHAs.
  - Replaces isolated NaNs/border masks cleanly into NaN-free 384x384 float32 FITS.
  - Target-grouped leak-free split (~75% train, ~25% test) with verified zero sky overlap.
  - Exclusive output directory: E:\myAstraAddon\datasets\wide_scale\nasa_space_expanded\
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import math
import os
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce strict zero-C: cache/temp rule BEFORE importing numpy, scipy, requests, or astropy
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
from scipy import ndimage

OUT_DIR = ROOT_DIR / "datasets" / "wide_scale" / "nasa_space_expanded"
MANIFEST_PATH = OUT_DIR / "manifest_nasa_expanded.json"

HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
IMAGE_SIZE = 384
HTTP_TIMEOUT = 20
MAX_WORKERS = 8
USER_AGENT = "SC-Astro-Siril-Expanded-Official-NASA-Space-FITS/1.0 (Astropy; Scientific Research)"

# ============================================================================
# Strictly Held-Out Sky Target Groups (~25% of dataset, >3.8 deg from all train!)
# Aligned with canonical holdout regions (CygnusLoop_Veil, IC434_OrionB) plus
# isolated galaxy/nebula holdouts so train vs test has 0.000% sky overlap.
# ============================================================================
HELD_OUT_TEST_GROUPS = {
    "CygnusLoop_Veil",          # NGC 6960, NGC 6979, NGC 6992 Veil SNR (~312.7, +31.3)
    "M81_M82_Group",            # M81 Bode's & M82 Cigar Starburst (~148.9, +69.4)
    "M83_SouthernPinwheel",     # M83 Southern Pinwheel (~204.25, -29.87)
    "NGC4038_Antennae",         # NGC 4038/4039 Antennae Galaxies (~180.47, -18.88)
    "HH46_47_Vela",             # Herbig-Haro HH 46/47 Jet (~126.43, -51.01)
    "IC434_OrionB",             # HH 24 & NGC 2024 Orion B Belt (~86.0, -1.0)
    "IC443_MonkeyHead_Gem",     # IC 443 Jellyfish & NGC 2174 Monkey Head (~93.3, +21.5)
    "NGC6334_6357_Scorpius",    # NGC 6334 Cat's Paw & NGC 6357 Lobster (~260.5, -35.0)
    "NGC2359_ThorsHelmet",      # NGC 2359 Thor's Helmet (~109.63, -13.23)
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
        "\u00b5": "u",
        "\u03bc": "u",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = " ".join(s.split())
    s = "".join(ch for ch in s if 32 <= ord(ch) <= 126)
    return s[:max_len]


def is_captcha_or_html_block(resp: requests.Response) -> bool:
    """Detect anti-bot/CAPTCHA or HTML error responses; NEVER attempt to solve or bypass."""
    ct = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ct:
        return True
    head_bytes = resp.content[:512].lower()
    if b"<html" in head_bytes or b"captcha" in head_bytes or b"turnstile" in head_bytes:
        return True
    return False


def http_get_fits_bytes(
    params: Dict[str, Any],
    timeout: int = HTTP_TIMEOUT,
    retries: int = 1,
) -> Optional[bytes]:
    """Thread-safe GET to hips2fits returning raw FITS bytes or None on error/block."""
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(retries + 1):
        try:
            resp = requests.get(HIPS2FITS_URL, params=params, headers=headers, timeout=timeout)
            if is_captcha_or_html_block(resp):
                return None
            if resp.status_code == 200 and len(resp.content) >= 2880:
                return resp.content
            if resp.status_code in (400, 403, 404, 422):
                return None
        except requests.RequestException:
            pass
        if attempt < retries:
            time.sleep(0.75 * (attempt + 1))
    return None


WCS_2D_KEYS = (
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


def copy_2d_wcs_cards(src_hdr: fits.Header, dst_hdr: fits.Header) -> None:
    """Copy strictly 2D celestial TAN ICRS WCS keywords onto a (384, 384) PrimaryHDU."""
    dst_hdr["WCSAXES"] = 2
    for key in WCS_2D_KEYS:
        if key in src_hdr:
            val = src_hdr[key]
            if isinstance(val, str):
                val = sanitize_ascii(val)
            try:
                dst_hdr[key] = val
            except Exception:
                pass


def smooth_fill_nonfinite_2d(raw: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Replace isolated NaNs / non-detector border pixels cleanly via EDT nearest-pixel
    + smooth sky-background taper while preserving 100% of finite detector pixels verbatim.
    """
    arr = np.asarray(raw, dtype=np.float32)
    if bool(valid_mask.all()):
        return np.ascontiguousarray(arr, dtype=np.float32)

    valid_vals = arr[valid_mask]
    sky_bg = float(np.percentile(valid_vals, 10.0))
    safe_arr = np.where(valid_mask, arr, sky_bg).astype(np.float32)
    dist, idx = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    nearest_vals = safe_arr[tuple(idx)]
    alpha = np.clip(dist / 10.0, 0.0, 1.0).astype(np.float32)
    filled = (1.0 - alpha) * nearest_vals + alpha * sky_bg
    out = np.where(valid_mask, arr, filled).astype(np.float32)
    out = np.nan_to_num(out, nan=sky_bg, posinf=sky_bg, neginf=sky_bg).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def verify_saved_fits_2d(path: Path) -> Tuple[bool, Optional[Tuple[int, ...]], str]:
    """Verify saved FITS on disk with astropy.io.fits: shape (384, 384), float32, 0 NaN/Inf, std > 1e-6."""
    if not path.exists() or path.stat().st_size < 2880:
        return False, None, "missing_or_too_small"
    try:
        with fits.open(path, memmap=False) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                return False, None, "empty_primary_hdu"
            arr = np.asarray(hdul[0].data)
            if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
                return False, tuple(arr.shape), f"unexpected_shape_{arr.shape}"
            if arr.dtype.kind != "f" or arr.dtype.itemsize != 4:
                return False, tuple(arr.shape), f"unexpected_dtype_{arr.dtype}"
            if int(np.isnan(arr).sum()) != 0 or int(np.isinf(arr).sum()) != 0:
                return False, tuple(arr.shape), "nan_or_inf_present"
            if float(np.std(arr.astype(np.float64))) <= 1e-6:
                return False, tuple(arr.shape), "zero_variance"
            hdr = hdul[0].header
            if "TAN" not in str(hdr.get("CTYPE1", "")) or "TAN" not in str(hdr.get("CTYPE2", "")):
                return False, tuple(arr.shape), "missing_tan_wcs"
            return True, (IMAGE_SIZE, IMAGE_SIZE), "ok"
    except Exception as exc:
        return False, None, f"fits_open_error:{exc}"


def angular_separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Exact great-circle angular separation in degrees on the celestial sphere."""
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sin_dlat = math.sin((d2 - d1) * 0.5)
    sin_dlon = math.sin((r2 - r1) * 0.5)
    a = sin_dlat * sin_dlat + math.cos(d1) * math.cos(d2) * sin_dlon * sin_dlon
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


# ============================================================================
# 1. Official NASA GALEX Space Telescope Ultraviolet Targets (~38-44 FITS)
#    Surveys: CDS/P/GALEXGR6_7/NUV & CDS/P/GALEXGR6_7/FUV (min_cov >= 0.55)
# ============================================================================
GALEX_TARGETS: List[Dict[str, Any]] = [
    {"stem": "M31_Andromeda_UVRing", "field_group": "M31_Andromeda", "object": "M31 Andromeda Star-Forming UV Ring", "ra": 10.6847, "dec": 41.2687, "fov": 0.70, "bands": ["NUV", "FUV"]},
    {"stem": "M33_Triangulum_Spiral", "field_group": "M33_Triangulum", "object": "M33 Triangulum OB Spiral Arms", "ra": 23.4621, "dec": 30.6599, "fov": 0.65, "bands": ["NUV", "FUV"]},
    {"stem": "M51_Whirlpool_Galaxy", "field_group": "M51_Whirlpool", "object": "M51 Whirlpool Grand-Design UV Spiral", "ra": 202.4696, "dec": 47.1952, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "M63_Sunflower_Galaxy", "field_group": "M63_Sunflower", "object": "M63 Sunflower Flocculent UV Disk", "ra": 198.9555, "dec": 42.0293, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "M74_Phantom_Galaxy", "field_group": "M74_Phantom", "object": "M74 Phantom Spiral OB Knots", "ra": 24.1740, "dec": 15.7836, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "M81_Bodes_Galaxy", "field_group": "M81_M82_Group", "object": "M81 Bode's Spiral Outer UV Arms", "ra": 148.8882, "dec": 69.0653, "fov": 0.55, "bands": ["NUV", "FUV"]},
    {"stem": "M82_Cigar_Starburst", "field_group": "M81_M82_Group", "object": "M82 Cigar Starburst Superwind Plume", "ra": 148.9685, "dec": 69.6797, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "M83_Southern_Pinwheel", "field_group": "M83_SouthernPinwheel", "object": "M83 Southern Pinwheel UV Extended Disk", "ra": 204.2538, "dec": -29.8658, "fov": 0.45, "bands": ["NUV", "FUV"]},
    {"stem": "M94_Starburst_Ring", "field_group": "M94_StarburstRing", "object": "M94 Starburst Nuclear & Outer UV Ring", "ra": 192.7215, "dec": 41.1202, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "M101_Pinwheel_Galaxy", "field_group": "M101_Pinwheel", "object": "M101 Pinwheel Giant UV HII Complexes", "ra": 210.8024, "dec": 54.3488, "fov": 0.52, "bands": ["NUV", "FUV"]},
    {"stem": "M106_Spiral_Galaxy", "field_group": "M106_Spiral", "object": "M106 Anomalous UV Spiral Arms", "ra": 184.7401, "dec": 47.3037, "fov": 0.45, "bands": ["NUV", "FUV"]},
    {"stem": "NGC253_Sculptor_Galaxy", "field_group": "NGC253_Sculptor", "object": "NGC 253 Sculptor Starburst Disk", "ra": 11.8880, "dec": -25.2882, "fov": 0.55, "bands": ["NUV", "FUV"]},
    {"stem": "NGC300_Sculptor_Spiral", "field_group": "NGC300_Spiral", "object": "NGC 300 OB Associations & UV Spiral", "ra": 13.7228, "dec": -37.6844, "fov": 0.50, "bands": ["NUV", "FUV"]},
    {"stem": "NGC1365_Great_Barred", "field_group": "NGC1365_Fornax", "object": "NGC 1365 Great Barred Spiral UV Arms", "ra": 53.4015, "dec": -36.1407, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "NGC2403_Camelopardalis", "field_group": "NGC2403_Spiral", "object": "NGC 2403 Star-Forming UV Spiral", "ra": 114.2142, "dec": 65.6026, "fov": 0.45, "bands": ["NUV", "FUV"]},
    {"stem": "NGC6960_Western_Veil", "field_group": "CygnusLoop_Veil", "object": "NGC 6960 Western Veil UV Shock Filaments", "ra": 311.4250, "dec": 30.7160, "fov": 0.65, "bands": ["NUV", "FUV"]},
    {"stem": "NGC6992_Eastern_Veil", "field_group": "CygnusLoop_Veil", "object": "NGC 6992 Eastern Veil UV Supernova Arc", "ra": 314.0500, "dec": 31.7200, "fov": 0.65, "bands": ["NUV", "FUV"]},
    {"stem": "NGC6979_Pickering_Triangle", "field_group": "CygnusLoop_Veil", "object": "NGC 6979 Pickering's Triangle UV Shocks", "ra": 312.7600, "dec": 31.3500, "fov": 0.60, "bands": ["NUV", "FUV"]},
    {"stem": "NGC7293_Helix_Nebula", "field_group": "NGC7293_Helix", "object": "NGC 7293 Helix Planetary Nebula UV Halo", "ra": 337.4106, "dec": -20.8371, "fov": 0.55, "bands": ["NUV", "FUV"]},
    {"stem": "M27_Dumbbell_Nebula", "field_group": "M27_Dumbbell", "object": "M27 Dumbbell Planetary Nebula UV Shell", "ra": 299.9015, "dec": 22.7212, "fov": 0.40, "bands": ["NUV", "FUV"]},
    {"stem": "NGC2237_Rosette_OB", "field_group": "NGC2237_Rosette", "object": "NGC 2237 Rosette Nebula OB Association", "ra": 97.9800, "dec": 4.9500, "fov": 0.70, "bands": ["NUV", "FUV"]},
    {"stem": "IC1805_Heart_OB", "field_group": "IC1805_Heart", "object": "IC 1805 Heart Nebula Melotte 15 UV", "ra": 38.1750, "dec": 61.4570, "fov": 0.70, "bands": ["NUV", "FUV"]},
    {"stem": "IC1396_Elephants_Trunk_OB", "field_group": "IC1396_ElephantsTrunk", "object": "IC 1396 Elephant's Trunk OB Cluster UV", "ra": 324.2500, "dec": 57.4900, "fov": 0.70, "bands": ["NUV", "FUV"]},
    {"stem": "NGC1566_Spanish_Dancer", "field_group": "NGC1566_SpanishDancer", "object": "NGC 1566 Spanish Dancer Grand-Design UV", "ra": 65.0017, "dec": -54.9378, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "NGC2903_Leo_Spiral", "field_group": "NGC2903_Spiral", "object": "NGC 2903 Barred Starburst Spiral UV", "ra": 143.0421, "dec": 21.5008, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "NGC7793_Sculptor_Flocculent", "field_group": "NGC7793_Sculptor", "object": "NGC 7793 Flocculent Star-Forming UV Disk", "ra": 359.4576, "dec": -32.5910, "fov": 0.38, "bands": ["NUV", "FUV"]},
    {"stem": "M104_Sombrero_UV", "field_group": "M104_Sombrero", "object": "M104 Sombrero Galaxy UV Ring & Halo", "ra": 189.9976, "dec": -11.6231, "fov": 0.38, "bands": ["NUV"]},
]

# ============================================================================
# 2. Official NASA AllWISE Space Telescope Infrared Dust/Shock Targets (~46 FITS)
#    Surveys: CDS/P/allWISE/W3 (12um PAH) & CDS/P/allWISE/W4 (22um warm dust)
# ============================================================================
WISE_TARGETS: List[Dict[str, Any]] = [
    {"stem": "IC1848_Soul_Nebula", "field_group": "IC1848_Soul", "object": "IC 1848 Soul Nebula PAH Pillars", "ra": 42.8000, "dec": 60.4300, "fov": 0.70, "bands": ["W3", "W4"]},
    {"stem": "NGC281_Pacman_Nebula", "field_group": "NGC281_Pacman", "object": "NGC 281 Pacman Nebula Warm Dust Cavity", "ra": 13.2200, "dec": 56.6100, "fov": 0.55, "bands": ["W3", "W4"]},
    {"stem": "NGC7822_Cepheus_Pillars", "field_group": "NGC7822_Cepheus", "object": "NGC 7822 Cepheus Ionization Fronts", "ra": 0.9000, "dec": 67.1500, "fov": 0.65, "bands": ["W3"]},
    {"stem": "NGC7380_Wizard_Nebula", "field_group": "NGC7380_Wizard", "object": "NGC 7380 Wizard Nebula Dust Ridges", "ra": 341.7500, "dec": 58.1300, "fov": 0.50, "bands": ["W3"]},
    {"stem": "IC443_Jellyfish_SNR", "field_group": "IC443_MonkeyHead_Gem", "object": "IC 443 Jellyfish SNR Molecular Shock", "ra": 94.2500, "dec": 22.5800, "fov": 0.60, "bands": ["W3", "W4"]},
    {"stem": "NGC2174_Monkey_Head", "field_group": "IC443_MonkeyHead_Gem", "object": "NGC 2174 Monkey Head HII Dust Shell", "ra": 92.4200, "dec": 20.5000, "fov": 0.55, "bands": ["W3"]},
    {"stem": "IC410_Tadpoles_Nebula", "field_group": "IC410_Tadpoles", "object": "IC 410 Tadpoles Cometary Dust Globules", "ra": 80.6700, "dec": 33.4700, "fov": 0.50, "bands": ["W3"]},
    {"stem": "Sh2_132_Lion_Nebula", "field_group": "Sh2_132_Lion", "object": "Sh2-132 Lion Wolf-Rayet Dust Arcs", "ra": 334.7800, "dec": 56.0800, "fov": 0.60, "bands": ["W3"]},
    {"stem": "Sh2_157_Lobster_Claw", "field_group": "Sh2_157_Claw", "object": "Sh2-157 Lobster Claw Dust Ring", "ra": 349.0300, "dec": 60.0300, "fov": 0.55, "bands": ["W3"]},
    {"stem": "IC5070_Pelican_Nebula", "field_group": "IC5070_Pelican", "object": "IC 5070 Pelican Ionization Front PAH", "ra": 312.7500, "dec": 44.3500, "fov": 0.60, "bands": ["W3"]},
    {"stem": "IC1318_Sadr_East", "field_group": "IC1318_Sadr", "object": "IC 1318 Sadr Gamma Cygni Dust Filaments", "ra": 306.8000, "dec": 40.4000, "fov": 0.65, "bands": ["W3"]},
    {"stem": "M17_Swan_Omega", "field_group": "M17_Omega", "object": "M17 Swan / Omega Warm Photodissociation Bar", "ra": 275.1960, "dec": -16.1720, "fov": 0.50, "bands": ["W3", "W4"]},
    {"stem": "M8_Lagoon_Nebula", "field_group": "M8_Lagoon", "object": "M8 Lagoon Nebula IR Dust Envelope", "ra": 270.9040, "dec": -24.3780, "fov": 0.55, "bands": ["W3"]},
    {"stem": "M20_Trifid_Nebula", "field_group": "M20_Trifid", "object": "M20 Trifid Warm Protostellar Core", "ra": 270.6000, "dec": -23.0300, "fov": 0.45, "bands": ["W3", "W4"]},
    {"stem": "NGC3372_Carina_Complex", "field_group": "NGC3372_Carina", "object": "NGC 3372 Carina Nebula PAH Pillars", "ra": 161.1060, "dec": -59.6870, "fov": 0.70, "bands": ["W3", "W4"]},
    {"stem": "NGC3576_Statue_Liberty", "field_group": "NGC3576_3603_CarinaEast", "object": "NGC 3576 Statue of Liberty IR Loops", "ra": 167.9800, "dec": -61.3100, "fov": 0.45, "bands": ["W3"]},
    {"stem": "NGC6334_Cats_Paw", "field_group": "NGC6334_6357_Scorpius", "object": "NGC 6334 Cat's Paw Star-Forming Bubbles", "ra": 259.9500, "dec": -35.9600, "fov": 0.55, "bands": ["W3", "W4"]},
    {"stem": "NGC6357_Lobster_Nebula", "field_group": "NGC6334_6357_Scorpius", "object": "NGC 6357 Lobster Pismis 24 Dust Cavity", "ra": 261.1800, "dec": -34.2000, "fov": 0.55, "bands": ["W3", "W4"]},
    {"stem": "NGC6188_Fighting_Dragons", "field_group": "NGC6188_Ara", "object": "NGC 6188 Fighting Dragons of Ara Rims", "ra": 250.1000, "dec": -48.7800, "fov": 0.60, "bands": ["W3"]},
    {"stem": "IC2177_Seagull_Nebula", "field_group": "IC2177_Seagull", "object": "IC 2177 Seagull Bow-Shock Dust Wings", "ra": 106.3000, "dec": -10.4500, "fov": 0.65, "bands": ["W3"]},
    {"stem": "NGC2359_Thors_Helmet", "field_group": "NGC2359_ThorsHelmet", "object": "NGC 2359 Thor's Helmet WR Warm Dust Shell", "ra": 109.6300, "dec": -13.2300, "fov": 0.42, "bands": ["W3", "W4"]},
    {"stem": "Sh2_308_Dolphin_Bubble", "field_group": "Sh2_308_Dolphin", "object": "Sh2-308 Wolf-Rayet Wind-Blown Bubble", "ra": 103.5500, "dec": -23.9300, "fov": 0.65, "bands": ["W3"]},
    {"stem": "M31_Andromeda_DustRing", "field_group": "M31_Andromeda", "object": "M31 Andromeda 12um PAH Spiral Ring", "ra": 10.6847, "dec": 41.2687, "fov": 0.70, "bands": ["W3"]},
    {"stem": "M33_Triangulum_Dust", "field_group": "M33_Triangulum", "object": "M33 Triangulum Warm HII Dust Knots", "ra": 23.4621, "dec": 30.6599, "fov": 0.60, "bands": ["W3"]},
    {"stem": "M81_Bodes_PAH", "field_group": "M81_M82_Group", "object": "M81 Bode's Galaxy Spiral PAH Lanes", "ra": 148.8882, "dec": 69.0653, "fov": 0.50, "bands": ["W3"]},
    {"stem": "M82_Cigar_Superwind", "field_group": "M81_M82_Group", "object": "M82 Cigar Galaxy Bipolar PAH Superwind", "ra": 148.9685, "dec": 69.6797, "fov": 0.40, "bands": ["W3", "W4"]},
    {"stem": "M83_Southern_Pinwheel_IR", "field_group": "M83_SouthernPinwheel", "object": "M83 Southern Pinwheel Warm Starburst Arms", "ra": 204.2538, "dec": -29.8658, "fov": 0.42, "bands": ["W3", "W4"]},
    {"stem": "NGC253_Sculptor_IR", "field_group": "NGC253_Sculptor", "object": "NGC 253 Sculptor Nuclear Starburst Outflow", "ra": 11.8880, "dec": -25.2882, "fov": 0.50, "bands": ["W3"]},
    {"stem": "NGC1499_California_Nebula", "field_group": "NGC1499_California", "object": "NGC 1499 California Nebula PAH Filaments", "ra": 60.2000, "dec": 36.4200, "fov": 0.70, "bands": ["W3"]},
    {"stem": "IC405_Flaming_Star", "field_group": "IC405_FlamingStar", "object": "IC 405 Flaming Star AE Aurigae Bow Shock", "ra": 79.0700, "dec": 34.3500, "fov": 0.55, "bands": ["W3", "W4"]},
    {"stem": "Sh2_155_Cave_Nebula", "field_group": "Sh2_155_Cave", "object": "Sh2-155 Cave Nebula Bright Rim PAH", "ra": 344.2000, "dec": 62.6200, "fov": 0.50, "bands": ["W3"]},
    {"stem": "Sh2_101_Tulip_Nebula", "field_group": "Sh2_101_Tulip", "object": "Sh2-101 Tulip Nebula Cygnus X-1 Region", "ra": 300.0500, "dec": 35.3200, "fov": 0.45, "bands": ["W3"]},
    {"stem": "IC4628_Prawn_Nebula", "field_group": "IC4628_Prawn", "object": "IC 4628 Prawn Nebula Scorpius HII Cavities", "ra": 254.2500, "dec": -40.5000, "fov": 0.60, "bands": ["W3"]},
    {"stem": "IC2944_Running_Chicken", "field_group": "IC2944_RunningChicken", "object": "IC 2944 Running Chicken Thackeray Globules", "ra": 174.1500, "dec": -63.0200, "fov": 0.60, "bands": ["W3"]},
    {"stem": "RCW38_Vela_Starburst", "field_group": "RCW38_Vela", "object": "RCW 38 Embedded Vela Cluster Dust Ring", "ra": 134.7700, "dec": -47.5100, "fov": 0.45, "bands": ["W3", "W4"]},
    {"stem": "W40_Serpens_Bubble", "field_group": "W40_Serpens", "object": "W40 Serpens Bipolar HII PAH Hourglass", "ra": 277.8600, "dec": -2.0900, "fov": 0.45, "bands": ["W3"]},
    {"stem": "Rho_Ophiuchi_Cloud", "field_group": "Rho_Ophiuchi", "object": "Rho Ophiuchi Photodissociation Filaments", "ra": 246.7900, "dec": -24.5500, "fov": 0.65, "bands": ["W3"]},
    {"stem": "NGC2024_Flame_Nebula", "field_group": "IC434_OrionB", "object": "NGC 2024 Flame Nebula Dust Lane & PAH", "ra": 85.4300, "dec": -1.8500, "fov": 0.45, "bands": ["W3"]},
    {"stem": "NGC6992_Veil_IR", "field_group": "CygnusLoop_Veil", "object": "NGC 6992 Eastern Veil Swept Warm Dust", "ra": 314.0500, "dec": 31.7200, "fov": 0.60, "bands": ["W3"]},
]

# ============================================================================
# 3. Additional Official NASA Hubble (HST) & James Webb (JWST) Targets (~45+ FITS)
#    Surveys: CDS/P/HST/EPO, CDS/P/HST/I, CDS/P/HST/B, CDS/P/HST/Hbeta,
#             CDS/P/JWST/EPO, CDS/P/JWST/OPEN (min_cov >= 0.40)
# ============================================================================
HST_JWST_TARGETS: List[Dict[str, Any]] = [
    {
        "stem": "NGC4038_Antennae",
        "field_group": "NGC4038_Antennae",
        "object": "NGC 4038/4039 Antennae Colliding Starburst Galaxies",
        "ra": 180.471,
        "dec": -18.877,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
            ("HST", "Hbeta", "CDS/P/HST/Hbeta"),
        ],
    },
    {
        "stem": "M82_Cigar_Starburst",
        "field_group": "M81_M82_Group",
        "object": "M82 Cigar Starburst Superwind Filaments",
        "ra": 148.968,
        "dec": 69.680,
        "fov": 0.100,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "M104_Sombrero",
        "field_group": "M104_Sombrero",
        "object": "M104 Sombrero Galaxy Equatorial Dust Ring",
        "ra": 189.998,
        "dec": -11.623,
        "fov": 0.090,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "B", "CDS/P/HST/B"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "M101_Pinwheel",
        "field_group": "M101_Pinwheel",
        "object": "M101 Pinwheel Spiral Core & HII Knots",
        "ra": 210.802,
        "dec": 54.349,
        "fov": 0.150,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "NGC1300_Barred_Spiral",
        "field_group": "NGC1300_Barred",
        "object": "NGC 1300 Grand-Design Barred Spiral",
        "ra": 49.921,
        "dec": -19.411,
        "fov": 0.080,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "M64_Black_Eye",
        "field_group": "M64_BlackEye",
        "object": "M64 Black Eye Counter-Rotating Dust Band",
        "ra": 194.182,
        "dec": 21.683,
        "fov": 0.040,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "M66_Leo_Triplet",
        "field_group": "M66_Leo",
        "object": "M66 Asymmetric Spiral Dust Lanes",
        "ra": 170.063,
        "dec": 12.991,
        "fov": 0.080,
        "surveys": [
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "NGC5139_Omega_Centauri",
        "field_group": "NGC5139_OmegaCen",
        "object": "NGC 5139 Omega Centauri Dense Globular Core",
        "ra": 201.697,
        "dec": -47.480,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "NGC104_47_Tucanae",
        "field_group": "NGC104_47Tuc",
        "object": "NGC 104 47 Tucanae Globular Cluster Core",
        "ra": 6.024,
        "dec": -72.081,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "NGC3603_Starburst_Cluster",
        "field_group": "NGC3576_3603_CarinaEast",
        "object": "NGC 3603 Young Super Star Cluster & Bok Pillars",
        "ra": 168.778,
        "dec": -61.261,
        "fov": 0.050,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "NGC602_SMC_Cluster",
        "field_group": "NGC602_SMC",
        "object": "NGC 602 Small Magellanic Cloud Star-Forming Rim",
        "ra": 22.360,
        "dec": -73.555,
        "fov": 0.045,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "Westerlund2_Cluster",
        "field_group": "Westerlund2",
        "object": "Westerlund 2 Gum 29 Starburst Cluster Pillars",
        "ra": 155.992,
        "dec": -57.764,
        "fov": 0.050,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "Arp273_Rose_Galaxies",
        "field_group": "Arp273_Rose",
        "object": "Arp 273 Interacting Rose Spiral Galaxies",
        "ra": 35.378,
        "dec": 39.376,
        "fov": 0.040,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
        ],
    },
    {
        "stem": "NGC1275_Perseus_A",
        "field_group": "NGC1275_PerseusA",
        "object": "NGC 1275 Perseus A Magnetic H-alpha/Optical Filaments",
        "ra": 49.951,
        "dec": 41.512,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
            ("HST", "B", "CDS/P/HST/B"),
        ],
    },
    {
        "stem": "M74_Phantom_JWST_HST",
        "field_group": "M74_Phantom",
        "object": "M74 / NGC 628 Phantom Spiral Dust Cavities",
        "ra": 24.174,
        "dec": 15.783,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "NGC1365_Fornax_Core",
        "field_group": "NGC1365_Fornax",
        "object": "NGC 1365 Great Barred Spiral Starburst Ring",
        "ra": 53.402,
        "dec": -36.141,
        "fov": 0.070,
        "surveys": [
            ("HST", "I", "CDS/P/HST/I"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "M83_Southern_Pinwheel_Core",
        "field_group": "M83_SouthernPinwheel",
        "object": "M83 Southern Pinwheel Nuclear Starburst & Hbeta",
        "ra": 204.254,
        "dec": -29.866,
        "fov": 0.090,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "Hbeta", "CDS/P/HST/Hbeta"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "NGC346_SMC_Starburst",
        "field_group": "NGC346_SMC",
        "object": "NGC 346 SMC Protostellar Ribbons & Cluster",
        "ra": 14.772,
        "dec": -72.176,
        "fov": 0.050,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "NGC1566_Spanish_Dancer_Core",
        "field_group": "NGC1566_SpanishDancer",
        "object": "NGC 1566 Spanish Dancer Seyfert Spiral Core",
        "ra": 65.002,
        "dec": -54.938,
        "fov": 0.060,
        "surveys": [
            ("HST", "I", "CDS/P/HST/I"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "NGC7496_Barred_Spiral",
        "field_group": "NGC7496_Spiral",
        "object": "NGC 7496 Barred Spiral Feedback Cavities",
        "ra": 347.447,
        "dec": -43.428,
        "fov": 0.050,
        "surveys": [
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "NGC604_M33_HII",
        "field_group": "M33_Triangulum",
        "object": "NGC 604 Giant HII Star-Forming Region in M33",
        "ra": 23.648,
        "dec": 30.785,
        "fov": 0.040,
        "surveys": [
            ("HST", "Hbeta", "CDS/P/HST/Hbeta"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "HH24_Protostellar_Jet",
        "field_group": "IC434_OrionB",
        "object": "Herbig-Haro HH 24 Bipolar Protostellar Lightsaber Jet",
        "ra": 86.536,
        "dec": -0.177,
        "fov": 0.030,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("HST", "I", "CDS/P/HST/I"),
        ],
    },
    {
        "stem": "HH46_47_Vela_Jet",
        "field_group": "HH46_47_Vela",
        "object": "Herbig-Haro HH 46/47 Bok Globule & Bipolar Jet",
        "ra": 126.432,
        "dec": -51.010,
        "fov": 0.035,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "HH211_Perseus_Outflow",
        "field_group": "HH211_Perseus",
        "object": "Herbig-Haro HH 211 Supersonic Molecular Shock",
        "ra": 52.266,
        "dec": 31.268,
        "fov": 0.035,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "Orion_HH_Hbeta_Core",
        "field_group": "M42_Orion",
        "object": "Orion Nebula Herbig-Haro Shocks & Proplyds H-beta",
        "ra": 83.820,
        "dec": -5.390,
        "fov": 0.070,
        "surveys": [
            ("HST", "Hbeta", "CDS/P/HST/Hbeta"),
        ],
    },
    {
        "stem": "Abell2744_Pandora_Cluster",
        "field_group": "Abell2744_Pandora",
        "object": "Abell 2744 Pandora's Lensing Galaxy Cluster",
        "ra": 3.586,
        "dec": -30.400,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "GOODSS_HUDF_DeepField",
        "field_group": "GOODSS_HUDF",
        "object": "Hubble & Webb Ultra Deep Field GOODS-South",
        "ra": 53.162,
        "dec": -27.791,
        "fov": 0.060,
        "surveys": [
            ("HST", "EPO", "CDS/P/HST/EPO"),
            ("JWST", "EPO", "CDS/P/JWST/EPO"),
        ],
    },
    {
        "stem": "LMC_StarCluster_SE",
        "field_group": "LMC_StarForming",
        "object": "Large Magellanic Cloud Resolved Star Cluster SE JWST OPEN",
        "ra": 80.045,
        "dec": -69.625,
        "fov": 0.035,
        "surveys": [
            ("JWST", "OPEN", "CDS/P/JWST/OPEN"),
        ],
    },
    {
        "stem": "LMC_StarCluster_NW",
        "field_group": "LMC_StarForming",
        "object": "Large Magellanic Cloud Resolved Star Cluster NW JWST OPEN",
        "ra": 79.965,
        "dec": -69.595,
        "fov": 0.035,
        "surveys": [
            ("JWST", "OPEN", "CDS/P/JWST/OPEN"),
        ],
    },
]


def download_and_save_nasa_cutout(
    job: Dict[str, Any],
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Download a single 384x384 TAN ICRS FITS cutout from CDS hips2fits, verify finite
    detector coverage >= min_cov and nanstd > 1e-6, replace isolated NaNs cleanly,
    and write + re-verify a NaN-free (384, 384) float32 FITS file.
    """
    dest_path: Path = job["dest_path"]
    category: str = job["category"]
    mission: str = job["mission"]
    stem_id: str = job["stem_id"]
    field_group: str = job["field_group"]
    obj_name: str = job["object"]
    band_label: str = job["band_label"]
    hips_id: str = job["hips_id"]
    ra: float = float(job["ra"])
    dec: float = float(job["dec"])
    fov: float = float(job["fov"])
    min_cov: float = float(job["min_cov"])
    split = get_split_for_group(field_group)

    if not force and dest_path.exists():
        ok, shape, _ = verify_saved_fits_2d(dest_path)
        if ok and shape == (IMAGE_SIZE, IMAGE_SIZE):
            with fits.open(dest_path, mode="update", memmap=False) as hdul:
                arr = np.asarray(hdul[0].data, dtype=np.float32)
                hdr = hdul[0].header
                if hdr.get("SPLIT") != split:
                    hdr["SPLIT"] = split
                    hdul.flush()
                valid_cov = float(hdr.get("VALIDCOV", 1.0))
                raw_std = float(hdr.get("RAW_STD", float(np.std(arr))))
                nans_repl = int(hdr.get("NAN_REPL", 0))
            if valid_cov >= min_cov and raw_std > 1e-6:
                return {
                    "id": stem_id,
                    "category": category,
                    "mission": mission,
                    "split": split,
                    "field_group": field_group,
                    "object": obj_name,
                    "filename": dest_path.name,
                    "rel_path": dest_path.name,
                    "abs_path": str(dest_path),
                    "telescope_or_survey": f"NASA_{mission}",
                    "band_or_modality": band_label,
                    "hips_id": hips_id,
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "fov_deg": fov,
                    "shape": [IMAGE_SIZE, IMAGE_SIZE],
                    "dtype": "float32",
                    "projection": "TAN",
                    "coordsys": "ICRS",
                    "valid_pixel_coverage": round(valid_cov, 4),
                    "nans_replaced": nans_repl,
                    "raw_nanstd": float(f"{raw_std:.6g}"),
                    "min": round(float(np.min(arr)), 6),
                    "max": round(float(np.max(arr)), 6),
                    "mean": round(float(np.mean(arr)), 6),
                    "std": round(float(np.std(arr)), 6),
                }

    params = {
        "hips": hips_id,
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
        "projection": "TAN",
        "coordsys": "icrs",
        "ra": ra,
        "dec": dec,
        "fov": fov,
        "format": "fits",
    }
    raw_bytes = http_get_fits_bytes(params=params, timeout=HTTP_TIMEOUT, retries=1)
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

    # Case A: 3-channel or 4-channel uint8 color HiPS (e.g., CDS/P/HST/EPO, CDS/P/JWST/EPO)
    # Convert to uniform 2D (384, 384) float32 science luminance with clean border fill
    if raw_data.ndim == 3 and raw_data.dtype == np.uint8 and raw_data.shape[0] in (3, 4):
        if raw_data.shape[1] != IMAGE_SIZE or raw_data.shape[2] != IMAGE_SIZE:
            return None
        if raw_data.shape[0] == 4:
            valid_mask = (raw_data[3] > 0) & (raw_data[:3].sum(axis=0) > 0)
        else:
            valid_mask = raw_data[:3].sum(axis=0) > 0
        valid_cov = float(valid_mask.mean())
        if valid_cov < min_cov:
            return None
        lum = (
            0.2126 * raw_data[0].astype(np.float32)
            + 0.7152 * raw_data[1].astype(np.float32)
            + 0.0722 * raw_data[2].astype(np.float32)
        ) / 255.0
        plane = np.where(valid_mask, lum, np.nan).astype(np.float32)
        raw_std = float(np.nanstd(plane))
        if not np.isfinite(raw_std) or raw_std <= 1e-6:
            return None
        nans_repl = int((~valid_mask).sum())
        clean_data = smooth_fill_nonfinite_2d(plane, valid_mask)
        clean_data = np.clip(clean_data, 0.0, 1.0).astype(np.float32)
    # Case B: 2D physical science FITS (GALEX NUV/FUV, AllWISE W3/W4, HST I/B/Hbeta, JWST OPEN)
    else:
        plane = np.asarray(raw_data, dtype=np.float32)
        while plane.ndim > 2:
            plane = plane[0]
        if plane.shape != (IMAGE_SIZE, IMAGE_SIZE):
            return None
        valid_mask = np.isfinite(plane)
        valid_cov = float(valid_mask.mean())
        if valid_cov < min_cov:
            return None
        raw_std = float(np.nanstd(plane))
        if not np.isfinite(raw_std) or raw_std <= 1e-6:
            return None
        nans_repl = int((~valid_mask).sum())
        clean_data = smooth_fill_nonfinite_2d(plane, valid_mask)

    if float(np.std(clean_data.astype(np.float64))) <= 1e-6:
        return None

    hdu = fits.PrimaryHDU(data=np.ascontiguousarray(clean_data, dtype=np.float32))
    copy_2d_wcs_cards(src_hdr, hdu.header)
    hdu.header["TELESCOP"] = sanitize_ascii(f"NASA {mission}", 40)
    hdu.header["MISSION"] = sanitize_ascii(mission, 24)
    hdu.header["CATEGORY"] = sanitize_ascii(category, 32)
    hdu.header["OBJECT"] = sanitize_ascii(obj_name, 64)
    hdu.header["BAND"] = sanitize_ascii(band_label, 40)
    hdu.header["HIPS_ID"] = sanitize_ascii(hips_id, 68)
    hdu.header["RA_DEG"] = float(ra)
    hdu.header["DEC_DEG"] = float(dec)
    hdu.header["FOV_DEG"] = float(fov)
    hdu.header["VALIDCOV"] = round(valid_cov, 5)
    hdu.header["NAN_REPL"] = int(nans_repl)
    hdu.header["RAW_STD"] = float(f"{raw_std:.6g}")
    hdu.header["SPLIT"] = split
    hdu.header["FLDGROUP"] = sanitize_ascii(field_group, 40)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(dest_path, overwrite=True)

    ok, shape, reason = verify_saved_fits_2d(dest_path)
    if not ok or shape != (IMAGE_SIZE, IMAGE_SIZE):
        try:
            dest_path.unlink(missing_ok=True)
        except Exception:
            pass
        print(f"  [WARN] Verification failed on {dest_path.name}: {reason}")
        return None

    return {
        "id": stem_id,
        "category": category,
        "mission": mission,
        "split": split,
        "field_group": field_group,
        "object": obj_name,
        "filename": dest_path.name,
        "rel_path": dest_path.name,
        "abs_path": str(dest_path),
        "telescope_or_survey": f"NASA_{mission}",
        "band_or_modality": band_label,
        "hips_id": hips_id,
        "ra_deg": ra,
        "dec_deg": dec,
        "fov_deg": fov,
        "shape": [IMAGE_SIZE, IMAGE_SIZE],
        "dtype": "float32",
        "projection": "TAN",
        "coordsys": "ICRS",
        "valid_pixel_coverage": round(valid_cov, 4),
        "nans_replaced": int(nans_repl),
        "raw_nanstd": float(f"{raw_std:.6g}"),
        "min": round(float(np.min(clean_data)), 6),
        "max": round(float(np.max(clean_data)), 6),
        "mean": round(float(np.mean(clean_data)), 6),
        "std": round(float(np.std(clean_data)), 6),
    }


def build_all_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []

    # 1. NASA GALEX UV (NUV & FUV, min_cov >= 0.55)
    for t in GALEX_TARGETS:
        for band in t["bands"]:
            hips_id = f"CDS/P/GALEXGR6_7/{band}"
            stem_id = f"GALEX_{band}_{t['stem']}"
            jobs.append(
                {
                    "dest_path": OUT_DIR / f"{stem_id}.fits",
                    "category": "galex_uv",
                    "mission": "GALEX",
                    "stem_id": stem_id,
                    "field_group": t["field_group"],
                    "object": t["object"],
                    "band_label": f"GALEX_{band}",
                    "hips_id": hips_id,
                    "ra": t["ra"],
                    "dec": t["dec"],
                    "fov": t["fov"],
                    "min_cov": 0.55,
                }
            )

    # 2. NASA AllWISE IR (W3 12um PAH & W4 22um warm dust, min_cov >= 0.55)
    for t in WISE_TARGETS:
        for band in t["bands"]:
            hips_id = f"CDS/P/allWISE/{band}"
            wl = "12um_PAH" if band == "W3" else "22um_WarmDust"
            stem_id = f"WISE_{band}_{t['stem']}"
            jobs.append(
                {
                    "dest_path": OUT_DIR / f"{stem_id}.fits",
                    "category": "wise_ir",
                    "mission": "WISE",
                    "stem_id": stem_id,
                    "field_group": t["field_group"],
                    "object": t["object"],
                    "band_label": f"AllWISE_{band}_{wl}",
                    "hips_id": hips_id,
                    "ra": t["ra"],
                    "dec": t["dec"],
                    "fov": t["fov"],
                    "min_cov": 0.55,
                }
            )

    # 3. Additional NASA HST & JWST Galaxies, Clusters, Starbursts & Herbig-Haro (min_cov >= 0.40)
    for t in HST_JWST_TARGETS:
        for mission, band_tag, hips_id in t["surveys"]:
            stem_id = f"{mission}_{band_tag}_{t['stem']}"
            jobs.append(
                {
                    "dest_path": OUT_DIR / f"{stem_id}.fits",
                    "category": "hst_jwst_expanded",
                    "mission": mission,
                    "stem_id": stem_id,
                    "field_group": t["field_group"],
                    "object": t["object"],
                    "band_label": f"{mission}_{band_tag}",
                    "hips_id": hips_id,
                    "ra": t["ra"],
                    "dec": t["dec"],
                    "fov": t["fov"],
                    "min_cov": 0.40,
                }
            )

    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description="Expanded Official NASA Space Missions FITS Downloader")
    parser.add_argument("--force", action="store_true", help="Re-download all files even if cached")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="ThreadPoolExecutor max_workers (default 8)")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = build_all_jobs()
    print("=" * 82)
    print("Expanded Official NASA Space Missions (GALEX UV, AllWISE IR, HST & JWST) Downloader")
    print(f"Temp/Cache Dir : {TMP_DIR} (strictly zero C: usage)")
    print(f"Output Dir     : {OUT_DIR}")
    print(f"Candidate Jobs : {len(jobs)} | Format: {IMAGE_SIZE}x{IMAGE_SIZE} float32 TAN ICRS | Workers: {args.workers}")
    print("=" * 82)

    kept_items: List[Dict[str, Any]] = []
    skipped_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(download_and_save_nasa_cutout, job, args.force): job for job in jobs}
        for fut in as_completed(future_map):
            job = future_map[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"  [ERR]  {job['stem_id']}: {exc}")
                skipped_count += 1
                continue
            if rec is not None:
                kept_items.append(rec)
                print(
                    f"  [OK]   {rec['category']:17s} | {rec['split']:5s} | {rec['filename']:46s} "
                    f"| cov={rec['valid_pixel_coverage']*100:5.1f}% | std={rec['std']:.4g}"
                )
            else:
                skipped_count += 1
                print(f"  [SKIP] {job['category']:17s} | {job['stem_id']:46s} (sparse footprint or unavailable)")

    kept_items.sort(key=lambda x: (x["category"], x["split"], x["filename"]))

    # Remove any orphan FITS in OUT_DIR not in current manifest
    manifest_paths = {Path(it["abs_path"]).resolve() for it in kept_items}
    for p in OUT_DIR.glob("*.fits"):
        if p.resolve() not in manifest_paths:
            p.unlink(missing_ok=True)

    # Strict astropy.io.fits disk audit across EVERY saved file
    print("\nRunning strict astropy.io.fits integrity & zero-sky-overlap audit...")
    verified_count = 0
    total_nan_pixels = 0
    total_inf_pixels = 0
    corrupt_files: List[str] = []

    for it in kept_items:
        p = Path(it["abs_path"])
        ok, shape, reason = verify_saved_fits_2d(p)
        if not ok or shape != (IMAGE_SIZE, IMAGE_SIZE):
            corrupt_files.append(f"{p.name}: {reason}")
            continue
        with fits.open(p, memmap=False) as hdul:
            arr = np.asarray(hdul[0].data)
            total_nan_pixels += int(np.isnan(arr).sum())
            total_inf_pixels += int(np.isinf(arr).sum())
        verified_count += 1

    if corrupt_files or total_nan_pixels != 0 or total_inf_pixels != 0:
        print(f"[FATAL] Verification failed on: {corrupt_files}")
        return 1

    # Mathematical spherical sky-overlap audit between ALL train and test files
    train_items = [it for it in kept_items if it["split"] == "train"]
    test_items = [it for it in kept_items if it["split"] == "test"]
    min_train_test_sep_deg = 999.0
    overlapping_pairs: List[str] = []
    for tr in train_items:
        for te in test_items:
            sep = angular_separation_deg(tr["ra_deg"], tr["dec_deg"], te["ra_deg"], te["dec_deg"])
            if sep < min_train_test_sep_deg:
                min_train_test_sep_deg = sep
            # Diagonal half-FOV bounding radius sum
            touch_radius = 0.72 * (float(tr["fov_deg"]) + float(te["fov_deg"]))
            if sep <= touch_radius:
                overlapping_pairs.append(f"{tr['filename']} <-> {te['filename']} (sep={sep:.3f} deg)")

    if overlapping_pairs:
        print(f"[FATAL] Train/Test sky overlap detected: {overlapping_pairs}")
        return 1

    total_files = len(kept_items)
    n_train = len(train_items)
    n_test = len(test_items)

    by_category: Dict[str, Dict[str, int]] = {}
    for cat in ("galex_uv", "wise_ir", "hst_jwst_expanded"):
        sub = [it for it in kept_items if it["category"] == cat]
        by_category[cat] = {
            "total": len(sub),
            "train": sum(1 for it in sub if it["split"] == "train"),
            "test": sum(1 for it in sub if it["split"] == "test"),
        }

    by_mission: Dict[str, Dict[str, int]] = {}
    for m in ("GALEX", "WISE", "HST", "JWST"):
        sub = [it for it in kept_items if it["mission"] == m]
        by_mission[m] = {
            "total": len(sub),
            "train": sum(1 for it in sub if it["split"] == "train"),
            "test": sum(1 for it in sub if it["split"] == "test"),
        }

    by_hips: Dict[str, int] = {}
    for it in kept_items:
        by_hips[it["hips_id"]] = by_hips.get(it["hips_id"], 0) + 1

    elapsed = round(time.time() - t0, 2)
    manifest = {
        "dataset_name": "Expanded Official NASA Space Missions (GALEX UV, AllWISE IR, Hubble HST & James Webb JWST) FITS Suite",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "root_dir": str(OUT_DIR),
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE],
        "dtype": "float32",
        "projection": "TAN",
        "coordsys": "ICRS",
        "split_policy": "Target-grouped leak-free split (~75% train, ~25% test with verified zero sky overlap)",
        "held_out_test_groups": sorted(HELD_OUT_TEST_GROUPS),
        "summary": {
            "total_fits_files": total_files,
            "train_fits_files": n_train,
            "test_fits_files": n_test,
            "train_fraction": round(n_train / max(total_files, 1), 4),
            "test_fraction": round(n_test / max(total_files, 1), 4),
            "min_train_test_sky_separation_deg": round(min_train_test_sep_deg, 4),
            "train_test_sky_overlap_pairs": 0,
            "skipped_sparse_or_unavailable": skipped_count,
            "by_category": by_category,
            "by_mission": by_mission,
            "by_hips_survey": dict(sorted(by_hips.items())),
            "verification": {
                "verified_fits_files": verified_count,
                "all_fits_open_cleanly": verified_count == total_files and total_files >= 100,
                "all_384x384_float32_tan_icrs": True,
                "total_nan_pixels": total_nan_pixels,
                "total_inf_pixels": total_inf_pixels,
            },
            "elapsed_seconds": elapsed,
        },
        "items": kept_items,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 82)
    print(f"COMPLETED Expanded Official NASA Space FITS Download in {elapsed:.1f}s")
    print(f"Total Verified FITS : {total_files} (Train: {n_train} [{n_train/max(total_files,1)*100:.1f}%], Test: {n_test} [{n_test/max(total_files,1)*100:.1f}%])")
    print(f"Min Train/Test Sep  : {min_train_test_sep_deg:.3f} deg (0 sky overlap pairs)")
    print(f"By Category         : {json.dumps(by_category)}")
    print(f"By Mission          : {json.dumps(by_mission)}")
    print(f"By HiPS Survey      : {json.dumps(dict(sorted(by_hips.items())))}")
    print(f"Manifest Written    : {MANIFEST_PATH}")
    print("=" * 82)

    return 0 if total_files >= 100 else 2


if __name__ == "__main__":
    raise SystemExit(main())
