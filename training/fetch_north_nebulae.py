#!/usr/bin/env python3
"""
Northern Deep-Sky Nebulae & Official ESA Gaia DR3 Co-Registered FITS Downloader
(Targets N01–N32) for SC Astro Narrowband Suite (Siril 1.4.6).

Downloads 512x512 TAN-projected ICRS co-registered FITS cutouts into:
    E:\\myAstraAddon\\datasets\\nebulae_60\\north_batch\\

Per target:
  1. <id>_nebula.fits:
     - First tries 656.3nm H-alpha narrowband from CDS/P/IPHAS/DR2/halpha via CDS hips2fits
       (requires valid 2D 512x512 array, finite & non-zero fraction > 0.65, nanstd > 1e-6).
     - Falls back to CDS/P/DSS2/red via hips2fits or NASA SkyView (Survey=DSS2+Red)
       for targets outside the |b| < 5 deg IPHAS Galactic plane footprint.
  2. <id>_gaia_rp.fits:
     - Co-registered Official ESA Gaia DR3 stellar flux map (CDS/P/DM/flux-Rp/I/355/gaiadr3,
       630-1050nm red/Ha-SII band) at the exact same (ra, dec, fov, 512x512, TAN).
  3. <id>_nasa_wise12.fits (for 12 iconic dust/PAH emission targets, >= 8 required):
     - Co-registered NASA WISE 12um infrared dust/emission map (CDS/P/allWISE/W3 or SkyView WISE+12).

All saved FITS files have any NaN/Inf pixels replaced with local 2D background median,
are saved as clean 32-bit float FITS (BITPIX=-32) preserving WCS headers, and are
re-verified from disk using astropy.io.fits before recording manifest_north.json.
"""

from __future__ import annotations

import os
import sys
import io
import json
import time
import random
import threading
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

# Enforce strict disk rule BEFORE importing astropy/scipy/requests so zero temp/cache hits C:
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
from scipy import ndimage
from astropy.io import fits


OUT_DIR = ROOT_DIR / "datasets" / "nebulae_60" / "north_batch"
MANIFEST_PATH = OUT_DIR / "manifest_north.json"

IMAGE_SIZE = 512
REQUEST_TIMEOUT = 25
MAX_WORKERS = 6

CDS_HIPS2FITS_ENDPOINTS = [
    "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
]
NASA_SKYVIEW_ENDPOINT = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"

# 32 Distinct Northern Deep-Sky Target Nebulae (Exact ICRS RA, Dec, FOV in degrees)
NORTH_TARGETS: List[Dict[str, Any]] = [
    {"index": 1,  "id": "N01_M42_Orion_Nebula",               "ra": 83.822,  "dec": -5.391, "fov": 0.70, "wise12": True},
    {"index": 2,  "id": "N02_M43_De_Mairan_Nebula",           "ra": 83.880,  "dec": -5.270, "fov": 0.35, "wise12": False},
    {"index": 3,  "id": "N03_IC434_Horsehead_Nebula",         "ra": 85.246,  "dec": -2.458, "fov": 0.55, "wise12": True},
    {"index": 4,  "id": "N04_NGC2024_Flame_Nebula",           "ra": 85.425,  "dec": -1.850, "fov": 0.50, "wise12": True},
    {"index": 5,  "id": "N05_M78_Reflection_Nebula",          "ra": 86.695,  "dec": 0.079,  "fov": 0.40, "wise12": False},
    {"index": 6,  "id": "N06_NGC2237_Rosette_Nebula",         "ra": 97.980,  "dec": 4.950,  "fov": 0.90, "wise12": True},
    {"index": 7,  "id": "N07_NGC2264_Cone_FoxFur_Nebula",     "ra": 100.240, "dec": 9.895,  "fov": 0.65, "wise12": True},
    {"index": 8,  "id": "N08_IC443_Jellyfish_SNR",            "ra": 94.250,  "dec": 22.550, "fov": 0.75, "wise12": False},
    {"index": 9,  "id": "N09_NGC2174_MonkeyHead_Nebula",      "ra": 92.425,  "dec": 20.500, "fov": 0.60, "wise12": False},
    {"index": 10, "id": "N10_IC405_FlamingStar_Nebula",       "ra": 79.075,  "dec": 34.350, "fov": 0.65, "wise12": True},
    {"index": 11, "id": "N11_IC410_Tadpoles_Nebula",          "ra": 80.670,  "dec": 33.480, "fov": 0.55, "wise12": False},
    {"index": 12, "id": "N12_IC417_Spider_Nebula",            "ra": 82.030,  "dec": 34.430, "fov": 0.45, "wise12": False},
    {"index": 13, "id": "N13_NGC1931_Fly_Nebula",             "ra": 82.860,  "dec": 34.250, "fov": 0.30, "wise12": False},
    {"index": 14, "id": "N14_NGC1499_California_Nebula",      "ra": 60.200,  "dec": 36.420, "fov": 0.95, "wise12": True},
    {"index": 15, "id": "N15_M1_Crab_Supernova_Remnant",      "ra": 83.633,  "dec": 22.014, "fov": 0.22, "wise12": False},
    {"index": 16, "id": "N16_IC1805_Heart_Melotte15",         "ra": 38.175,  "dec": 61.457, "fov": 0.75, "wise12": True},
    {"index": 17, "id": "N17_IC1848_Soul_Nebula",             "ra": 43.150,  "dec": 60.410, "fov": 0.80, "wise12": True},
    {"index": 18, "id": "N18_NGC281_Pacman_Nebula",           "ra": 13.220,  "dec": 56.615, "fov": 0.55, "wise12": False},
    {"index": 19, "id": "N19_NGC7635_Bubble_Nebula",          "ra": 350.190, "dec": 61.202, "fov": 0.35, "wise12": False},
    {"index": 20, "id": "N20_NGC7380_Wizard_Nebula",          "ra": 341.750, "dec": 58.130, "fov": 0.50, "wise12": False},
    {"index": 21, "id": "N21_IC1396_ElephantsTrunk",          "ra": 324.250, "dec": 57.490, "fov": 0.80, "wise12": True},
    {"index": 22, "id": "N22_Sh2_155_Cave_Nebula",            "ra": 344.200, "dec": 62.620, "fov": 0.60, "wise12": True},
    {"index": 23, "id": "N23_NGC7822_QuestionMark_Nebula",    "ra": 0.900,   "dec": 67.150, "fov": 0.80, "wise12": False},
    {"index": 24, "id": "N24_Sh2_129_FlyingBat_Squid_Region", "ra": 317.950, "dec": 59.960, "fov": 0.85, "wise12": False},
    {"index": 25, "id": "N25_Sh2_132_Lion_Nebula",            "ra": 334.780, "dec": 56.100, "fov": 0.65, "wise12": False},
    {"index": 26, "id": "N26_Sh2_157_LobsterClaw_Nebula",     "ra": 349.020, "dec": 60.030, "fov": 0.55, "wise12": False},
    {"index": 27, "id": "N27_Sh2_170_LittleRosette",          "ra": 0.420,   "dec": 64.620, "fov": 0.40, "wise12": False},
    {"index": 28, "id": "N28_NGC7000_CygnusWall",             "ra": 314.750, "dec": 43.750, "fov": 0.75, "wise12": True},
    {"index": 29, "id": "N29_IC5070_Pelican_Nebula",          "ra": 312.750, "dec": 44.350, "fov": 0.70, "wise12": False},
    {"index": 30, "id": "N30_IC1318_Sadr_Butterfly_Nebula",   "ra": 305.550, "dec": 40.250, "fov": 0.80, "wise12": False},
    {"index": 31, "id": "N31_NGC6888_Crescent_Nebula",        "ra": 303.027, "dec": 38.355, "fov": 0.42, "wise12": False},
    {"index": 32, "id": "N32_Sh2_101_Tulip_Nebula",           "ra": 300.010, "dec": 35.280, "fov": 0.40, "wise12": False},
]

_thread_local = threading.local()
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def get_session() -> requests.Session:
    """Thread-local HTTP session for safe concurrent connection pooling."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {
                "User-Agent": "SC-Astro-Siril-Narrowband-NorthDownloader/1.0 (Astropy; Research)"
            }
        )
        _thread_local.session = sess
    return sess


def build_hips2fits_url(endpoint: str, hips_id: str, ra: float, dec: float, fov: float, size: int = IMAGE_SIZE) -> str:
    hips_enc = quote(hips_id, safe="/")
    return (
        f"{endpoint}?hips={hips_enc}&width={size}&height={size}"
        f"&fov={fov}&projection=TAN&coordsys=icrs&ra={ra}&dec={dec}&format=fits"
    )


def build_skyview_url(survey: str, ra: float, dec: float, fov: float, size: int = IMAGE_SIZE) -> str:
    return (
        f"{NASA_SKYVIEW_ENDPOINT}?Position={ra},{dec}"
        f"&Survey={survey}&Pixels={size}&Size={fov}&Return=FITS"
    )


def fetch_fits_bytes(url: str, max_retries: int = 3) -> Optional[bytes]:
    """
    Fetch raw FITS bytes from an HTTPS astronomical archive endpoint with retries.
    Never attempts to bypass or solve any CAPTCHA/anti-bot gate; returns None if non-FITS.
    """
    sess = get_session()
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200 and len(resp.content) >= 2880:
                head = resp.content[:80].lstrip()
                if head.startswith(b"SIMPLE"):
                    return resp.content
                # Non-FITS HTML/XML error or challenge page -> abort cleanly without solving
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = 1.25 * (attempt + 1) + random.uniform(0.1, 0.6)
                time.sleep(wait_s)
                continue
            return None
        except requests.RequestException:
            if attempt < max_retries - 1:
                wait_s = 1.25 * (attempt + 1) + random.uniform(0.1, 0.6)
                time.sleep(wait_s)
    return None


def parse_2d_fits_bytes(raw_bytes: bytes) -> Optional[Tuple[np.ndarray, fits.Header]]:
    """Parse raw FITS bytes into a 2D float32 array and header."""
    try:
        with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is None or data.ndim < 2:
                    continue
                arr = np.asarray(data, dtype=np.float32)
                while arr.ndim > 2:
                    arr = arr[0]
                return arr.copy(), hdu.header.copy()
    except Exception:
        return None
    return None


def fill_nans_with_local_median(arr: np.ndarray, kernel_size: int = 9) -> Tuple[np.ndarray, int]:
    """
    Replace any NaN/Inf pixels with the local 2D neighborhood median while leaving
    valid finite pixels bit-exact. Uses nearest-valid Voronoi propagation followed
    by a 2D median filter over filled coordinates so even multi-pixel CCD chip seams
    or TAN corner borders receive smooth local sky values.
    """
    out = np.asarray(arr, dtype=np.float32).copy()
    bad_mask = ~np.isfinite(out)
    n_bad = int(np.sum(bad_mask))
    if n_bad == 0:
        return out, 0

    good_mask = ~bad_mask
    if not np.any(good_mask):
        return np.zeros_like(out, dtype=np.float32), n_bad

    global_med = float(np.median(out[good_mask]))
    indices = ndimage.distance_transform_edt(
        bad_mask, return_distances=False, return_indices=True
    )
    nearest_filled = out[tuple(indices)]
    local_med = ndimage.median_filter(nearest_filled, size=kernel_size, mode="nearest")
    out[bad_mask] = local_med[bad_mask]

    # Final safety guard against any residual non-finite value
    still_bad = ~np.isfinite(out)
    if np.any(still_bad):
        out[still_bad] = global_med
    return out.astype(np.float32), n_bad


def save_and_verify_fits(
    out_path: Path,
    clean_data: np.ndarray,
    header: fits.Header,
    target_id: str,
    survey_name: str,
    ra: float,
    dec: float,
    fov: float,
    nans_replaced: int,
    raw_valid_fraction: float,
    is_sparse_catalog_flux: bool = False,
) -> Dict[str, Any]:
    """
    Save clean float32 2D FITS preserving WCS metadata, then re-open from disk with
    astropy.io.fits to strictly verify non-empty finite 2D image integrity.
    """
    hdr = header.copy()
    for key in ("BSCALE", "BZERO", "BLANK"):
        if key in hdr:
            del hdr[key]

    hdr["OBJECT"] = (target_id[:68], "Target identifier")
    hdr["SURVEY"] = (survey_name[:68], "Source astronomical survey")
    hdr["RA_ICRS"] = (float(ra), "Target center RA (deg, ICRS)")
    hdr["DEC_ICRS"] = (float(dec), "Target center Dec (deg, ICRS)")
    hdr["FOV_DEG"] = (float(fov), "Cutout field of view (deg)")
    hdr["NANFILL"] = (int(nans_replaced), "NaN pixels replaced with local median")

    tmp_path = out_path.with_suffix(".fits.part")
    hdu = fits.PrimaryHDU(data=np.asarray(clean_data, dtype=np.float32), header=hdr)
    hdu.writeto(tmp_path, overwrite=True)
    os.replace(tmp_path, out_path)

    return verify_saved_fits(
        out_path=out_path,
        survey_name=survey_name,
        nans_replaced=nans_replaced,
        raw_valid_fraction=raw_valid_fraction,
        is_sparse_catalog_flux=is_sparse_catalog_flux,
    )


def verify_saved_fits(
    out_path: Path,
    survey_name: str,
    nans_replaced: int = 0,
    raw_valid_fraction: float = 1.0,
    is_sparse_catalog_flux: bool = False,
) -> Dict[str, Any]:
    """Open saved .fits from disk with astropy.io.fits and verify 100% finite 2D image data."""
    if not out_path.exists() or out_path.stat().st_size < 2880:
        raise RuntimeError(f"Saved FITS missing or truncated: {out_path}")

    with fits.open(out_path, memmap=False) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
        if data is None or data.ndim != 2:
            raise RuntimeError(f"Invalid FITS dimensionality in {out_path}")
        arr = np.asarray(data, dtype=np.float32)
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"Unexpected shape {arr.shape} in {out_path}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values found on disk in {out_path}")

        std_val = float(np.std(arr))
        if std_val <= 1e-6:
            raise RuntimeError(f"Degenerate zero-variance FITS in {out_path} (std={std_val})")

        nonzero_mask = arr != 0.0
        nonzero_count = int(np.sum(nonzero_mask))
        nonzero_frac = float(nonzero_count / arr.size)
        if is_sparse_catalog_flux:
            if nonzero_count < 10 or float(np.max(arr)) <= 0.0:
                raise RuntimeError(f"Sparse Gaia flux map empty in {out_path}")
        else:
            if nonzero_frac <= 0.65:
                raise RuntimeError(f"Insufficient non-zero coverage ({nonzero_frac:.3f}) in {out_path}")

        rec_survey = str(hdr.get("SURVEY", survey_name))
        rec_nanfill = int(hdr.get("NANFILL", nans_replaced))

        return {
            "filename": out_path.name,
            "path": str(out_path),
            "survey": rec_survey,
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": "float32",
            "file_size_bytes": int(out_path.stat().st_size),
            "raw_valid_fraction": round(float(raw_valid_fraction), 6),
            "nans_replaced": rec_nanfill,
            "nonzero_pixels": nonzero_count,
            "verified": True,
            "stats": {
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
                "mean": round(float(np.mean(arr)), 5),
                "median": round(float(np.median(arr)), 5),
                "std": round(std_val, 5),
                "p01": round(float(np.percentile(arr, 1.0)), 5),
                "p99": round(float(np.percentile(arr, 99.0)), 5),
                "nonzero_fraction": round(nonzero_frac, 6),
            },
        }


def download_primary_nebula(target: Dict[str, Any]) -> Dict[str, Any]:
    """
    Download <id>_nebula.fits:
      1. Try CDS/P/IPHAS/DR2/halpha (real 656.3nm H-alpha narrowband).
         Accept if 512x512 2D, finite & non-zero fraction > 0.65, and nanstd > 1e-6.
      2. Fallback to CDS/P/DSS2/red via hips2fits, then NASA SkyView DSS2+Red.
    """
    tid = target["id"]
    ra, dec, fov = target["ra"], target["dec"], target["fov"]
    out_path = OUT_DIR / f"{tid}_nebula.fits"

    if out_path.exists():
        try:
            info = verify_saved_fits(out_path, "cached", is_sparse_catalog_flux=False)
            info["is_narrowband_halpha"] = "IPHAS" in info["survey"]
            return info
        except Exception:
            pass

    # Step 1: Try real 656.3nm H-alpha narrowband via IPHAS DR2
    for ep in CDS_HIPS2FITS_ENDPOINTS:
        iphas_url = build_hips2fits_url(ep, "CDS/P/IPHAS/DR2/halpha", ra, dec, fov)
        raw_bytes = fetch_fits_bytes(iphas_url, max_retries=2)
        if raw_bytes is not None:
            parsed = parse_2d_fits_bytes(raw_bytes)
            if parsed is not None:
                arr, hdr = parsed
                if arr.shape == (IMAGE_SIZE, IMAGE_SIZE):
                    fin_mask = np.isfinite(arr)
                    valid_mask = fin_mask & (arr != 0.0)
                    fin_frac = float(np.mean(fin_mask))
                    valid_frac = float(np.mean(valid_mask))
                    std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
                    if fin_frac > 0.65 and valid_frac > 0.65 and std_val > 1e-6:
                        clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
                        info = save_and_verify_fits(
                            out_path=out_path,
                            clean_data=clean_arr,
                            header=hdr,
                            target_id=tid,
                            survey_name="CDS/P/IPHAS/DR2/halpha",
                            ra=ra,
                            dec=dec,
                            fov=fov,
                            nans_replaced=n_filled,
                            raw_valid_fraction=valid_frac,
                            is_sparse_catalog_flux=False,
                        )
                        info["is_narrowband_halpha"] = True
                        info["source_url"] = iphas_url
                        return info
                # HTTP succeeded and returned valid FITS, so off-plane coverage is <65%; break to DSS2/red
                break

    # Step 2: Fallback to CDS/P/DSS2/red via hips2fits, then NASA SkyView DSS2+Red
    fallback_candidates = [
        ("CDS/P/DSS2/red", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/DSS2/red", ra, dec, fov)),
        ("CDS/P/DSS2/red", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[1], "CDS/P/DSS2/red", ra, dec, fov)),
        ("NASA_SkyView/DSS2+Red", build_skyview_url("DSS2+Red", ra, dec, fov)),
    ]
    for survey_label, url in fallback_candidates:
        raw_bytes = fetch_fits_bytes(url, max_retries=3)
        if raw_bytes is None:
            continue
        parsed = parse_2d_fits_bytes(raw_bytes)
        if parsed is None:
            continue
        arr, hdr = parsed
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            continue
        fin_mask = np.isfinite(arr)
        valid_mask = fin_mask & (arr != 0.0)
        fin_frac = float(np.mean(fin_mask))
        valid_frac = float(np.mean(valid_mask))
        std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
        if fin_frac > 0.65 and valid_frac > 0.65 and std_val > 1e-6:
            clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_arr,
                header=hdr,
                target_id=tid,
                survey_name=survey_label,
                ra=ra,
                dec=dec,
                fov=fov,
                nans_replaced=n_filled,
                raw_valid_fraction=valid_frac,
                is_sparse_catalog_flux=False,
            )
            info["is_narrowband_halpha"] = False
            info["source_url"] = url
            return info

    raise RuntimeError(f"Failed to download valid primary nebula FITS for {tid}")


def download_gaia_rp(target: Dict[str, Any]) -> Dict[str, Any]:
    """
    Download co-registered Official ESA Gaia DR3 flux-Rp (630-1050nm) stellar flux FITS
    at exact same (ra, dec, fov, width=512, height=512, projection=TAN).
    """
    tid = target["id"]
    ra, dec, fov = target["ra"], target["dec"], target["fov"]
    out_path = OUT_DIR / f"{tid}_gaia_rp.fits"
    survey_label = "CDS/P/DM/flux-Rp/I/355/gaiadr3"

    if out_path.exists():
        try:
            return verify_saved_fits(out_path, survey_label, is_sparse_catalog_flux=True)
        except Exception:
            pass

    for ep in CDS_HIPS2FITS_ENDPOINTS:
        url = build_hips2fits_url(ep, survey_label, ra, dec, fov)
        raw_bytes = fetch_fits_bytes(url, max_retries=3)
        if raw_bytes is None:
            continue
        parsed = parse_2d_fits_bytes(raw_bytes)
        if parsed is None:
            continue
        arr, hdr = parsed
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            continue
        fin_mask = np.isfinite(arr)
        fin_frac = float(np.mean(fin_mask))
        star_px = int(np.sum(fin_mask & (arr > 0.0)))
        std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
        if fin_frac > 0.80 and star_px >= 10 and std_val > 1e-6:
            clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
            clean_arr = np.maximum(clean_arr, 0.0).astype(np.float32)
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_arr,
                header=hdr,
                target_id=tid,
                survey_name=survey_label,
                ra=ra,
                dec=dec,
                fov=fov,
                nans_replaced=n_filled,
                raw_valid_fraction=fin_frac,
                is_sparse_catalog_flux=True,
            )
            info["source_url"] = url
            return info

    raise RuntimeError(f"Failed to download Gaia DR3 flux-Rp FITS for {tid}")


def download_wise12(target: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Download co-registered NASA WISE 12um infrared dust/PAH emission FITS (<id>_nasa_wise12.fits)
    for selected targets via CDS/P/allWISE/W3 or NASA SkyView Survey=WISE+12.
    """
    if not target.get("wise12", False):
        return None

    tid = target["id"]
    ra, dec, fov = target["ra"], target["dec"], target["fov"]
    out_path = OUT_DIR / f"{tid}_nasa_wise12.fits"

    if out_path.exists():
        try:
            return verify_saved_fits(out_path, "CDS/P/allWISE/W3", is_sparse_catalog_flux=False)
        except Exception:
            pass

    candidates = [
        ("CDS/P/allWISE/W3", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/allWISE/W3", ra, dec, fov)),
        ("CDS/P/allWISE/W3", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[1], "CDS/P/allWISE/W3", ra, dec, fov)),
        ("NASA_SkyView/WISE+12", build_skyview_url("WISE+12", ra, dec, fov)),
    ]
    for survey_label, url in candidates:
        raw_bytes = fetch_fits_bytes(url, max_retries=3)
        if raw_bytes is None:
            continue
        parsed = parse_2d_fits_bytes(raw_bytes)
        if parsed is None:
            continue
        arr, hdr = parsed
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            continue
        fin_mask = np.isfinite(arr)
        valid_mask = fin_mask & (arr != 0.0)
        fin_frac = float(np.mean(fin_mask))
        valid_frac = float(np.mean(valid_mask))
        std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
        if fin_frac > 0.65 and valid_frac > 0.65 and std_val > 1e-6:
            clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_arr,
                header=hdr,
                target_id=tid,
                survey_name=survey_label,
                ra=ra,
                dec=dec,
                fov=fov,
                nans_replaced=n_filled,
                raw_valid_fraction=valid_frac,
                is_sparse_catalog_flux=False,
            )
            info["source_url"] = url
            return info

    raise RuntimeError(f"Failed to download NASA WISE 12um FITS for {tid}")


def process_single_target(target: Dict[str, Any]) -> Dict[str, Any]:
    """Worker routine downloading and verifying all co-registered layers for one target."""
    t0 = time.perf_counter()
    tid = target["id"]
    idx = target["index"]

    nebula_info = download_primary_nebula(target)
    gaia_info = download_gaia_rp(target)

    wise_info: Optional[Dict[str, Any]] = None
    wise_err: Optional[str] = None
    if target.get("wise12", False):
        try:
            wise_info = download_wise12(target)
        except Exception as exc:
            wise_err = str(exc)

    dt = time.perf_counter() - t0
    wise_tag = f" + WISE12({wise_info['survey']})" if wise_info else ""
    log(
        f"[{idx:02d}/32] {tid}: nebula={nebula_info['survey']} "
        f"(std={nebula_info['stats']['std']:.2f}) | "
        f"gaia_rp=OK (stars_px={gaia_info['nonzero_pixels']}){wise_tag} [{dt:.1f}s]"
    )

    entry: Dict[str, Any] = {
        "index": idx,
        "id": tid,
        "ra_deg": target["ra"],
        "dec_deg": target["dec"],
        "fov_deg": target["fov"],
        "projection": "TAN",
        "coordsys": "ICRS",
        "resolution": [IMAGE_SIZE, IMAGE_SIZE],
        "nebula_fits": nebula_info,
        "gaia_rp_fits": gaia_info,
        "nasa_wise12_fits": wise_info,
    }
    if wise_err:
        entry["nasa_wise12_error"] = wise_err
    return entry


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== Northern Deep-Sky Nebulae & Official ESA Gaia DR3 Downloader ===")
    log(f"Output directory : {OUT_DIR}")
    log(f"Temp/Cache dir   : {TMP_DIR}")
    log(f"Targets          : {len(NORTH_TARGETS)} (workers={MAX_WORKERS}, timeout={REQUEST_TIMEOUT}s)")

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    errors: List[str] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {
            pool.submit(process_single_target, tgt): tgt for tgt in NORTH_TARGETS
        }
        for fut in as_completed(future_map):
            tgt = future_map[fut]
            try:
                res = fut.result()
                results_by_idx[tgt["index"]] = res
            except Exception as exc:
                msg = f"Target {tgt['id']} failed: {exc}"
                log(f"[ERROR] {msg}")
                errors.append(msg)

    ordered_targets = [results_by_idx[i] for i in sorted(results_by_idx.keys())]

    # Final independent disk-level astropy.io.fits audit across every saved FITS file
    nebula_verified = 0
    iphas_count = 0
    dss2_count = 0
    gaia_verified = 0
    wise_verified = 0
    all_files: List[Dict[str, Any]] = []

    for item in ordered_targets:
        neb = item.get("nebula_fits")
        if neb:
            chk = verify_saved_fits(Path(neb["path"]), neb["survey"], is_sparse_catalog_flux=False)
            nebula_verified += 1
            if "IPHAS" in chk["survey"]:
                iphas_count += 1
            else:
                dss2_count += 1
            all_files.append({"target_id": item["id"], "role": "nebula", **chk})

        gaia = item.get("gaia_rp_fits")
        if gaia:
            chk = verify_saved_fits(Path(gaia["path"]), gaia["survey"], is_sparse_catalog_flux=True)
            gaia_verified += 1
            all_files.append({"target_id": item["id"], "role": "gaia_rp", **chk})

        wise = item.get("nasa_wise12_fits")
        if wise:
            chk = verify_saved_fits(Path(wise["path"]), wise["survey"], is_sparse_catalog_flux=False)
            wise_verified += 1
            all_files.append({"target_id": item["id"], "role": "nasa_wise12", **chk})

    total_fits = nebula_verified + gaia_verified + wise_verified
    elapsed_s = time.perf_counter() - t_start

    manifest = {
        "batch": "north_batch",
        "description": "32 Northern Deep-Sky Nebulae + Co-Registered Official ESA Gaia DR3 flux-Rp & NASA WISE 12um FITS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(OUT_DIR),
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE],
        "projection": "TAN",
        "coordsys": "ICRS",
        "elapsed_seconds": round(elapsed_s, 2),
        "summary": {
            "requested_targets": len(NORTH_TARGETS),
            "completed_targets": len(ordered_targets),
            "verified_nebula_fits": nebula_verified,
            "iphas_dr2_halpha_656nm_count": iphas_count,
            "dss2_red_fallback_count": dss2_count,
            "verified_gaia_dr3_rp_fits": gaia_verified,
            "verified_nasa_wise12_fits": wise_verified,
            "total_verified_fits_files": total_fits,
            "errors": errors,
        },
        "targets": ordered_targets,
        "files": all_files,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log("\n=== Final Verification Summary ===")
    log(f"Manifest written          : {MANIFEST_PATH}")
    log(f"Verified Nebula FITS      : {nebula_verified}/{len(NORTH_TARGETS)} "
        f"(IPHAS H-alpha 656.3nm: {iphas_count}, DSS2 Red fallback: {dss2_count})")
    log(f"Verified Gaia DR3 Rp FITS : {gaia_verified}/{len(NORTH_TARGETS)}")
    log(f"Verified NASA WISE12 FITS : {wise_verified} (required >= 8)")
    log(f"Total Verified FITS Files : {total_fits} in {elapsed_s:.1f}s")

    if nebula_verified < len(NORTH_TARGETS) or gaia_verified < 20 or wise_verified < 8 or errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
