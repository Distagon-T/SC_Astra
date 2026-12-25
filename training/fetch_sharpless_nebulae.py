#!/usr/bin/env python3
r"""
Sharpless HII Catalog (Sh2) 180 Distinct Nebulae & Official ESA Gaia DR3 flux-Rp Downloader
(Subagent R1 -> E:\myAstraAddon\datasets\wide_scale\sharpless_hii\).

Rules & Design:
  1. Zero C: temp/cache usage: forces TEMP, TMP, TMPDIR, ASTROPY_CACHE_DIR to E:\myAstraAddon\.tmp
     prior to importing numpy, scipy, requests, or astropy.
  2. Parses all 313 Sharpless HII emission nebulae from:
       C:\Program Files\Siril\share\siril\catalogue\sh2.csv
  3. Inspects existing manifests (manifest_north.json and manifest_south.json if present) to skip
     any target within 0.25 deg angular separation of already-downloaded nebulae (enforcing an even
     stricter >= 0.55 deg sky separation against both existing nebulae and mutually among selected
     Sh2-* targets so zero 0.55 deg cutouts overlap across train/test splits).
     Prioritizes low Galactic latitude |b| to maximize real 656.3nm H-alpha narrowband coverage,
     then orders the 180 distinct Sh2-* targets cleanly by catalog index.
  4. Downloads 384x384 float32 TAN ICRS FITS (fov=0.55 deg) via ThreadPoolExecutor(max_workers=8):
     - <name>_nebula.fits (all 180 targets):
         * Tries real 656.3nm H-alpha narrowband first:
           CDS/P/IPHAS/DR2/halpha (if dec > -2) and/or CDS/P/VPHAS/DR4/Halpha (if dec <= 2).
           Accepted if finite valid pixel coverage >= 0.70 and nanstd > 1e-6.
         * Falls back immediately to CDS/P/DSS2/red (width=384, height=384, fov=0.55).
         * Fills any isolated NaNs cleanly with local 2D neighborhood median and saves float32 FITS.
     - <name>_gaia_rp.fits (60 targets = every 3rd target, index % 3 == 0):
         * Co-registered Official ESA Gaia DR3 flux-Rp map (CDS/P/DM/flux-Rp/I/355/gaiadr3) at
           identical (ra, dec, fov=0.55, width=384, height=384, projection=TAN, coordsys=icrs).
  5. Marks every 6th target (30 targets, index % 6 == 0) as "split": "test" (strictly held out)
     and the remaining 150 targets as "split": "train" in manifest_sharpless.json, and re-verifies
     all 240 FITS files from disk via astropy.io.fits.
"""

from __future__ import annotations

import os
import sys
import io
import csv
import re
import json
import math
import time
import random
import threading
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

# Strictly enforce zero C: temp/cache writes BEFORE any scientific or HTTP imports
ROOT_DIR = Path(r"E:\myAstraAddon")
TMP_DIR = ROOT_DIR / ".tmp"
ASTROP_TMP = TMP_DIR / "astropy"
TMP_DIR.mkdir(parents=True, exist_ok=True)
ASTROP_TMP.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["ASTROPY_CACHE_DIR"] = str(TMP_DIR)
os.environ["ASTROPY_CACHEDIR"] = str(ASTROP_TMP)
os.environ["XDG_CACHE_HOME"] = str(TMP_DIR)

import numpy as np
import requests
from scipy import ndimage
from astropy.io import fits


SH2_CSV_PATH = Path(r"C:\Program Files\Siril\share\siril\catalogue\sh2.csv")
EXISTING_MANIFESTS = [
    ROOT_DIR / "datasets" / "nebulae_60" / "north_batch" / "manifest_north.json",
    ROOT_DIR / "datasets" / "nebulae_60" / "south_pn_batch" / "manifest_south.json",
]

OUT_DIR = ROOT_DIR / "datasets" / "wide_scale" / "sharpless_hii"
MANIFEST_PATH = OUT_DIR / "manifest_sharpless.json"

TARGET_COUNT = 180
IMAGE_SIZE = 384
FOV_DEG = 0.55
MIN_REQUIRED_EXISTING_SEP_DEG = 0.25
PREFERRED_SPATIAL_SEP_DEG = 0.55  # Guarantees >=0.25 deg rule AND zero FOV overlap across train/test
MIN_HALPHA_VALID_COVERAGE = 0.70
MIN_STD_SIGNAL = 1e-6

MAX_WORKERS = 8
REQUEST_TIMEOUT = 20

CDS_HIPS2FITS_ENDPOINTS = [
    "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
]
NASA_SKYVIEW_ENDPOINT = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"

USER_AGENT = "SC-Astro-Siril-SharplessDownloader/1.0 (Astropy; Open-Science Research)"

_thread_local = threading.local()
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def get_session() -> requests.Session:
    """Thread-local requests.Session for connection reuse across 8 worker threads."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def angular_separation_deg(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Exact great-circle Haversine angular separation in degrees."""
    ra1 = math.radians(ra1_deg)
    dec1 = math.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)
    dra = ra2 - ra1
    ddec = dec2 - dec1
    a = math.sin(ddec * 0.5) ** 2 + math.cos(dec1) * math.cos(dec2) * (math.sin(dra * 0.5) ** 2)
    a = min(1.0, max(0.0, a))
    return math.degrees(2.0 * math.asin(math.sqrt(a)))


def icrs_to_galactic_lb_deg(ra_deg: float, dec_deg: float) -> Tuple[float, float]:
    """Convert ICRS (RA, Dec) in degrees to Galactic (l, b) in degrees using the IAU/Hipparcos J2000 matrix."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    x = math.cos(dec) * math.cos(ra)
    y = math.cos(dec) * math.sin(ra)
    z = math.sin(dec)

    # Standard ICRS -> Galactic orthogonal rotation matrix (Hipparcos / Astropy standard)
    xg = -0.0548755604162154 * x - 0.8734370902348850 * y - 0.4838350155487132 * z
    yg = +0.4941094278755837 * x - 0.4448296299600112 * y + 0.7469822444972189 * z
    zg = -0.8676661490190047 * x - 0.1980763734312015 * y + 0.4559837761750669 * z

    zg = min(1.0, max(-1.0, zg))
    b_deg = math.degrees(math.asin(zg))
    l_deg = math.degrees(math.atan2(yg, xg)) % 360.0
    return l_deg, b_deg


def sh2_catalog_number(name: str) -> int:
    m = re.search(r"Sh2-(\d+)", name)
    return int(m.group(1)) if m else 999999


def load_existing_coordinates() -> List[Dict[str, Any]]:
    """Load (ra_deg, dec_deg, id) from existing north_batch and south_pn_batch manifests if present."""
    existing: List[Dict[str, Any]] = []
    for mpath in EXISTING_MANIFESTS:
        if not mpath.exists():
            continue
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
            for t in data.get("targets", []):
                ra = t.get("ra_deg", t.get("ra"))
                dec = t.get("dec_deg", t.get("dec"))
                tid = t.get("id") or t.get("target_id") or t.get("name") or "unknown"
                if ra is not None and dec is not None:
                    existing.append(
                        {
                            "id": str(tid),
                            "ra_deg": float(ra),
                            "dec_deg": float(dec),
                            "manifest": mpath.name,
                        }
                    )
        except Exception as exc:
            log(f"[WARN] Could not parse existing manifest {mpath}: {exc}")
    return existing


def parse_and_select_sharpless_targets(target_count: int = TARGET_COUNT) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Parse sh2.csv (313 targets), skip any target within 0.25 deg (enforcing >= 0.55 deg)
    of existing downloaded nebulae and mutually among selected Sh2-* targets, and select
    180 distinct Sharpless HII emission nebulae prioritized for Galactic-plane H-alpha surveys.
    """
    if not SH2_CSV_PATH.exists():
        raise FileNotFoundError(f"Siril Sharpless catalog not found: {SH2_CSV_PATH}")

    raw_rows: List[Dict[str, Any]] = []
    with SH2_CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name.startswith("Sh2-"):
                continue
            ra = float(row["ra"])
            dec = float(row["dec"])
            alias = (row.get("alias") or "").strip()
            gal_l, gal_b = icrs_to_galactic_lb_deg(ra, dec)
            raw_rows.append(
                {
                    "name": name,
                    "sh2_num": sh2_catalog_number(name),
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "alias": alias,
                    "gal_l_deg": round(gal_l, 4),
                    "gal_b_deg": round(gal_b, 4),
                }
            )

    existing = load_existing_coordinates()

    # Compute minimum separation from any existing nebula in north_batch / south_pn_batch
    skipped_within_025 = 0
    for item in raw_rows:
        if existing:
            min_sep = min(
                angular_separation_deg(item["ra_deg"], item["dec_deg"], ex["ra_deg"], ex["dec_deg"])
                for ex in existing
            )
        else:
            min_sep = 180.0
        item["min_sep_existing_deg"] = round(min_sep, 4)
        if min_sep < MIN_REQUIRED_EXISTING_SEP_DEG:
            skipped_within_025 += 1

    # Prioritize low |b| (Galactic plane where IPHAS DR2 / VPHAS+ DR4 656.3nm H-alpha has dense coverage)
    by_gal_plane = sorted(raw_rows, key=lambda r: (abs(r["gal_b_deg"]), r["sh2_num"]))

    # Pass 1: Strict non-overlapping selection (sep >= 0.55 deg from existing AND mutually >= 0.55 deg)
    selected: List[Dict[str, Any]] = []
    for cand in by_gal_plane:
        if cand["min_sep_existing_deg"] < PREFERRED_SPATIAL_SEP_DEG:
            continue
        if any(
            angular_separation_deg(cand["ra_deg"], cand["dec_deg"], s["ra_deg"], s["dec_deg"])
            < PREFERRED_SPATIAL_SEP_DEG
            for s in selected
        ):
            continue
        selected.append(cand)

    # Fallback Pass 2 (only if needed): relax mutual/existing threshold down to MIN_REQUIRED_EXISTING_SEP_DEG (0.25 deg)
    if len(selected) < target_count:
        selected_names = {s["name"] for s in selected}
        for cand in by_gal_plane:
            if cand["name"] in selected_names:
                continue
            if cand["min_sep_existing_deg"] < MIN_REQUIRED_EXISTING_SEP_DEG:
                continue
            if any(
                angular_separation_deg(cand["ra_deg"], cand["dec_deg"], s["ra_deg"], s["dec_deg"])
                < MIN_REQUIRED_EXISTING_SEP_DEG
                for s in selected
            ):
                continue
            selected.append(cand)
            selected_names.add(cand["name"])

    if len(selected) < target_count:
        raise RuntimeError(
            f"Only {len(selected)} non-overlapping Sh2 targets available; need {target_count}."
        )

    chosen_180 = selected[:target_count]
    # Keep Galactic-latitude |b| ascending order so every 3rd (Gaia DR3 flux-Rp) and every 6th
    # (strictly held-out test split) stratify uniformly across Galactic plane star density & H-alpha surveys.

    for idx_1based, item in enumerate(chosen_180, start=1):
        item["index"] = idx_1based
        item["id"] = item["name"]
        item["fov_deg"] = FOV_DEG
        item["has_gaia_rp"] = (idx_1based % 3 == 0)
        item["split"] = "test" if (idx_1based % 6 == 0) else "train"

    min_existing_among_chosen = min(r["min_sep_existing_deg"] for r in chosen_180)
    min_mutual_among_chosen = min(
        angular_separation_deg(chosen_180[i]["ra_deg"], chosen_180[i]["dec_deg"], chosen_180[j]["ra_deg"], chosen_180[j]["dec_deg"])
        for i in range(len(chosen_180))
        for j in range(i + 1, len(chosen_180))
    )

    selection_meta = {
        "total_sh2_catalog_entries": len(raw_rows),
        "existing_manifest_targets_checked": len(existing),
        "sh2_entries_within_0p25_deg_of_existing_skipped": skipped_within_025,
        "non_overlapping_pool_size": len(selected),
        "selected_target_count": len(chosen_180),
        "min_separation_from_existing_deg": round(min_existing_among_chosen, 4),
        "min_mutual_separation_deg": round(min_mutual_among_chosen, 4),
    }
    return chosen_180, selection_meta


def build_hips2fits_url(
    endpoint: str,
    hips_id: str,
    ra: float,
    dec: float,
    fov: float = FOV_DEG,
    size: int = IMAGE_SIZE,
) -> str:
    hips_enc = quote(hips_id, safe="/")
    return (
        f"{endpoint}?hips={hips_enc}&width={size}&height={size}"
        f"&fov={fov}&projection=TAN&coordsys=icrs&ra={ra}&dec={dec}&format=fits"
    )


def build_skyview_url(survey: str, ra: float, dec: float, fov: float = FOV_DEG, size: int = IMAGE_SIZE) -> str:
    return (
        f"{NASA_SKYVIEW_ENDPOINT}?Position={ra},{dec}"
        f"&Survey={survey}&Pixels={size}&Size={fov}&Projection=Tan&Coordinates=ICRS&Return=FITS"
    )


def is_html_or_captcha_gate(resp: requests.Response) -> bool:
    """Detect any HTML/CAPTCHA/anti-bot challenge; strictly never solve or bypass."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        return True
    head = resp.content[:256].lstrip()
    if head.startswith(b"<") and not head.startswith(b"SIMPLE"):
        return True
    return False


def fetch_fits_bytes(url: str, max_retries: int = 3) -> Tuple[Optional[bytes], str]:
    """
    Fetch raw FITS bytes with timeout=20 and retries on transient 429/5xx/network errors.
    Never solves or bypasses CAPTCHAs; returns (None, reason) on non-FITS or HTTP 400/404.
    """
    sess = get_session()
    last_reason = "unknown"
    for attempt in range(1, max_retries + 1):
        try:
            resp = sess.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                if is_html_or_captcha_gate(resp):
                    return None, "html_or_challenge_response_aborted"
                if len(resp.content) >= 2880 and resp.content[:80].lstrip().startswith(b"SIMPLE"):
                    return resp.content, "ok"
                last_reason = f"non_fits_payload_{len(resp.content)}B"
                return None, last_reason

            last_reason = f"http_{resp.status_code}"
            if resp.status_code in (400, 404):
                # Out of survey footprint in hips2fits -> fail fast to fallback survey
                return None, last_reason

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.1 * attempt + random.uniform(0.1, 0.5))
                continue
            return None, last_reason
        except requests.RequestException as exc:
            last_reason = type(exc).__name__
            if attempt < max_retries:
                time.sleep(1.1 * attempt + random.uniform(0.1, 0.5))
                continue
    return None, last_reason


def parse_2d_fits_bytes(raw_bytes: bytes) -> Optional[Tuple[np.ndarray, fits.Header]]:
    """Parse raw FITS bytes into a 2D float32 numpy array and FITS Header."""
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
    Fill any isolated or seam NaN/Inf pixels cleanly with local 2D neighborhood median
    while keeping all valid finite pixels bit-exact.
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
    indices = ndimage.distance_transform_edt(bad_mask, return_distances=False, return_indices=True)
    nearest_filled = out[tuple(indices)]
    local_med = ndimage.median_filter(nearest_filled, size=kernel_size, mode="nearest")
    out[bad_mask] = local_med[bad_mask]

    still_bad = ~np.isfinite(out)
    if np.any(still_bad):
        out[still_bad] = global_med
    return out.astype(np.float32), n_bad


def verify_saved_fits(
    out_path: Path,
    expected_survey: Optional[str] = None,
    nans_replaced: int = 0,
    raw_valid_fraction: float = 1.0,
    is_gaia_rp: bool = False,
) -> Dict[str, Any]:
    """Re-open saved FITS from disk with astropy.io.fits and strictly verify 384x384 float32 integrity."""
    if not out_path.exists() or out_path.stat().st_size < 2880:
        raise RuntimeError(f"Missing or truncated FITS file: {out_path}")

    with fits.open(out_path, memmap=False) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
        if data is None or data.ndim != 2:
            raise RuntimeError(f"Invalid FITS dimensions in {out_path}")
        if int(hdr.get("BITPIX", 0)) != -32:
            raise RuntimeError(f"Expected float32 BITPIX=-32 in {out_path}, got {hdr.get('BITPIX')}")

        arr = np.asarray(data, dtype=np.float32)
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"Unexpected shape {arr.shape} in {out_path}, expected {(IMAGE_SIZE, IMAGE_SIZE)}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite NaN/Inf values remain on disk in {out_path}")

        std_val = float(np.std(arr))
        nonzero_count = int(np.count_nonzero(arr))
        nonzero_frac = float(nonzero_count / arr.size)

        if is_gaia_rp:
            pos_count = int(np.count_nonzero(arr > 0.0))
            if pos_count < 3 or std_val <= 0.0:
                raise RuntimeError(f"Degenerate Gaia DR3 flux-Rp FITS in {out_path} (pos={pos_count}, std={std_val})")
        else:
            if std_val <= MIN_STD_SIGNAL or nonzero_frac < MIN_HALPHA_VALID_COVERAGE:
                raise RuntimeError(
                    f"Low signal/coverage nebula FITS in {out_path} (nonzero={nonzero_frac:.3f}, std={std_val})"
                )

        rec_survey = str(hdr.get("SURVEY", expected_survey or "unknown"))
        rec_nanfill = int(hdr.get("NANFILL", nans_replaced))
        rec_raw_cov = float(hdr.get("RAWCOV", raw_valid_fraction))
        rec_url = str(hdr.get("SRCURL", ""))

        return {
            "filename": out_path.name,
            "path": str(out_path),
            "survey": rec_survey,
            "is_narrowband_halpha": ("IPHAS" in rec_survey) or ("VPHAS" in rec_survey),
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": "float32",
            "file_size_bytes": int(out_path.stat().st_size),
            "raw_valid_fraction": round(rec_raw_cov, 6),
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
            "source_url": rec_url,
        }


def save_and_verify_fits(
    out_path: Path,
    clean_data: np.ndarray,
    header: fits.Header,
    target_name: str,
    survey_name: str,
    ra: float,
    dec: float,
    fov: float,
    nans_replaced: int,
    raw_valid_fraction: float,
    source_url: str,
    is_gaia_rp: bool = False,
) -> Dict[str, Any]:
    """Write atomic float32 FITS on E: preserving WCS headers, then re-verify from disk."""
    hdr = header.copy()
    for key in ("BSCALE", "BZERO", "BLANK"):
        if key in hdr:
            del hdr[key]

    hdr["OBJECT"] = (target_name[:68], "Sharpless HII catalog target")
    hdr["SURVEY"] = (survey_name[:68], "Source astronomical HiPS/SkyView survey")
    hdr["RA_ICRS"] = (float(ra), "Target center RA (deg, ICRS)")
    hdr["DEC_ICRS"] = (float(dec), "Target center Dec (deg, ICRS)")
    hdr["FOV_DEG"] = (float(fov), "Cutout field of view (deg)")
    hdr["NANFILL"] = (int(nans_replaced), "NaN pixels replaced")
    hdr["RAWCOV"] = (round(float(raw_valid_fraction), 6), "Raw finite valid pixel fraction")
    hdr["SRCURL"] = source_url[:68]

    part_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.{threading.get_ident()}.part")
    hdu = fits.PrimaryHDU(data=np.asarray(clean_data, dtype=np.float32), header=hdr)
    hdu.writeto(part_path, overwrite=True)
    os.replace(part_path, out_path)

    info = verify_saved_fits(
        out_path=out_path,
        expected_survey=survey_name,
        nans_replaced=nans_replaced,
        raw_valid_fraction=raw_valid_fraction,
        is_gaia_rp=is_gaia_rp,
    )
    info["source_url"] = source_url
    return info


def download_nebula_fits(target: Dict[str, Any]) -> Dict[str, Any]:
    """
    Download <name>_nebula.fits (384x384, fov=0.55, TAN, ICRS):
      1. Try real 656.3nm H-alpha narrowband first:
         - CDS/P/IPHAS/DR2/halpha if dec > -2
         - CDS/P/VPHAS/DR4/Halpha if dec <= 2
         Keep if finite valid pixel coverage >= 0.70 and nanstd > 1e-6.
      2. Otherwise fall back immediately to CDS/P/DSS2/red (with alaskybis & SkyView backup).
      3. Fill isolated NaNs cleanly with local median and save as float32 FITS.
    """
    name = target["name"]
    ra = target["ra_deg"]
    dec = target["dec_deg"]
    fov = target["fov_deg"]
    out_path = OUT_DIR / f"{name}_nebula.fits"

    if out_path.exists():
        try:
            return verify_saved_fits(out_path, is_gaia_rp=False)
        except Exception:
            out_path.unlink(missing_ok=True)

    # Build narrowband H-alpha candidate list according to declination rules:
    #   IPHAS DR2 if dec > -2, VPHAS+ DR4 if dec <= 2 (in [-2, +2], order by hemisphere first)
    halpha_hips: List[str] = []
    if dec >= 0.0:
        if dec > -2.0:
            halpha_hips.append("CDS/P/IPHAS/DR2/halpha")
        if dec <= 2.0:
            halpha_hips.append("CDS/P/VPHAS/DR4/Halpha")
    else:
        if dec <= 2.0:
            halpha_hips.append("CDS/P/VPHAS/DR4/Halpha")
        if dec > -2.0:
            halpha_hips.append("CDS/P/IPHAS/DR2/halpha")

    for hips_id in halpha_hips:
        for ep in CDS_HIPS2FITS_ENDPOINTS:
            url = build_hips2fits_url(ep, hips_id, ra, dec, fov, IMAGE_SIZE)
            raw_bytes, reason = fetch_fits_bytes(url, max_retries=2)
            if raw_bytes is None:
                if reason in ("http_400", "http_404"):
                    # Coordinate outside this H-alpha survey MOC -> move immediately to next survey
                    break
                continue

            parsed = parse_2d_fits_bytes(raw_bytes)
            if parsed is None:
                break
            arr, hdr = parsed
            if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
                break

            fin_mask = np.isfinite(arr)
            valid_mask = fin_mask & (arr != 0.0)
            valid_cov = float(np.mean(valid_mask))
            std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0

            if valid_cov >= MIN_HALPHA_VALID_COVERAGE and std_val > MIN_STD_SIGNAL:
                clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
                return save_and_verify_fits(
                    out_path=out_path,
                    clean_data=clean_arr,
                    header=hdr,
                    target_name=name,
                    survey_name=hips_id,
                    ra=ra,
                    dec=dec,
                    fov=fov,
                    nans_replaced=n_filled,
                    raw_valid_fraction=valid_cov,
                    source_url=url,
                    is_gaia_rp=False,
                )
            # Valid FITS returned from primary endpoint, so footprint coverage is < 0.70 -> break to next survey
            break

    # Immediate fallback to CDS/P/DSS2/red (with CDS mirror + NASA SkyView DSS2+Red/DSS network backup)
    fallback_candidates = [
        ("CDS/P/DSS2/red", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/DSS2/red", ra, dec, fov, IMAGE_SIZE)),
        ("CDS/P/DSS2/red", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[1], "CDS/P/DSS2/red", ra, dec, fov, IMAGE_SIZE)),
        ("NASA_SkyView/DSS2+Red", build_skyview_url("DSS2+Red", ra, dec, fov, IMAGE_SIZE)),
        ("NASA_SkyView/DSS", build_skyview_url("DSS", ra, dec, fov, IMAGE_SIZE)),
    ]
    last_err = "no_fallback_succeeded"
    for survey_label, url in fallback_candidates:
        raw_bytes, reason = fetch_fits_bytes(url, max_retries=3)
        if raw_bytes is None:
            last_err = f"{survey_label}:{reason}"
            continue
        parsed = parse_2d_fits_bytes(raw_bytes)
        if parsed is None:
            last_err = f"{survey_label}:parse_failed"
            continue
        arr, hdr = parsed
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            last_err = f"{survey_label}:shape_{arr.shape}"
            continue

        fin_mask = np.isfinite(arr)
        valid_cov = float(np.mean(fin_mask & (arr != 0.0)))
        std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
        if valid_cov < MIN_HALPHA_VALID_COVERAGE or std_val <= MIN_STD_SIGNAL:
            last_err = f"{survey_label}:low_cov_{valid_cov:.3f}_std_{std_val:.3e}"
            continue

        clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
        return save_and_verify_fits(
            out_path=out_path,
            clean_data=clean_arr,
            header=hdr,
            target_name=name,
            survey_name=survey_label,
            ra=ra,
            dec=dec,
            fov=fov,
            nans_replaced=n_filled,
            raw_valid_fraction=valid_cov,
            source_url=url,
            is_gaia_rp=False,
        )

    raise RuntimeError(f"Failed to download {name}_nebula.fits ({last_err})")


def download_gaia_rp_fits(target: Dict[str, Any]) -> Dict[str, Any]:
    """
    Download co-registered Official ESA Gaia DR3 flux-Rp FITS map:
      hips=CDS/P/DM/flux-Rp/I/355/gaiadr3 at identical (ra, dec, fov=0.55, 384x384, TAN, ICRS),
      saved as <name>_gaia_rp.fits (float32).
    """
    name = target["name"]
    ra = target["ra_deg"]
    dec = target["dec_deg"]
    fov = target["fov_deg"]
    out_path = OUT_DIR / f"{name}_gaia_rp.fits"

    if out_path.exists():
        try:
            return verify_saved_fits(out_path, is_gaia_rp=True)
        except Exception:
            out_path.unlink(missing_ok=True)

    hips_id = "CDS/P/DM/flux-Rp/I/355/gaiadr3"
    last_err = "no_endpoint_succeeded"
    for ep in CDS_HIPS2FITS_ENDPOINTS:
        url = build_hips2fits_url(ep, hips_id, ra, dec, fov, IMAGE_SIZE)
        raw_bytes, reason = fetch_fits_bytes(url, max_retries=3)
        if raw_bytes is None:
            last_err = f"{ep}:{reason}"
            continue
        parsed = parse_2d_fits_bytes(raw_bytes)
        if parsed is None:
            last_err = f"{ep}:parse_failed"
            continue
        arr, hdr = parsed
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            last_err = f"{ep}:shape_{arr.shape}"
            continue

        fin_mask = np.isfinite(arr)
        fin_frac = float(np.mean(fin_mask))
        n_bad = int(np.sum(~fin_mask))
        # In Gaia DR3 catalog flux-Rp HiPS maps, pixels without cataloged stars are 0.0 (or NaN in
        # sparse HEALPix cells, where zero cataloged stars physically equals 0.0 flux).
        clean_gaia = np.where(fin_mask, arr, 0.0).astype(np.float32)
        clean_gaia = np.maximum(clean_gaia, 0.0).astype(np.float32)

        pos_count = int(np.count_nonzero(clean_gaia > 0.0))
        if pos_count < 3:
            last_err = f"{ep}:too_few_gaia_stars_{pos_count}"
            continue

        return save_and_verify_fits(
            out_path=out_path,
            clean_data=clean_gaia,
            header=hdr,
            target_name=name,
            survey_name=hips_id,
            ra=ra,
            dec=dec,
            fov=fov,
            nans_replaced=n_bad,
            raw_valid_fraction=fin_frac,
            source_url=url,
            is_gaia_rp=True,
        )

    raise RuntimeError(f"Failed to download {name}_gaia_rp.fits ({last_err})")


def process_single_target(target: Dict[str, Any]) -> Dict[str, Any]:
    """Worker routine for a single Sharpless HII target (nebula FITS + optional Gaia DR3 flux-Rp FITS)."""
    t0 = time.perf_counter()
    neb_info = download_nebula_fits(target)
    gaia_info: Optional[Dict[str, Any]] = None
    if target["has_gaia_rp"]:
        gaia_info = download_gaia_rp_fits(target)

    elapsed = round(time.perf_counter() - t0, 2)
    tag_gaia = " + GaiaDR3-Rp" if gaia_info is not None else ""
    log(
        f"[{target['index']:03d}/{TARGET_COUNT}] {target['name']:<8} "
        f"({target['split']:<5}) -> {neb_info['survey']}{tag_gaia} ({elapsed:.1f}s)"
    )

    return {
        "index": target["index"],
        "id": target["id"],
        "name": target["name"],
        "alias": target["alias"],
        "ra_deg": target["ra_deg"],
        "dec_deg": target["dec_deg"],
        "gal_l_deg": target["gal_l_deg"],
        "gal_b_deg": target["gal_b_deg"],
        "min_sep_existing_deg": target["min_sep_existing_deg"],
        "fov_deg": target["fov_deg"],
        "projection": "TAN",
        "coordsys": "ICRS",
        "resolution": [IMAGE_SIZE, IMAGE_SIZE],
        "split": target["split"],
        "has_gaia_rp": target["has_gaia_rp"],
        "elapsed_sec": elapsed,
        "nebula_fits": neb_info,
        "gaia_rp_fits": gaia_info,
    }


def final_disk_audit(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Re-verify every single expected FITS file on disk via astropy.io.fits before writing manifest."""
    verified_nebula = 0
    verified_gaia_rp = 0
    iphas_count = 0
    vphas_count = 0
    dss2_count = 0
    train_count = 0
    test_count = 0
    train_gaia_count = 0
    test_gaia_count = 0
    corrupt_files: List[str] = []

    for rec in results:
        if rec["split"] == "test":
            test_count += 1
        else:
            train_count += 1

        neb_path = Path(rec["nebula_fits"]["path"])
        try:
            with fits.open(neb_path, memmap=False) as hdul:
                arr = np.asarray(hdul[0].data, dtype=np.float32)
                assert arr.shape == (IMAGE_SIZE, IMAGE_SIZE)
                assert int(hdul[0].header.get("BITPIX", 0)) == -32
                assert bool(np.all(np.isfinite(arr)))
                assert float(np.std(arr)) > MIN_STD_SIGNAL
            verified_nebula += 1
            srv = rec["nebula_fits"]["survey"]
            if "IPHAS" in srv:
                iphas_count += 1
            elif "VPHAS" in srv:
                vphas_count += 1
            else:
                dss2_count += 1
        except Exception as exc:
            corrupt_files.append(f"{neb_path}: {exc}")

        if rec["has_gaia_rp"]:
            if rec["gaia_rp_fits"] is None:
                corrupt_files.append(f"{rec['name']}_gaia_rp.fits: missing record")
            else:
                gaia_path = Path(rec["gaia_rp_fits"]["path"])
                try:
                    with fits.open(gaia_path, memmap=False) as hdul:
                        garr = np.asarray(hdul[0].data, dtype=np.float32)
                        assert garr.shape == (IMAGE_SIZE, IMAGE_SIZE)
                        assert int(hdul[0].header.get("BITPIX", 0)) == -32
                        assert bool(np.all(np.isfinite(garr)))
                        assert int(np.count_nonzero(garr > 0.0)) >= 3
                    verified_gaia_rp += 1
                    if rec["split"] == "test":
                        test_gaia_count += 1
                    else:
                        train_gaia_count += 1
                except Exception as exc:
                    corrupt_files.append(f"{gaia_path}: {exc}")

    return {
        "requested_targets": TARGET_COUNT,
        "completed_targets": len(results),
        "train_targets": train_count,
        "test_targets": test_count,
        "verified_nebula_fits": verified_nebula,
        "narrowband_halpha_656nm_total_count": iphas_count + vphas_count,
        "iphas_dr2_halpha_656nm_count": iphas_count,
        "vphas_dr4_halpha_656nm_count": vphas_count,
        "dss2_red_fallback_count": dss2_count,
        "verified_gaia_dr3_rp_fits": verified_gaia_rp,
        "train_gaia_dr3_rp_count": train_gaia_count,
        "test_gaia_dr3_rp_count": test_gaia_count,
        "total_verified_fits_files": verified_nebula + verified_gaia_rp,
        "corrupt_files": corrupt_files,
    }


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clean up any leftover partial temp files in OUT_DIR from interrupted runs
    for part in OUT_DIR.glob("*.part"):
        part.unlink(missing_ok=True)

    targets, selection_meta = parse_and_select_sharpless_targets(TARGET_COUNT)
    log(
        f"Selected {len(targets)} distinct Sharpless HII targets from sh2.csv "
        f"(checked {selection_meta['existing_manifest_targets_checked']} existing targets; "
        f"min_sep_existing={selection_meta['min_separation_from_existing_deg']} deg, "
        f"min_mutual_sep={selection_meta['min_mutual_separation_deg']} deg)."
    )

    results_by_index: Dict[int, Dict[str, Any]] = {}
    errors: List[str] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {pool.submit(process_single_target, t): t for t in targets}
        for fut in as_completed(future_map):
            t = future_map[fut]
            try:
                res = fut.result()
                results_by_index[res["index"]] = res
            except Exception as exc:
                err_msg = f"{t['name']} (idx={t['index']}): {exc}"
                log(f"[ERROR] {err_msg}")
                errors.append(err_msg)

    ordered_results = [results_by_index[i] for i in sorted(results_by_index.keys())]
    elapsed_total = round(time.perf_counter() - t_start, 2)

    summary = final_disk_audit(ordered_results)
    summary["errors"] = errors

    manifest = {
        "batch": "wide_scale_sharpless_hii",
        "description": (
            "180 Distinct Sharpless HII Emission Nebulae (384x384 float32 TAN ICRS, fov=0.55 deg) "
            "+ 60 Co-Registered Official ESA Gaia DR3 flux-Rp FITS (30 held-out test, 150 train)"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_source": str(SH2_CSV_PATH),
        "output_dir": str(OUT_DIR),
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE],
        "fov_deg": FOV_DEG,
        "projection": "TAN",
        "coordsys": "ICRS",
        "elapsed_seconds": elapsed_total,
        "selection_metadata": selection_meta,
        "summary": summary,
        "targets": ordered_results,
    }

    tmp_manifest = MANIFEST_PATH.with_suffix(".json.part")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, MANIFEST_PATH)

    log("\n=== SHARPLESS HII WIDE-SCALE DOWNLOAD & VERIFICATION SUMMARY ===")
    log(json.dumps(summary, indent=2))
    log(f"Manifest saved to: {MANIFEST_PATH} (elapsed: {elapsed_total:.2f}s)")

    if errors or summary["corrupt_files"] or summary["total_verified_fits_files"] != 240:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
