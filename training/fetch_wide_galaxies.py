#!/usr/bin/env python3
r"""
Wide-Scale Galaxies & Galaxy Clusters (160 Master Frames + 50 Official ESA Gaia DR3 flux-G) Downloader
Matching Russell Croman's SXT AI8/AI11 & BXT AI4 Galaxy & Galaxy-Cluster Expansion!

Rules & Design:
  - Enforces strict zero-C:\ temp/cache isolation (TEMP, TMP, ASTROPY_CACHE_DIR -> E:\myAstraAddon\.tmp).
  - Parses Siril's official messier.csv and ngc.csv (plus sh2.csv & existing nebula manifests for exclusion).
  - Curates 160 distinct extragalactic Galaxies & Galaxy Clusters:
      * All 40 Messier galaxies (M31..M110 including M102/NGC5866).
      * 27 distinct famous galaxy clusters & interacting groups (Perseus NGC1275, Coma NGC4889,
        Fornax NGC1399, Antennae NGC4038, Stephan's Quintet NGC7318, Seyfert's Sextet NGC6027,
        Deer Lick NGC7331, Needle NGC4565, NGC891, Sculptor NGC253, NGC300, NGC55, Great Barred
        Spiral NGC1365, Centaurus A NGC5128, Whale NGC4631, Hockey Stick NGC4656, NGC2403,
        Fireworks NGC6946, NGC2903, Hamburger NGC3628, NGC4559, NGC4725, NGC5033, NGC5907,
        NGC6744, NGC7479, NGC7793; M106/NGC4258 unified without duplication).
      * Top 93 bright (mag <= 11.2, 2.5 <= diameter <= 30.0 arcmin) confirmed extragalactic
        NGC galaxies excluding coordinates near emission nebulae, star clusters, LMC/SMC, and |b| < 20 deg.
  - Adaptive FOV: fov_deg = clip((diameter_arcmin * 2.0) / 60.0, 0.14, 0.85).
  - Downloads 384x384 float32 TAN ICRS FITS via CDS hips2fits (ThreadPoolExecutor max_workers=8, timeout=20s):
      * Tries high-resolution CDS/P/PanSTARRS/DR1/r first for dec > -28 deg (valid finite coverage >= 0.80,
        nanstd > 1e-6), falling back to CDS/P/DSS2/red. Saved NaN-free as <name>_galaxy.fits.
      * For 50 targets (all 27 held-out test targets + 23 diverse train targets), also downloads
        co-registered Official ESA Gaia DR3 flux-G (CDS/P/DM/flux-G/I/355/gaiadr3) saved as <name>_gaia_g.fits.
  - Marks every 6th target (27 targets) "split": "test" (strictly held out) and 133 targets "split": "train"
    in manifest_galaxies.json, verifying all 210 FITS files on disk with astropy.io.fits.
"""

from __future__ import annotations

import os
import sys
import io
import re
import csv
import json
import math
import time
import random
import threading
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

# 1. Enforce strict zero-C:\ temp/cache rule BEFORE importing numpy/scipy/requests/astropy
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
from astropy.coordinates import SkyCoord
import astropy.units as u


SIRIL_CAT_DIR = Path(r"C:\Program Files\Siril\share\siril\catalogue")
MESSIER_CSV = SIRIL_CAT_DIR / "messier.csv"
NGC_CSV = SIRIL_CAT_DIR / "ngc.csv"
SH2_CSV = SIRIL_CAT_DIR / "sh2.csv"

OUT_DIR = ROOT_DIR / "datasets" / "wide_scale" / "galaxies_clusters"
MANIFEST_PATH = OUT_DIR / "manifest_galaxies.json"

IMAGE_SIZE = 384
REQUEST_TIMEOUT = 20
MAX_WORKERS = 8
TARGET_TOTAL = 160
GAIA_TARGET_TOTAL = 50

CDS_HIPS2FITS_ENDPOINTS = [
    "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
]
NASA_SKYVIEW_ENDPOINT = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"

PANSTARRS_HIPS = "CDS/P/PanSTARRS/DR1/r"
DSS2_RED_HIPS = "CDS/P/DSS2/red"
GAIA_G_HIPS = "CDS/P/DM/flux-G/I/355/gaiadr3"

# All 40 Messier Galaxies (39 prompt-enumerated + M102 Spindle Galaxy NGC5866 = 40)
MESSIER_GALAXIES_ORDERED: List[str] = [
    "M31", "M32", "M33", "M49", "M51", "M58", "M59", "M60", "M61", "M63",
    "M64", "M65", "M66", "M74", "M77", "M81", "M82", "M83", "M84", "M85",
    "M86", "M87", "M88", "M89", "M90", "M91", "M94", "M95", "M96", "M98",
    "M99", "M100", "M101", "M102", "M104", "M105", "M106", "M108", "M109", "M110",
]

# Famous Galaxy Clusters, Interacting Groups & Showcase Galaxies
# Note: NGC4258 is M106 (already included in MESSIER_GALAXIES_ORDERED and cross-referenced by alias).
FAMOUS_CLUSTERS_AND_GROUPS: List[Tuple[str, str]] = [
    ("NGC1275", "Perseus Galaxy Cluster (Abell 426)"),
    ("NGC4889", "Coma Galaxy Cluster (Abell 1656)"),
    ("NGC1399", "Fornax Galaxy Cluster Core"),
    ("NGC4038", "Antennae Interacting Galaxies (NGC4038/4039)"),
    ("NGC7318", "Stephan's Quintet Compact Group (HCG 92)"),
    ("NGC6027", "Seyfert's Sextet Compact Group (HCG 79)"),
    ("NGC7331", "Deer Lick Galaxy Group"),
    ("NGC4565", "Needle Edge-On Spiral Galaxy"),
    ("NGC891",  "Silver Sliver Edge-On Spiral Galaxy"),
    ("NGC253",  "Sculptor Starburst Galaxy"),
    ("NGC300",  "Sculptor Group Face-On Spiral"),
    ("NGC55",   "Sculptor Group Magellanic Barred Spiral"),
    ("NGC1365", "Great Barred Spiral Galaxy"),
    ("NGC5128", "Centaurus A Peculiar Radio Galaxy"),
    ("NGC4631", "Whale Interacting Edge-On Galaxy"),
    ("NGC4656", "Hockey Stick / Crowbar Interacting Galaxy"),
    ("NGC2403", "Caldwell 7 HII-Rich Spiral Galaxy"),
    ("NGC6946", "Fireworks Low-Latitude Face-On Spiral"),
    ("NGC2903", "Leo Barred Spiral Galaxy"),
    ("NGC3628", "Hamburger Galaxy (Leo Triplet)"),
    ("NGC4258", "M106 Seyfert Spiral (deduped against M106)"),
    ("NGC4559", "Koi Fish Spiral Galaxy"),
    ("NGC4725", "One-Armed Ringed Barred Spiral"),
    ("NGC5033", "Inclined Seyfert Spiral Galaxy"),
    ("NGC5907", "Splinter / Knife Edge-On Spiral"),
    ("NGC6744", "Milky Way Twin Southern Barred Spiral"),
    ("NGC7479", "Superman / Propeller Barred Spiral"),
    ("NGC7793", "Sculptor Group Flocculent Spiral"),
]

# Known high-Galactic-latitude (|b| >= 18 deg) non-galaxies (globular clusters, open clusters,
# planetary nebulae, asterisms) in ngc.csv that lack an object-type column in Siril's CSV.
KNOWN_HIGH_LAT_NON_GALAXY_NGCS: Set[str] = {
    "NGC104", "NGC188", "NGC272", "NGC288", "NGC362", "NGC1261", "NGC1360",
    "NGC1535", "NGC1662", "NGC1851", "NGC1904", "NGC1980", "NGC1981", "NGC2243",
    "NGC2392", "NGC2419", "NGC2420", "NGC2682", "NGC3201", "NGC3242", "NGC3587",
    "NGC4147", "NGC4153", "NGC4361", "NGC4372", "NGC4590", "NGC4833", "NGC5024",
    "NGC5053", "NGC5139", "NGC5272", "NGC5286", "NGC5466", "NGC5634", "NGC5694",
    "NGC5824", "NGC5834", "NGC5897", "NGC5904", "NGC5986", "NGC6093", "NGC6121",
    "NGC6171", "NGC6205", "NGC6210", "NGC6218", "NGC6229", "NGC6254", "NGC6266",
    "NGC6341", "NGC6397", "NGC6541", "NGC6543", "NGC6752", "NGC6809", "NGC6864",
    "NGC6934", "NGC6981", "NGC7009", "NGC7078", "NGC7089", "NGC7099", "NGC7293",
    "NGC7492", "NGC752",
}

# Priority train targets to receive co-registered Gaia DR3 flux-G maps (on top of all 27 test targets)
PRIORITY_GAIA_NAMES: List[str] = [
    "M31", "M33", "M51", "M63", "M64", "M74", "M81", "M82", "M83", "M87",
    "M101", "M104", "M106", "NGC1275", "NGC4889", "NGC1399", "NGC4038", "NGC7318",
    "NGC6027", "NGC7331", "NGC4565", "NGC891", "NGC253", "NGC55", "NGC1365",
    "NGC5128", "NGC4631", "NGC2403", "NGC6946", "NGC2903", "NGC3628", "NGC6744",
    "NGC404", "NGC1300", "NGC1566", "NGC1097", "NGC1316", "NGC4438",
]

_thread_local = threading.local()
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def parse_first_float(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    m = re.search(r"[-+]?\d*\.?\d+", val.strip())
    return float(m.group(0)) if m else None


def normalize_cat_id(raw: str) -> str:
    return re.sub(r"\s+", "", raw.strip()).upper().split("_")[0]


def compute_adaptive_fov(diameter_arcmin: float) -> float:
    return round(float(np.clip((float(diameter_arcmin) * 2.0) / 60.0, 0.14, 0.85)), 4)


def angular_sep_deg_vec(ra1_deg: float, dec1_deg: float, ra2_arr: np.ndarray, dec2_arr: np.ndarray) -> np.ndarray:
    """Fast vectorized great-circle angular separation in degrees (haversine formula)."""
    if ra2_arr.size == 0:
        return np.array([180.0], dtype=np.float64)
    r1 = math.radians(ra1_deg)
    d1 = math.radians(dec1_deg)
    r2 = np.radians(ra2_arr)
    d2 = np.radians(dec2_arr)
    dr = r2 - r1
    dd = d2 - d1
    a = np.sin(dd * 0.5) ** 2 + math.cos(d1) * np.cos(d2) * (np.sin(dr * 0.5) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return np.degrees(2.0 * np.arcsin(np.sqrt(a)))


def is_captcha_or_html_challenge(resp: requests.Response) -> bool:
    """Detect any HTML/CAPTCHA challenge; strictly abort without solving or bypassing."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        snippet = resp.text[:2048].lower()
        for marker in ("captcha", "turnstile", "verify you are human", "cf-challenge", "hcaptcha", "recaptcha"):
            if marker in snippet:
                return True
    return False


def load_catalog_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect_existing_nebula_cluster_coords(messier_rows: List[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gather coordinates of existing emission nebulae, planetary nebulae, open clusters,
    and globular clusters so bright NGC galaxy selection stays well clear of them.
    """
    messier_gal_set = set(MESSIER_GALAXIES_ORDERED)
    ras: List[float] = []
    decs: List[float] = []

    # 1. All 70 non-galaxy Messier objects (globulars, open clusters, emission/planetary nebulae)
    for row in messier_rows:
        mname = row["name"].strip().upper()
        if mname in messier_gal_set:
            continue
        ra = parse_first_float(row.get("ra"))
        dec = parse_first_float(row.get("dec"))
        if ra is not None and dec is not None:
            ras.append(ra)
            decs.append(dec)

    # 2. All Sharpless HII emission nebulae in sh2.csv
    if SH2_CSV.exists():
        for row in load_catalog_rows(SH2_CSV):
            ra = parse_first_float(row.get("ra"))
            dec = parse_first_float(row.get("dec"))
            if ra is not None and dec is not None:
                ras.append(ra)
                decs.append(dec)

    # 3. Existing downloaded nebula manifests (read-only)
    manifest_candidates = [
        ROOT_DIR / "datasets" / "nebulae_60" / "north_batch" / "manifest_north.json",
        ROOT_DIR / "datasets" / "nebulae_60" / "south_pn_batch" / "manifest_south.json",
        ROOT_DIR / "datasets" / "wide_scale" / "sharpless_hii" / "manifest_sharpless.json",
    ]
    for mf in manifest_candidates:
        if mf.exists():
            try:
                doc = json.loads(mf.read_text(encoding="utf-8"))
                for tgt in doc.get("targets", []):
                    ra = tgt.get("ra_deg")
                    dec = tgt.get("dec_deg")
                    if ra is not None and dec is not None:
                        ras.append(float(ra))
                        decs.append(float(dec))
            except Exception:
                pass

    return np.asarray(ras, dtype=np.float64), np.asarray(decs, dtype=np.float64)


def curate_160_galaxies() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Parse Siril's messier.csv and ngc.csv to build 160 distinct Galaxies & Galaxy Clusters,
    assigning adaptive FOV, held-out test split (every 6th target = 27 test, 133 train),
    and 50 Gaia DR3 flux-G co-registration flags.
    """
    messier_rows = load_catalog_rows(MESSIER_CSV)
    ngc_rows = load_catalog_rows(NGC_CSV)

    excl_ra, excl_dec = collect_existing_nebula_cluster_coords(messier_rows)

    messier_by_name: Dict[str, Dict[str, str]] = {
        r["name"].strip().upper(): r for r in messier_rows
    }
    ngc_by_exact: Dict[str, Dict[str, str]] = {
        r["name"].strip().upper(): r for r in ngc_rows
    }

    selected: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    used_aliases: Set[str] = set()

    def register_target(
        name: str,
        ra: float,
        dec: float,
        diameter_arcmin: float,
        mag: float,
        alias: str,
        category: str,
        min_mutual_sep_deg: float = 0.02,
    ) -> bool:
        norm_name = normalize_cat_id(name)
        if norm_name in used_ids or norm_name in used_aliases:
            return False

        alias_tokens = {
            normalize_cat_id(tok)
            for tok in re.split(r"[/,;]", alias)
            if tok.strip()
        }
        if any(tok in used_ids for tok in alias_tokens if tok.startswith(("M", "NGC"))):
            return False

        if selected:
            sel_ra = np.asarray([t["ra_deg"] for t in selected], dtype=np.float64)
            sel_dec = np.asarray([t["dec_deg"] for t in selected], dtype=np.float64)
            min_sep = float(np.min(angular_sep_deg_vec(ra, dec, sel_ra, sel_dec)))
            if min_sep < min_mutual_sep_deg:
                return False

        sep_excl = float(np.min(angular_sep_deg_vec(ra, dec, excl_ra, excl_dec)))
        fov_deg = compute_adaptive_fov(diameter_arcmin)

        selected.append(
            {
                "id": norm_name,
                "name": norm_name,
                "category": category,
                "alias": alias.strip(),
                "ra_deg": round(float(ra), 6),
                "dec_deg": round(float(dec), 6),
                "diameter_arcmin": round(float(diameter_arcmin), 3),
                "mag": round(float(mag), 2),
                "fov_deg": fov_deg,
                "min_sep_existing_nebulae_deg": round(sep_excl, 4),
            }
        )
        used_ids.add(norm_name)
        for tok in alias_tokens:
            if tok.startswith(("M", "NGC")):
                used_aliases.add(tok)
        return True

    # Tier 1: All 40 Messier Galaxies from messier.csv
    messier_added = 0
    for m_id in MESSIER_GALAXIES_ORDERED:
        row = messier_by_name.get(m_id)
        if row is None:
            raise RuntimeError(f"Missing {m_id} in {MESSIER_CSV}")
        ra = parse_first_float(row.get("ra"))
        dec = parse_first_float(row.get("dec"))
        diam = parse_first_float(row.get("diameter"))
        mag = parse_first_float(row.get("mag"))
        if None in (ra, dec, diam, mag):
            raise RuntimeError(f"Incomplete catalogue fields for {m_id}: {row}")
        alias = row.get("alias", "").strip()
        if register_target(m_id, ra, dec, diam, mag, alias, "messier_galaxy", min_mutual_sep_deg=0.05):
            messier_added += 1

    # Tier 2: Famous Galaxy Clusters & Interacting Groups from ngc.csv
    famous_added = 0
    famous_deduped_against_messier = 0
    for ngc_id, label in FAMOUS_CLUSTERS_AND_GROUPS:
        row = ngc_by_exact.get(ngc_id)
        if row is None and ngc_id == "NGC7318":
            # In Siril's ngc.csv, Stephan's Quintet core is split into NGC7318A and NGC7318B
            r_a = ngc_by_exact.get("NGC7318A")
            r_b = ngc_by_exact.get("NGC7318B")
            if r_a is None or r_b is None:
                raise RuntimeError("Missing NGC7318A/NGC7318B in ngc.csv")
            ra = 0.5 * (float(r_a["ra"]) + float(r_b["ra"]))
            dec = 0.5 * (float(r_a["dec"]) + float(r_b["dec"]))
            diam = float(r_a["diameter"]) + float(r_b["diameter"])
            mag = min(float(r_a["mag"]), float(r_b["mag"]))
            raw_alias = f"{label}/NGC7318A/NGC7318B"
        else:
            if row is None:
                raise RuntimeError(f"Missing famous galaxy/cluster {ngc_id} in {NGC_CSV}")
            ra = parse_first_float(row.get("ra"))
            dec = parse_first_float(row.get("dec"))
            diam = parse_first_float(row.get("diameter"))
            mag = parse_first_float(row.get("mag"))
            cat_alias = row.get("alias", "").strip()
            raw_alias = f"{label}/{cat_alias}" if cat_alias else label

        if None in (ra, dec, diam, mag):
            raise RuntimeError(f"Incomplete catalogue fields for {ngc_id}")

        if register_target(ngc_id, ra, dec, diam, mag, raw_alias, "famous_cluster_or_group", min_mutual_sep_deg=0.05):
            famous_added += 1
        else:
            famous_deduped_against_messier += 1

    # Tier 3: Top bright (mag <= 11.2, 2.5 <= diameter <= 30.0 arcmin) NGC Galaxies from ngc.csv
    bright_pool: List[Tuple[float, str, float, float, float, str]] = []
    for row in ngc_rows:
        raw_name = row.get("name", "").strip().upper()
        norm_name = normalize_cat_id(raw_name)
        if not (norm_name.startswith("NGC") and norm_name[3:].isdigit()):
            continue
        if norm_name in KNOWN_HIGH_LAT_NON_GALAXY_NGCS:
            continue
        ra = parse_first_float(row.get("ra"))
        dec = parse_first_float(row.get("dec"))
        diam = parse_first_float(row.get("diameter"))
        mag = parse_first_float(row.get("mag"))
        if None in (ra, dec, diam, mag):
            continue
        if not (mag <= 11.2 and 2.5 <= diam <= 30.0):
            continue
        # Exclude LMC and SMC intra-cloud star clusters & HII regions
        if (62.0 <= ra <= 96.0 and -75.0 <= dec <= -63.0) or (5.0 <= ra <= 25.0 and -76.0 <= dec <= -69.0):
            continue
        bright_pool.append((mag, norm_name, ra, dec, diam, row.get("alias", "").strip()))

    # Vectorized Galactic latitude calculation so |b| >= 20 deg cleanly eliminates Galactic plane clusters/nebulae
    pool_coords = SkyCoord(
        ra=np.asarray([p[2] for p in bright_pool], dtype=np.float64) * u.deg,
        dec=np.asarray([p[3] for p in bright_pool], dtype=np.float64) * u.deg,
        frame="icrs",
    )
    pool_gal_b = np.asarray(pool_coords.galactic.b.deg, dtype=np.float64)

    high_b_candidates: List[Tuple[float, str, float, float, float, str]] = []
    for cand, gb in zip(bright_pool, pool_gal_b):
        if abs(float(gb)) < 20.0:
            continue
        # Exclude anything within 0.50 deg of existing emission nebulae or star clusters
        min_neb_sep = float(np.min(angular_sep_deg_vec(cand[2], cand[3], excl_ra, excl_dec)))
        if min_neb_sep < 0.50:
            continue
        high_b_candidates.append(cand)

    # Sort brightest first (ascending magnitude, deterministic tie-break by integer NGC number)
    high_b_candidates.sort(key=lambda x: (x[0], int(x[1][3:])))

    bright_ngc_added = 0
    for mag, norm_name, ra, dec, diam, alias in high_b_candidates:
        if len(selected) >= TARGET_TOTAL:
            break
        if register_target(
            norm_name,
            ra,
            dec,
            diam,
            mag,
            alias,
            "bright_ngc_galaxy",
            min_mutual_sep_deg=0.20,
        ):
            bright_ngc_added += 1

    if len(selected) != TARGET_TOTAL:
        raise RuntimeError(f"Expected {TARGET_TOTAL} curated galaxy targets, got {len(selected)}")

    # Compute exact Galactic (l, b) for all 160 selected targets
    final_sc = SkyCoord(
        ra=np.asarray([t["ra_deg"] for t in selected], dtype=np.float64) * u.deg,
        dec=np.asarray([t["dec_deg"] for t in selected], dtype=np.float64) * u.deg,
        frame="icrs",
    )
    gal_l_arr = np.asarray(final_sc.galactic.l.deg, dtype=np.float64)
    gal_b_arr = np.asarray(final_sc.galactic.b.deg, dtype=np.float64)

    # Assign 1-based index and train/test split:
    # Every 6th target (0-based idx % 6 == 0 -> indices 0, 6, ..., 156 = 27 targets) is strictly held out as "test"
    test_count = 0
    for idx0, tgt in enumerate(selected):
        tgt["index"] = idx0 + 1
        tgt["gal_l_deg"] = round(float(gal_l_arr[idx0]), 4)
        tgt["gal_b_deg"] = round(float(gal_b_arr[idx0]), 4)
        if idx0 % 6 == 0:
            tgt["split"] = "test"
            test_count += 1
        else:
            tgt["split"] = "train"
        tgt["has_gaia_g"] = False

    if test_count != 27:
        raise RuntimeError(f"Expected exactly 27 test targets, got {test_count}")

    # Select exactly 50 targets for co-registered Official ESA Gaia DR3 flux-G download:
    #   1) All 27 held-out "test" targets (for benchmark foreground star vs galaxy HII/nucleus evaluation)
    #   2) 23 priority/diverse "train" targets
    gaia_selected_ids: Set[str] = set()
    for tgt in selected:
        if tgt["split"] == "test":
            tgt["has_gaia_g"] = True
            gaia_selected_ids.add(tgt["id"])

    by_id = {t["id"]: t for t in selected}
    for pname in PRIORITY_GAIA_NAMES:
        if len(gaia_selected_ids) >= GAIA_TARGET_TOTAL:
            break
        if pname in by_id and not by_id[pname]["has_gaia_g"]:
            by_id[pname]["has_gaia_g"] = True
            gaia_selected_ids.add(pname)

    for tgt in selected:
        if len(gaia_selected_ids) >= GAIA_TARGET_TOTAL:
            break
        if not tgt["has_gaia_g"]:
            tgt["has_gaia_g"] = True
            gaia_selected_ids.add(tgt["id"])

    if len(gaia_selected_ids) != GAIA_TARGET_TOTAL:
        raise RuntimeError(f"Expected {GAIA_TARGET_TOTAL} Gaia DR3 targets, got {len(gaia_selected_ids)}")

    # Compute minimum pairwise separation across all 160 targets
    all_ra = np.asarray([t["ra_deg"] for t in selected], dtype=np.float64)
    all_dec = np.asarray([t["dec_deg"] for t in selected], dtype=np.float64)
    min_mutual = 180.0
    for i in range(len(selected)):
        seps = angular_sep_deg_vec(all_ra[i], all_dec[i], all_ra, all_dec)
        seps[i] = 180.0
        min_mutual = min(min_mutual, float(np.min(seps)))

    curation_meta = {
        "messier_csv": str(MESSIER_CSV),
        "ngc_csv": str(NGC_CSV),
        "messier_galaxies_count": messier_added,
        "famous_clusters_and_groups_count": famous_added,
        "famous_deduped_against_messier_count": famous_deduped_against_messier,
        "bright_ngc_galaxies_count": bright_ngc_added,
        "high_lat_pool_available": len(high_b_candidates),
        "total_distinct_targets": len(selected),
        "train_targets": len(selected) - test_count,
        "test_targets": test_count,
        "gaia_dr3_flux_g_targets": len(gaia_selected_ids),
        "min_mutual_separation_deg": round(min_mutual, 4),
    }
    return selected, curation_meta


def get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {
                "User-Agent": "Wide-Scale-Galaxies-SirilSuite/1.0 (Astropy; Extragalactic-Research)"
            }
        )
        _thread_local.session = sess
    return sess


def build_hips2fits_url(
    endpoint: str,
    hips_id: str,
    ra: float,
    dec: float,
    fov: float,
    size: int = IMAGE_SIZE,
) -> str:
    hips_enc = quote(hips_id, safe="/")
    return (
        f"{endpoint}?hips={hips_enc}&width={size}&height={size}"
        f"&fov={fov}&projection=TAN&coordsys=icrs&ra={ra}&dec={dec}&format=fits"
    )


def build_skyview_url(survey: str, ra: float, dec: float, fov: float, size: int = IMAGE_SIZE) -> str:
    return (
        f"{NASA_SKYVIEW_ENDPOINT}?Position={ra},{dec}"
        f"&Survey={survey}&Pixels={size}&Size={fov}&Projection=Tan&Coordinates=ICRS&Return=FITS"
    )


def fetch_fits_bytes(url: str, max_retries: int = 3) -> Optional[bytes]:
    """
    Fetch raw FITS bytes with timeout=20s and exponential jittered backoff.
    Strictly detects and refuses any CAPTCHA / anti-bot HTML gate without bypassing.
    """
    sess = get_session()
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=REQUEST_TIMEOUT)
            if is_captcha_or_html_challenge(resp):
                log(f"[WARN] HTML/CAPTCHA challenge encountered on {url}; aborting endpoint cleanly.")
                return None
            if resp.status_code == 200 and len(resp.content) >= 2880:
                head = resp.content[:80].lstrip()
                if head.startswith(b"SIMPLE"):
                    return resp.content
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = 1.1 * (attempt + 1) + random.uniform(0.1, 0.5)
                time.sleep(wait_s)
                continue
            return None
        except requests.RequestException:
            if attempt < max_retries - 1:
                wait_s = 1.1 * (attempt + 1) + random.uniform(0.1, 0.5)
                time.sleep(wait_s)
    return None


def parse_2d_fits_bytes(raw_bytes: bytes) -> Optional[Tuple[np.ndarray, fits.Header]]:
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
    Replace any NaN/Inf pixels (e.g. PanSTARRS chip seams) with smooth 2D local sky median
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
    indices = ndimage.distance_transform_edt(
        bad_mask, return_distances=False, return_indices=True
    )
    nearest_filled = out[tuple(indices)]
    local_med = ndimage.median_filter(nearest_filled, size=kernel_size, mode="nearest")
    out[bad_mask] = local_med[bad_mask]

    still_bad = ~np.isfinite(out)
    if np.any(still_bad):
        out[still_bad] = global_med
    return out.astype(np.float32), n_bad


def verify_saved_fits(
    out_path: Path,
    survey_name: str,
    nans_replaced: int = 0,
    raw_valid_fraction: float = 1.0,
    is_gaia_sparse: bool = False,
) -> Dict[str, Any]:
    """Re-open saved FITS from disk with astropy.io.fits and verify 384x384 NaN-free float32 data."""
    if not out_path.exists() or out_path.stat().st_size < 2880:
        raise RuntimeError(f"Saved FITS missing or truncated: {out_path}")

    with fits.open(out_path, memmap=False) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
        if data is None or data.ndim != 2:
            raise RuntimeError(f"Invalid FITS dimensionality in {out_path}")
        if int(hdr.get("BITPIX", 0)) != -32:
            raise RuntimeError(f"Expected BITPIX=-32 (float32) in {out_path}, got {hdr.get('BITPIX')}")
        arr = np.asarray(data, dtype=np.float32)
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"Unexpected shape {arr.shape} in {out_path}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values found on disk in {out_path}")

        std_val = float(np.std(arr))
        nonzero_count = int(np.count_nonzero(arr))
        nonzero_frac = float(nonzero_count / arr.size)

        if is_gaia_sparse:
            if nonzero_count < 3 or float(np.max(arr)) <= 0.0 or std_val <= 0.0:
                raise RuntimeError(f"Degenerate/empty Gaia DR3 flux-G map in {out_path}")
        else:
            if std_val <= 1e-6:
                raise RuntimeError(f"Zero-variance galaxy FITS in {out_path} (std={std_val})")
            if nonzero_frac < 0.70:
                raise RuntimeError(f"Insufficient non-zero coverage ({nonzero_frac:.3f}) in {out_path}")

        rec_survey = str(hdr.get("SURVEY", survey_name))
        rec_nanfill = int(hdr.get("NANFILL", nans_replaced))
        rec_raw_valid = float(hdr.get("RAWVALID", raw_valid_fraction))

        return {
            "filename": out_path.name,
            "path": str(out_path),
            "survey": rec_survey,
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": "float32",
            "file_size_bytes": int(out_path.stat().st_size),
            "raw_valid_fraction": round(rec_raw_valid, 6),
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
    is_gaia_sparse: bool = False,
) -> Dict[str, Any]:
    hdr = header.copy()
    for key in ("BSCALE", "BZERO", "BLANK"):
        if key in hdr:
            del hdr[key]

    hdr["OBJECT"] = (target_name[:68], "Extragalactic target identifier")
    hdr["SURVEY"] = (survey_name[:68], "Source astronomical HiPS survey")
    hdr["RA_ICRS"] = (float(ra), "Target center RA (deg, ICRS)")
    hdr["DEC_ICRS"] = (float(dec), "Target center Dec (deg, ICRS)")
    hdr["FOV_DEG"] = (float(fov), "Cutout field of view (deg)")
    hdr["NANFILL"] = (int(nans_replaced), "Non-finite pixels cleaned")
    hdr["RAWVALID"] = (round(float(raw_valid_fraction), 6), "Raw finite pixel fraction")

    tmp_path = out_path.with_suffix(f".{threading.get_ident()}.fits.part")
    hdu = fits.PrimaryHDU(data=np.asarray(clean_data, dtype=np.float32), header=hdr)
    hdu.writeto(tmp_path, overwrite=True)
    os.replace(tmp_path, out_path)

    return verify_saved_fits(
        out_path=out_path,
        survey_name=survey_name,
        nans_replaced=nans_replaced,
        raw_valid_fraction=raw_valid_fraction,
        is_gaia_sparse=is_gaia_sparse,
    )


def download_galaxy_fits(target: Dict[str, Any]) -> Dict[str, Any]:
    """
    Download <name>_galaxy.fits (384x384 float32 TAN ICRS):
      1. If dec > -28 deg: try CDS/P/PanSTARRS/DR1/r first; keep if valid finite coverage >= 0.80
         and nanstd > 1e-6.
      2. Fallback to CDS/P/DSS2/red (with secondary CDS mirror and NASA SkyView DSS2+Red backup).
    """
    name = target["name"]
    ra = target["ra_deg"]
    dec = target["dec_deg"]
    fov = target["fov_deg"]
    out_path = OUT_DIR / f"{name}_galaxy.fits"

    if out_path.exists():
        try:
            cached = verify_saved_fits(out_path, "cached", is_gaia_sparse=False)
            cached["is_panstarrs_dr1_r"] = "PanSTARRS" in cached["survey"]
            return cached
        except Exception:
            pass

    # Step 1: High-resolution PanSTARRS DR1 r-band for dec > -28 deg
    if dec > -28.0:
        for ep in CDS_HIPS2FITS_ENDPOINTS:
            ps_url = build_hips2fits_url(ep, PANSTARRS_HIPS, ra, dec, fov)
            raw_bytes = fetch_fits_bytes(ps_url, max_retries=2)
            if raw_bytes is None:
                continue
            parsed = parse_2d_fits_bytes(raw_bytes)
            if parsed is None:
                continue
            arr, hdr = parsed
            if arr.shape == (IMAGE_SIZE, IMAGE_SIZE):
                fin_mask = np.isfinite(arr)
                fin_frac = float(np.mean(fin_mask))
                nz_frac = float(np.mean(fin_mask & (arr != 0.0)))
                std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
                if fin_frac >= 0.80 and nz_frac >= 0.75 and std_val > 1e-6:
                    clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
                    info = save_and_verify_fits(
                        out_path=out_path,
                        clean_data=clean_arr,
                        header=hdr,
                        target_name=name,
                        survey_name=PANSTARRS_HIPS,
                        ra=ra,
                        dec=dec,
                        fov=fov,
                        nans_replaced=n_filled,
                        raw_valid_fraction=fin_frac,
                        is_gaia_sparse=False,
                    )
                    info["is_panstarrs_dr1_r"] = True
                    info["source_url"] = ps_url
                    return info
            # Valid FITS returned with <80% coverage -> move immediately to DSS2/red fallback
            break

    # Step 2: All-sky CDS/P/DSS2/red fallback
    fallback_candidates = [
        (DSS2_RED_HIPS, build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], DSS2_RED_HIPS, ra, dec, fov)),
        (DSS2_RED_HIPS, build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[1], DSS2_RED_HIPS, ra, dec, fov)),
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
        fin_frac = float(np.mean(fin_mask))
        nz_frac = float(np.mean(fin_mask & (arr != 0.0)))
        std_val = float(np.nanstd(arr)) if np.any(fin_mask) else 0.0
        if fin_frac >= 0.80 and nz_frac >= 0.75 and std_val > 1e-6:
            clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_arr,
                header=hdr,
                target_name=name,
                survey_name=survey_label,
                ra=ra,
                dec=dec,
                fov=fov,
                nans_replaced=n_filled,
                raw_valid_fraction=fin_frac,
                is_gaia_sparse=False,
            )
            info["is_panstarrs_dr1_r"] = False
            info["source_url"] = url
            return info

    raise RuntimeError(f"Failed to download valid galaxy FITS for {name} (ra={ra}, dec={dec})")


def download_gaia_g_fits(target: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Download co-registered Official ESA Gaia DR3 flux-G FITS (<name>_gaia_g.fits)
    at identical (ra, dec, fov, 384x384, TAN) for the 50 selected targets.
    """
    if not target.get("has_gaia_g", False):
        return None

    name = target["name"]
    ra = target["ra_deg"]
    dec = target["dec_deg"]
    fov = target["fov_deg"]
    out_path = OUT_DIR / f"{name}_gaia_g.fits"

    if out_path.exists():
        try:
            return verify_saved_fits(out_path, GAIA_G_HIPS, is_gaia_sparse=True)
        except Exception:
            pass

    for ep in CDS_HIPS2FITS_ENDPOINTS:
        url = build_hips2fits_url(ep, GAIA_G_HIPS, ra, dec, fov)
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
        n_bad = int(np.sum(~fin_mask))
        clean_arr = np.where(fin_mask, arr, 0.0).astype(np.float32)
        clean_arr = np.maximum(clean_arr, 0.0).astype(np.float32)
        star_px = int(np.count_nonzero(clean_arr))
        std_val = float(np.std(clean_arr))
        if fin_frac >= 0.80 and star_px >= 3 and std_val > 0.0:
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_arr,
                header=hdr,
                target_name=name,
                survey_name=GAIA_G_HIPS,
                ra=ra,
                dec=dec,
                fov=fov,
                nans_replaced=n_bad,
                raw_valid_fraction=fin_frac,
                is_gaia_sparse=True,
            )
            info["source_url"] = url
            return info

    raise RuntimeError(f"Failed to download Gaia DR3 flux-G FITS for {name}")


def process_single_target(target: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    idx = target["index"]
    name = target["name"]

    gal_info = download_galaxy_fits(target)
    gaia_info = download_gaia_g_fits(target)
    dt = time.perf_counter() - t0

    gaia_tag = f" | gaia_g=OK(px={gaia_info['nonzero_pixels']})" if gaia_info else ""
    log(
        f"[{idx:03d}/{TARGET_TOTAL}] {name:8s} ({target['split']:5s}, fov={target['fov_deg']:.3f}d): "
        f"{gal_info['survey']} (std={gal_info['stats']['std']:.3f}){gaia_tag} [{dt:.1f}s]"
    )

    out_entry = dict(target)
    out_entry["projection"] = "TAN"
    out_entry["coordsys"] = "ICRS"
    out_entry["resolution"] = [IMAGE_SIZE, IMAGE_SIZE]
    out_entry["elapsed_sec"] = round(dt, 2)
    out_entry["galaxy_fits"] = gal_info
    out_entry["gaia_g_fits"] = gaia_info
    return out_entry


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("=== Wide-Scale Galaxies & Galaxy Clusters (160 Master Frames + 50 Gaia DR3 flux-G) ===")
    log(f"Temp/Cache dir   : {TMP_DIR}")
    log(f"Output directory : {OUT_DIR}")

    targets, curation_meta = curate_160_galaxies()
    log(
        f"Curated targets  : {len(targets)} "
        f"(Messier={curation_meta['messier_galaxies_count']}, "
        f"Famous={curation_meta['famous_clusters_and_groups_count']}, "
        f"BrightNGC={curation_meta['bright_ngc_galaxies_count']}) | "
        f"train={curation_meta['train_targets']}, test={curation_meta['test_targets']}, "
        f"gaia_g={curation_meta['gaia_dr3_flux_g_targets']}"
    )

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    errors: List[str] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {pool.submit(process_single_target, tgt): tgt for tgt in targets}
        for fut in as_completed(future_map):
            tgt = future_map[fut]
            try:
                res = fut.result()
                results_by_idx[tgt["index"]] = res
            except Exception as exc:
                msg = f"Target {tgt['name']} (#{tgt['index']}) failed: {exc}"
                log(f"[ERROR] {msg}")
                errors.append(msg)

    ordered_targets = [results_by_idx[i] for i in sorted(results_by_idx.keys())]

    # Independent disk-level astropy.io.fits verification across all ~210 saved FITS files
    verified_galaxy_count = 0
    panstarrs_count = 0
    dss2_count = 0
    verified_gaia_g_count = 0
    train_count = 0
    test_count = 0
    train_gaia_count = 0
    test_gaia_count = 0
    corrupt_files: List[str] = []

    for item in ordered_targets:
        if item["split"] == "test":
            test_count += 1
        else:
            train_count += 1

        gal = item.get("galaxy_fits")
        if gal:
            try:
                chk = verify_saved_fits(Path(gal["path"]), gal["survey"], is_gaia_sparse=False)
                verified_galaxy_count += 1
                if "PanSTARRS" in chk["survey"]:
                    panstarrs_count += 1
                else:
                    dss2_count += 1
            except Exception as exc:
                corrupt_files.append(f"{gal.get('filename')}: {exc}")

        gaia = item.get("gaia_g_fits")
        if gaia:
            try:
                verify_saved_fits(Path(gaia["path"]), gaia["survey"], is_gaia_sparse=True)
                verified_gaia_g_count += 1
                if item["split"] == "test":
                    test_gaia_count += 1
                else:
                    train_gaia_count += 1
            except Exception as exc:
                corrupt_files.append(f"{gaia.get('filename')}: {exc}")

    # Also verify no orphan/corrupt .fits exists in OUT_DIR
    disk_fits_files = sorted(OUT_DIR.glob("*.fits"))
    for fp in disk_fits_files:
        try:
            is_gaia = fp.name.endswith("_gaia_g.fits")
            verify_saved_fits(fp, "disk_audit", is_gaia_sparse=is_gaia)
        except Exception as exc:
            corrupt_files.append(f"{fp.name}: {exc}")

    total_verified_fits = verified_galaxy_count + verified_gaia_g_count
    elapsed_s = time.perf_counter() - t_start

    manifest = {
        "batch": "wide_scale_galaxies_clusters",
        "description": (
            "160 Distinct Galaxies & Galaxy Clusters (384x384 float32 TAN ICRS, adaptive FOV 0.14-0.85 deg) "
            "+ 50 Co-Registered Official ESA Gaia DR3 flux-G FITS (27 held-out test, 133 train)"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_sources": [str(MESSIER_CSV), str(NGC_CSV)],
        "output_dir": str(OUT_DIR),
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE],
        "fov_rule": "clip((diameter_arcmin * 2.0) / 60.0, 0.14, 0.85)",
        "projection": "TAN",
        "coordsys": "ICRS",
        "elapsed_seconds": round(elapsed_s, 2),
        "selection_metadata": curation_meta,
        "summary": {
            "requested_targets": TARGET_TOTAL,
            "completed_targets": len(ordered_targets),
            "train_targets": train_count,
            "test_targets": test_count,
            "verified_galaxy_fits": verified_galaxy_count,
            "panstarrs_dr1_r_count": panstarrs_count,
            "dss2_red_fallback_count": dss2_count,
            "verified_gaia_dr3_g_fits": verified_gaia_g_count,
            "train_gaia_dr3_g_count": train_gaia_count,
            "test_gaia_dr3_g_count": test_gaia_count,
            "total_verified_fits_files": total_verified_fits,
            "disk_fits_file_count": len(disk_fits_files),
            "corrupt_files": corrupt_files,
            "errors": errors,
        },
        "targets": ordered_targets,
    }

    tmp_manifest = MANIFEST_PATH.with_suffix(".json.part")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, MANIFEST_PATH)

    log("\n=== Final Wide-Scale Galaxies & Galaxy Clusters Verification Summary ===")
    log(f"Manifest written            : {MANIFEST_PATH}")
    log(f"Completed Distinct Targets  : {len(ordered_targets)}/{TARGET_TOTAL} (train={train_count}, test={test_count})")
    log(
        f"Verified Galaxy FITS        : {verified_galaxy_count}/{TARGET_TOTAL} "
        f"(PanSTARRS DR1 r: {panstarrs_count}, DSS2 Red: {dss2_count})"
    )
    log(
        f"Verified Gaia DR3 flux-G    : {verified_gaia_g_count}/{GAIA_TARGET_TOTAL} "
        f"(train={train_gaia_count}, test={test_gaia_count})"
    )
    log(f"Total Verified FITS on Disk : {total_verified_fits} (disk count={len(disk_fits_files)})")
    log(f"Corrupt Files / Errors      : {len(corrupt_files)} corrupt, {len(errors)} errors")
    log(f"Elapsed Wall Time           : {elapsed_s:.1f}s")

    if (
        verified_galaxy_count != TARGET_TOTAL
        or verified_gaia_g_count != GAIA_TARGET_TOTAL
        or test_count != 27
        or train_count != 133
        or corrupt_files
        or errors
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
