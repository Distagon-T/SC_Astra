#!/usr/bin/env python3
r"""
Parallel Southern, Cygnus Veil, Supernova Remnant & Planetary Nebulae + Official ESA Gaia DR3 Downloader
(Targets 33-64 -> E:\myAstraAddon\datasets\nebulae_60\south_pn_batch\).

Features:
  - Enforces strict E:\ temp/cache isolation (zero writes to C:\).
  - Downloads 32 distinct Southern Galactic plane, Cygnus Veil, SNR, Wolf-Rayet, and Planetary Nebula
    targets (S33..S64) at exact 512x512 TAN ICRS WCS framing.
  - Primary Nebula FITS (<id>_nebula.fits):
      * For dec < 0: first attempts real 656.3nm H-alpha narrowband via CDS VPHAS+ DR4 (CDS/P/VPHAS/DR4/Halpha),
        requiring finite_fraction > 0.65 and nanstd > 1e-6.
      * Falls back (or for dec >= 0) to CDS/P/DSS2/red with NASA SkyView (Survey=DSS2+Red) as backup.
  - OIII Blue Channel FITS (<id>_oiii_blue.fits):
      * For OIII-rich Planetary Nebulae, Wolf-Rayet bubbles, and SNR shells, also fetches co-registered
        512x512 CDS/P/DSS2/blue with NASA SkyView (Survey=DSS2+Blue) backup.
  - Co-Registered Official ESA Gaia DR3 Stellar Flux FITS (<id>_gaia_g.fits & <id>_gaia_bp.fits):
      * Fetches CDS/P/DM/flux-G/I/355/gaiadr3 for all 32 targets (and CDS/P/DM/flux-Bp/I/355/gaiadr3
        for OIII-rich targets) at the exact same (ra, dec, fov, width=512, height=512, projection=TAN).
  - Verifies every saved .fits file on disk via astropy.io.fits and writes manifest_south.json.
"""

from __future__ import annotations

import os
import sys
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce strict disk rule BEFORE importing astropy/requests/numpy so zero temp/cache touches C:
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


OUT_DIR = ROOT_DIR / "datasets" / "nebulae_60" / "south_pn_batch"
MANIFEST_PATH = OUT_DIR / "manifest_south.json"

CDS_HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
NASA_SKYVIEW_URL = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"

USER_AGENT = "AstraNarrowbandSuite-DatasetBuilder/2.0 (Astropy; Educational/Open-Science)"
REQUEST_TIMEOUT_SEC = 25
MAX_WORKERS = 6
PIXELS = 512


@dataclass(frozen=True)
class NebulaTarget:
    index: int
    target_id: str
    ra: float
    dec: float
    fov: float
    oiii_rich: bool
    category: str


TARGETS_33_64: List[NebulaTarget] = [
    NebulaTarget(33, "S33_M16_Eagle_Nebula", 274.700, -13.807, 0.55, False, "Southern_HII"),
    NebulaTarget(34, "S34_M17_Omega_Swan_Nebula", 275.196, -16.172, 0.55, False, "Southern_HII"),
    NebulaTarget(35, "S35_M8_Lagoon_Nebula", 270.920, -24.380, 0.75, False, "Southern_HII"),
    NebulaTarget(36, "S36_M20_Trifid_Nebula", 270.600, -23.030, 0.45, False, "Southern_HII"),
    NebulaTarget(37, "S37_NGC6960_Western_Veil_WitchBroom", 311.425, 30.715, 0.75, True, "SNR_OIII_Shell"),
    NebulaTarget(38, "S38_NGC6992_Eastern_Veil", 314.050, 31.720, 0.75, True, "SNR_OIII_Shell"),
    NebulaTarget(39, "S39_NGC6979_Pickerings_Triangle", 312.600, 32.020, 0.65, True, "SNR_OIII_Shell"),
    NebulaTarget(40, "S40_M27_Dumbbell_Nebula", 299.901, 22.721, 0.25, True, "Planetary_Nebula"),
    NebulaTarget(41, "S41_M57_Ring_Nebula", 283.396, 33.029, 0.10, True, "Planetary_Nebula"),
    NebulaTarget(42, "S42_M76_Little_Dumbbell", 25.582, 51.575, 0.15, True, "Planetary_Nebula"),
    NebulaTarget(43, "S43_M97_Owl_Nebula", 168.699, 55.019, 0.15, True, "Planetary_Nebula"),
    NebulaTarget(44, "S44_NGC7293_Helix_Nebula", 337.411, -20.837, 0.48, True, "Planetary_Nebula"),
    NebulaTarget(45, "S45_NGC6543_CatsEye_Nebula", 269.639, 66.633, 0.12, True, "Planetary_Nebula"),
    NebulaTarget(46, "S46_NGC2392_Eskimo_Nebula", 112.295, 20.912, 0.10, True, "Planetary_Nebula"),
    NebulaTarget(47, "S47_NGC6826_Blinking_Planetary", 296.201, 50.525, 0.10, True, "Planetary_Nebula"),
    NebulaTarget(48, "S48_NGC7009_Saturn_Nebula", 316.045, -11.363, 0.10, True, "Planetary_Nebula"),
    NebulaTarget(49, "S49_NGC6302_Butterfly_Bug_Nebula", 258.434, -37.103, 0.15, True, "Planetary_Nebula"),
    NebulaTarget(50, "S50_NGC2359_Thors_Helmet", 109.640, -13.260, 0.35, True, "WolfRayet_OIII_Shell"),
    NebulaTarget(51, "S51_Sh2_308_DolphinHead_OIII_Bubble", 103.550, -23.930, 0.75, True, "WolfRayet_OIII_Shell"),
    NebulaTarget(52, "S52_IC2177_Seagull_Nebula", 106.280, -10.450, 0.90, False, "Southern_HII"),
    NebulaTarget(53, "S53_Sh2_240_Simeis147_Spaghetti_SNR", 85.250, 28.000, 1.10, True, "SNR_OIII_Shell"),
    NebulaTarget(54, "S54_Sh2_86_NGC6820_Pillars", 295.790, 23.090, 0.55, False, "Galactic_HII"),
    NebulaTarget(55, "S55_Sh2_261_Lowers_Nebula", 92.220, 15.800, 0.65, False, "Galactic_HII"),
    NebulaTarget(56, "S56_NGC3372_Eta_Carinae_Nebula", 161.265, -59.867, 0.85, False, "Southern_HII"),
    NebulaTarget(57, "S57_NGC3576_StatueOfLiberty_Nebula", 167.980, -61.310, 0.45, False, "Southern_HII"),
    NebulaTarget(58, "S58_IC2944_RunningChicken_LambdaCen", 174.150, -63.020, 0.75, False, "Southern_HII"),
    NebulaTarget(59, "S59_NGC2070_Tarantula_30Doradus", 84.676, -69.101, 0.50, False, "LMC_Giant_HII"),
    NebulaTarget(60, "S60_NGC6334_CatsPaw_Nebula", 259.950, -35.850, 0.65, False, "Southern_HII"),
    NebulaTarget(61, "S61_NGC6357_Lobster_WarAndPeace", 261.180, -34.200, 0.65, False, "Southern_HII"),
    NebulaTarget(62, "S62_NGC6188_FightingDragons_Ara", 249.950, -48.780, 0.60, False, "Southern_HII"),
    NebulaTarget(63, "S63_NGC6369_LittleGhost_OIII_PN", 262.335, -23.760, 0.10, True, "Planetary_Nebula"),
    NebulaTarget(64, "S64_NGC3132_SouthernRing_EightBurst", 151.757, -40.436, 0.12, True, "Planetary_Nebula"),
]


def is_captcha_or_html_challenge(resp: requests.Response) -> bool:
    """Detect anti-bot/CAPTCHA HTML gates; never solve or bypass them."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        snippet = resp.text[:2048].lower()
        for marker in ("captcha", "turnstile", "verify you are human", "cf-challenge", "hcaptcha", "recaptcha"):
            if marker in snippet:
                return True
    return False


def build_hips2fits_url(hips_id: str, ra: float, dec: float, fov: float, pixels: int = PIXELS) -> Tuple[str, Dict[str, Any]]:
    params = {
        "hips": hips_id,
        "width": pixels,
        "height": pixels,
        "fov": fov,
        "projection": "TAN",
        "coordsys": "icrs",
        "ra": ra,
        "dec": dec,
        "format": "fits",
    }
    return CDS_HIPS2FITS_URL, params


def build_skyview_url(survey: str, ra: float, dec: float, fov: float, pixels: int = PIXELS) -> Tuple[str, Dict[str, Any]]:
    params = {
        "Position": f"{ra},{dec}",
        "Survey": survey,
        "Pixels": str(pixels),
        "Size": str(fov),
        "Projection": "Tan",
        "Coordinates": "ICRS",
        "Return": "FITS",
    }
    return NASA_SKYVIEW_URL, params


def extract_2d_plane(hdul: fits.HDUList) -> Optional[Tuple[np.ndarray, fits.Header]]:
    """Extract first 2D image plane and header from FITS HDUList."""
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        if data is None or data.ndim < 2:
            continue
        arr = np.asarray(data, dtype=np.float64)
        while arr.ndim > 2:
            arr = arr[0]
        return arr, hdu.header.copy()
    return None


def compute_fits_stats(arr: np.ndarray) -> Dict[str, Any]:
    finite_mask = np.isfinite(arr)
    finite_frac = float(np.mean(finite_mask))
    if not np.any(finite_mask):
        return {
            "shape": list(arr.shape),
            "finite_fraction": 0.0,
            "nanstd": 0.0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "nonzero_pixels": 0,
        }
    vals = arr[finite_mask]
    return {
        "shape": list(arr.shape),
        "finite_fraction": round(finite_frac, 6),
        "nanstd": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "nonzero_pixels": int(np.count_nonzero(vals)),
    }


def verify_saved_fits(path: Path, is_gaia: bool = False) -> Optional[Dict[str, Any]]:
    """Re-open a saved FITS file on disk via astropy.io.fits and verify dimensions and signal."""
    if not path.exists() or path.stat().st_size < 2880:
        return None
    try:
        with fits.open(path, memmap=False) as hdul:
            res = extract_2d_plane(hdul)
            if res is None:
                return None
            arr, _ = res
            if arr.shape != (PIXELS, PIXELS):
                return None
            stats = compute_fits_stats(arr)
            if stats["finite_fraction"] <= 0.65:
                return None
            if is_gaia:
                # Co-registered Gaia DR3 stellar flux map must have positive stellar flux impulses
                if stats["nanstd"] <= 0.0 or stats["nonzero_pixels"] < 3:
                    return None
            else:
                if stats["nanstd"] <= 1e-6:
                    return None
            return stats
    except Exception:
        return None


def fetch_and_save_fits(
    session: requests.Session,
    candidates: List[Tuple[str, str, Dict[str, Any]]],
    out_path: Path,
    is_gaia: bool = False,
    retries_per_endpoint: int = 3,
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]], List[str]]:
    """
    Try candidate (survey_label, base_url, params) endpoints in priority order.
    Writes atomically via .fits.part inside OUT_DIR (on E:\\) and verifies on disk with astropy.io.fits.
    """
    existing_stats = verify_saved_fits(out_path, is_gaia=is_gaia)
    if existing_stats is not None:
        return True, "cached_verified_on_disk", existing_stats, []

    notes: List[str] = []
    for survey_label, base_url, params in candidates:
        for attempt in range(1, retries_per_endpoint + 1):
            try:
                resp = session.get(
                    base_url,
                    params=params,
                    timeout=REQUEST_TIMEOUT_SEC,
                    headers={"User-Agent": USER_AGENT},
                )
                if is_captcha_or_html_challenge(resp):
                    notes.append(f"{survey_label}: blocked by HTML/CAPTCHA challenge (not bypassed)")
                    break
                if resp.status_code != 200:
                    notes.append(f"{survey_label}[try {attempt}]: HTTP {resp.status_code}")
                    if resp.status_code in (400, 404):
                        # Survey likely has no coverage at these coordinates (e.g., VPHAS+ outside footprint)
                        break
                    time.sleep(1.2 * attempt)
                    continue

                raw_bytes = resp.content
                if len(raw_bytes) < 2880:
                    notes.append(f"{survey_label}[try {attempt}]: payload too small ({len(raw_bytes)}B)")
                    time.sleep(1.0 * attempt)
                    continue

                # Validate FITS payload in memory before writing to E:
                with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
                    extracted = extract_2d_plane(hdul)
                    if extracted is None:
                        notes.append(f"{survey_label}[try {attempt}]: no 2D FITS image HDU")
                        break
                    arr, hdr = extracted

                if arr.shape != (PIXELS, PIXELS):
                    notes.append(f"{survey_label}[try {attempt}]: unexpected shape {arr.shape}")
                    break

                stats_mem = compute_fits_stats(arr)
                payload_to_write = raw_bytes

                if is_gaia:
                    # In sparse high-latitude Gaia DR3 density maps, empty sky cells may be NaN while stars > 0.
                    # If real positive Gaia DR3 stars exist, zero-fill empty sky NaNs while preserving WCS header.
                    finite_mask = np.isfinite(arr)
                    pos_count = int(np.count_nonzero(np.where(finite_mask, arr, 0.0) > 0.0))
                    if pos_count < 3:
                        notes.append(f"{survey_label}: insufficient Gaia stars ({pos_count})")
                        break
                    if stats_mem["finite_fraction"] <= 0.65:
                        clean_gaia = np.where(finite_mask, arr, 0.0).astype(np.float32)
                        buf = io.BytesIO()
                        fits.PrimaryHDU(data=clean_gaia, header=hdr).writeto(buf, overwrite=True)
                        payload_to_write = buf.getvalue()
                else:
                    if stats_mem["finite_fraction"] <= 0.65 or stats_mem["nanstd"] <= 1e-6:
                        notes.append(
                            f"{survey_label}: coverage/signal check failed "
                            f"(finite={stats_mem['finite_fraction']:.3f}, nanstd={stats_mem['nanstd']:.3e})"
                        )
                        # Lack of coverage (e.g., VPHAS+ footprint miss) -> move immediately to fallback survey
                        break

                part_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.{threading_id()}.part")
                part_path.write_bytes(payload_to_write)
                os.replace(part_path, out_path)

                disk_stats = verify_saved_fits(out_path, is_gaia=is_gaia)
                if disk_stats is not None:
                    return True, survey_label, disk_stats, notes
                else:
                    notes.append(f"{survey_label}: post-write disk verification failed")
                    if out_path.exists():
                        out_path.unlink(missing_ok=True)
            except requests.RequestException as exc:
                notes.append(f"{survey_label}[try {attempt}]: network {type(exc).__name__}")
                time.sleep(1.5 * attempt)
            except Exception as exc:
                notes.append(f"{survey_label}[try {attempt}]: {type(exc).__name__}: {exc}")
                time.sleep(1.0 * attempt)

    return False, None, None, notes


def threading_id() -> int:
    import threading
    return threading.get_ident()


def download_single_target(target: NebulaTarget) -> Dict[str, Any]:
    """Download primary nebula FITS, co-registered Gaia DR3 flux-G FITS, and OIII/Gaia-Bp FITS if OIII-rich."""
    t0 = time.perf_counter()
    result: Dict[str, Any] = {
        "index": target.index,
        "target_id": target.target_id,
        "ra_deg": target.ra,
        "dec_deg": target.dec,
        "fov_deg": target.fov,
        "category": target.category,
        "oiii_rich": target.oiii_rich,
        "files": {},
    }

    with requests.Session() as session:
        # 1. Primary Nebula FITS (<id>_nebula.fits)
        neb_candidates: List[Tuple[str, str, Dict[str, Any]]] = []
        if target.dec < 0.0:
            url, params = build_hips2fits_url("CDS/P/VPHAS/DR4/Halpha", target.ra, target.dec, target.fov)
            neb_candidates.append(("CDS/P/VPHAS/DR4/Halpha", url, params))

        url_dss_r, params_dss_r = build_hips2fits_url("CDS/P/DSS2/red", target.ra, target.dec, target.fov)
        neb_candidates.append(("CDS/P/DSS2/red", url_dss_r, params_dss_r))

        url_sv_r, params_sv_r = build_skyview_url("DSS2+Red", target.ra, target.dec, target.fov)
        neb_candidates.append(("NASA_SkyView/DSS2+Red", url_sv_r, params_sv_r))

        url_sv_dss, params_sv_dss = build_skyview_url("DSS", target.ra, target.dec, target.fov)
        neb_candidates.append(("NASA_SkyView/DSS", url_sv_dss, params_sv_dss))

        neb_path = OUT_DIR / f"{target.target_id}_nebula.fits"
        ok_neb, src_neb, stats_neb, notes_neb = fetch_and_save_fits(
            session, neb_candidates, neb_path, is_gaia=False
        )
        result["files"]["nebula"] = {
            "ok": ok_neb,
            "path": str(neb_path),
            "filename": neb_path.name,
            "survey": src_neb,
            "stats": stats_neb,
            "fallback_notes": notes_neb,
        }

        # 2. Co-Registered Official ESA Gaia DR3 flux-G FITS (<id>_gaia_g.fits)
        url_gg, params_gg = build_hips2fits_url(
            "CDS/P/DM/flux-G/I/355/gaiadr3", target.ra, target.dec, target.fov
        )
        url_grp, params_grp = build_hips2fits_url(
            "CDS/P/DM/flux-Rp/I/355/gaiadr3", target.ra, target.dec, target.fov
        )
        gaia_g_candidates = [
            ("CDS/P/DM/flux-G/I/355/gaiadr3", url_gg, params_gg),
            ("CDS/P/DM/flux-Rp/I/355/gaiadr3", url_grp, params_grp),
        ]
        gaia_g_path = OUT_DIR / f"{target.target_id}_gaia_g.fits"
        ok_gg, src_gg, stats_gg, notes_gg = fetch_and_save_fits(
            session, gaia_g_candidates, gaia_g_path, is_gaia=True
        )
        result["files"]["gaia_g"] = {
            "ok": ok_gg,
            "path": str(gaia_g_path),
            "filename": gaia_g_path.name,
            "survey": src_gg,
            "stats": stats_gg,
            "fallback_notes": notes_gg,
        }

        # 3. OIII-Rich Planetary Nebulae / Wolf-Rayet Shells / SNRs:
        #    Also fetch <id>_oiii_blue.fits (DSS2/blue + SkyView backup) & co-registered <id>_gaia_bp.fits (Gaia DR3 flux-Bp)
        if target.oiii_rich:
            url_dss_b, params_dss_b = build_hips2fits_url("CDS/P/DSS2/blue", target.ra, target.dec, target.fov)
            url_sv_b, params_sv_b = build_skyview_url("DSS2+Blue", target.ra, target.dec, target.fov)
            oiii_candidates = [
                ("CDS/P/DSS2/blue", url_dss_b, params_dss_b),
                ("NASA_SkyView/DSS2+Blue", url_sv_b, params_sv_b),
            ]
            oiii_path = OUT_DIR / f"{target.target_id}_oiii_blue.fits"
            ok_oiii, src_oiii, stats_oiii, notes_oiii = fetch_and_save_fits(
                session, oiii_candidates, oiii_path, is_gaia=False
            )
            result["files"]["oiii_blue"] = {
                "ok": ok_oiii,
                "path": str(oiii_path),
                "filename": oiii_path.name,
                "survey": src_oiii,
                "stats": stats_oiii,
                "fallback_notes": notes_oiii,
            }

            url_gbp, params_gbp = build_hips2fits_url(
                "CDS/P/DM/flux-Bp/I/355/gaiadr3", target.ra, target.dec, target.fov
            )
            gaia_bp_path = OUT_DIR / f"{target.target_id}_gaia_bp.fits"
            ok_gbp, src_gbp, stats_gbp, notes_gbp = fetch_and_save_fits(
                session,
                [("CDS/P/DM/flux-Bp/I/355/gaiadr3", url_gbp, params_gbp)],
                gaia_bp_path,
                is_gaia=True,
            )
            result["files"]["gaia_bp"] = {
                "ok": ok_gbp,
                "path": str(gaia_bp_path),
                "filename": gaia_bp_path.name,
                "survey": src_gbp,
                "stats": stats_gbp,
                "fallback_notes": notes_gbp,
            }

    result["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return result


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Subagent D2: Downloading 32 Southern/PN/SNR Nebulae + Official ESA Gaia DR3 Maps ===")
    print(f"Output directory : {OUT_DIR}")
    print(f"Temp/Cache dir   : {TMP_DIR}")
    print(f"Parallel workers : {MAX_WORKERS} | Timeout: {REQUEST_TIMEOUT_SEC}s | Framing: {PIXELS}x{PIXELS} TAN ICRS\n")

    t_start = time.perf_counter()
    results_by_idx: Dict[int, Dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {pool.submit(download_single_target, t): t for t in TARGETS_33_64}
        for fut in as_completed(future_map):
            tgt = future_map[fut]
            res = fut.result()
            results_by_idx[tgt.index] = res
            f_neb = res["files"]["nebula"]
            f_gg = res["files"]["gaia_g"]
            oiii_tag = ""
            if "oiii_blue" in res["files"]:
                ok_ob = res["files"]["oiii_blue"]["ok"]
                ok_bp = res["files"].get("gaia_bp", {}).get("ok", False)
                oiii_tag = f" | OIII_Blue={'OK' if ok_ob else 'FAIL'} Gaia_Bp={'OK' if ok_bp else 'FAIL'}"
            print(
                f"[{tgt.index:02d}/64] {tgt.target_id:38s} | "
                f"Nebula={'OK' if f_neb['ok'] else 'FAIL'} ({f_neb['survey']}) | "
                f"Gaia_G={'OK' if f_gg['ok'] else 'FAIL'}{oiii_tag} "
                f"({res['elapsed_sec']:.1f}s)"
            )

    ordered_results = [results_by_idx[t.index] for t in TARGETS_33_64]

    # Final independent astropy.io.fits verification pass across every .fits file in OUT_DIR
    all_saved_fits = sorted(OUT_DIR.glob("*.fits"))
    verified_files_count = 0
    corrupt_files: List[str] = []
    for fpath in all_saved_fits:
        is_gaia_file = "_gaia_" in fpath.stem
        st = verify_saved_fits(fpath, is_gaia=is_gaia_file)
        if st is not None:
            verified_files_count += 1
        else:
            corrupt_files.append(fpath.name)

    nebula_ok_count = sum(1 for r in ordered_results if r["files"]["nebula"]["ok"])
    gaia_g_ok_count = sum(1 for r in ordered_results if r["files"]["gaia_g"]["ok"])
    vphas_ha_count = sum(
        1
        for r in ordered_results
        if r["files"]["nebula"]["ok"] and r["files"]["nebula"]["survey"] == "CDS/P/VPHAS/DR4/Halpha"
    )
    dss2_red_count = sum(
        1
        for r in ordered_results
        if r["files"]["nebula"]["ok"] and r["files"]["nebula"]["survey"] != "CDS/P/VPHAS/DR4/Halpha"
    )
    oiii_blue_ok_count = sum(
        1 for r in ordered_results if r["files"].get("oiii_blue", {}).get("ok", False)
    )
    gaia_bp_ok_count = sum(
        1 for r in ordered_results if r["files"].get("gaia_bp", {}).get("ok", False)
    )
    coregistered_pairs_ok = sum(
        1 for r in ordered_results if r["files"]["nebula"]["ok"] and r["files"]["gaia_g"]["ok"]
    )

    manifest = {
        "batch_name": "south_pn_batch_targets_33_to_64",
        "output_directory": str(OUT_DIR),
        "framing": {
            "width": PIXELS,
            "height": PIXELS,
            "projection": "TAN",
            "coordsys": "icrs",
        },
        "summary": {
            "total_distinct_targets": len(TARGETS_33_64),
            "verified_primary_nebula_fits": nebula_ok_count,
            "verified_gaia_dr3_flux_g_fits": gaia_g_ok_count,
            "verified_coregistered_nebula_gaia_pairs": coregistered_pairs_ok,
            "vphas_dr4_halpha_656nm_count": vphas_ha_count,
            "dss2_or_skyview_red_count": dss2_red_count,
            "verified_oiii_blue_fits": oiii_blue_ok_count,
            "verified_gaia_dr3_flux_bp_fits": gaia_bp_ok_count,
            "total_verified_fits_files_on_disk": verified_files_count,
            "corrupt_files": corrupt_files,
            "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        },
        "targets": ordered_results,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SOUTH / PN / SNR + GAIA DR3 DOWNLOAD SUMMARY ===")
    print(json.dumps(manifest["summary"], indent=2))
    print(f"Manifest saved to: {MANIFEST_PATH}")

    return 0 if (nebula_ok_count == len(TARGETS_33_64) and gaia_g_ok_count == len(TARGETS_33_64) and not corrupt_files) else 1


if __name__ == "__main__":
    sys.exit(main())
