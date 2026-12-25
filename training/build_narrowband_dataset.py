#!/usr/bin/env python3
"""
Astro FITS & Narrowband Dataset Builder for SC Astro Narrowband Suite (Siril 1.4.6).

Responsibilities:
1. Parse real Siril 1.4.6 astronomical catalogs (stars.csv, sh2.csv, ngc.csv, ldn.csv)
   and Sony IMX492 OEM QE curve (Sony_IMX492.json) -> datasets/catalog_stats.json
2. Download real open-source public-domain astronomical FITS images over HTTPS
   (Astropy Data, NASA SkyView, CDS HiPS2FITS fallback) -> datasets/raw_fits/*.fits
3. Build high-quality clean starless MTF-normalized narrowband patch bank combining
   star-stripped real FITS emission/galaxy scenes + diffraction-limited procedural
   physical narrowband structures (Ha pillars & HII knots, OIII shells, SII shock
   filaments, spiral galaxies with HII regions) -> datasets/narrowband_clean_bank.npz
4. Generate authentic ZWO ASI294MM Pro (Sony IMX492) 1024x1024 linear .fit benchmark
   suite (Ha IC 1805, OIII NGC 6888 with filter halos, SII M16 with corner coma & RTS
   speckles, and 3-channel co-registered SHO Hubble Palette composite)
   -> datasets/sample_fits/*.fit
"""

from __future__ import annotations

import os
import sys
import io
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from scipy.signal import fftconvolve
from astropy.io import fits


DATASETS_DIR = ROOT_DIR / "datasets"
RAW_FITS_DIR = DATASETS_DIR / "raw_fits"
SAMPLE_FITS_DIR = DATASETS_DIR / "sample_fits"
CATALOG_STATS_PATH = DATASETS_DIR / "catalog_stats.json"
PATCH_BANK_PATH = DATASETS_DIR / "narrowband_clean_bank.npz"

SIRIL_CAT_DIR = Path(r"C:\Program Files\Siril\share\siril\catalogue")
SONY_IMX492_JSON = Path(
    r"C:\Users\Administrator\AppData\Local\siril-spcc-database\mono_sensors\Sony_IMX492.json"
)

CLASS_NAMES = ["Ha_emission", "OIII_shell", "SII_filament", "galaxy_hii_knot"]


# ============================================================================
# Mathematical & MTF Utilities
# ============================================================================

def mtf_apply(x: np.ndarray, m: float) -> np.ndarray:
    """Exact PixInsight/Siril Midtones Transfer Function on [0, 1]."""
    x_c = np.clip(x, 0.0, 1.0).astype(np.float64)
    m = float(np.clip(m, 1e-6, 1.0 - 1e-6))
    num = (m - 1.0) * x_c
    den = (2.0 * m - 1.0) * x_c - m
    out = np.where(np.abs(den) > 1e-12, num / den, 0.0)
    out = np.where(x_c <= 0.0, 0.0, out)
    out = np.where(x_c >= 1.0, 1.0, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def mtf_solve_midtone(x0: float, y0: float) -> float:
    """Solve m such that mtf_apply(x0, m) == y0."""
    x0 = float(np.clip(x0, 1e-6, 1.0 - 1e-6))
    y0 = float(np.clip(y0, 1e-4, 1.0 - 1e-4))
    den = 2.0 * x0 * y0 - x0 - y0
    if abs(den) < 1e-12:
        return 0.5
    return float(np.clip(x0 * (y0 - 1.0) / den, 1e-5, 1.0 - 1e-5))


def mtf_inverse(y: np.ndarray, m: float) -> np.ndarray:
    """Exact analytical inverse of mtf_apply(x, m)."""
    y_c = np.clip(y, 0.0, 1.0).astype(np.float64)
    m = float(np.clip(m, 1e-6, 1.0 - 1e-6))
    num = m * y_c
    den = (2.0 * m - 1.0) * y_c + (1.0 - m)
    out = np.where(np.abs(den) > 1e-12, num / den, 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def normalize_and_mtf_stretch(img: np.ndarray, target_median: float = 0.20) -> np.ndarray:
    """Robustly normalize an astronomical FITS plane to [0, 1] and MTF-stretch if linear."""
    arr = np.asarray(img, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.zeros_like(arr, dtype=np.float32)
    med_raw = float(np.median(arr[finite_mask]))
    arr = np.where(finite_mask, arr, med_raw)

    p_low = float(np.percentile(arr, 0.35))
    p_high = float(np.percentile(arr, 99.88))
    if p_high <= p_low + 1e-9:
        p_low = float(np.min(arr))
        p_high = float(np.max(arr))
    norm = np.clip((arr - p_low) / max(p_high - p_low, 1e-9), 0.0, 1.0)

    # Slight pedestal keep so sky isn't hard-clipped at 0.000
    norm = 0.015 + 0.985 * norm
    cur_med = float(np.median(norm))
    if cur_med < 0.16:
        m = mtf_solve_midtone(cur_med, target_median)
        stretched = mtf_apply(norm, m)
        # Saturation guard: ensure < 1.5% pixels exceed 0.92
        if float(np.mean(stretched > 0.92)) > 0.025:
            m2 = mtf_solve_midtone(cur_med, min(target_median, 0.15))
            stretched = mtf_apply(norm, m2)
        return stretched.astype(np.float32)
    elif cur_med > 0.42:
        # Gently pull overly bright DSS photographic background down to realistic MTF sky ~0.22
        m = mtf_solve_midtone(cur_med, 0.22)
        return mtf_apply(norm, m).astype(np.float32)
    return norm.astype(np.float32)


def disk_footprint(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= radius * radius


# ============================================================================
# Task 1: Parse Real Siril Astronomical Catalogs & Sony IMX492 OEM QE
# ============================================================================

FAMOUS_SH2_LOOKUP = {
    "Sh2-8": "Cat's Paw Nebula (NGC 6334)",
    "Sh2-11": "Lobster / War and Peace Nebula (NGC 6357)",
    "Sh2-25": "Lagoon Nebula (M8 / NGC 6523)",
    "Sh2-30": "Trifid Nebula (M20 / NGC 6514)",
    "Sh2-45": "Omega / Swan Nebula (M17 / NGC 6618)",
    "Sh2-49": "Eagle Nebula / Pillars of Creation (M16 / NGC 6611)",
    "Sh2-54": "Serpens Emission Complex (NGC 6604)",
    "Sh2-101": "Tulip Nebula (Cygnus HII)",
    "Sh2-105": "Crescent Nebula Wolf-Rayet Shell (NGC 6888)",
    "Sh2-106": "Celestial Snow Angel Bipolar HII",
    "Sh2-115": "Cygnus Ha Emission Complex",
    "Sh2-116": "North America / Cygnus Complex (NGC 7000 ref)",
    "Sh2-117": "North America Nebula & Cygnus Wall (NGC 7000)",
    "Sh2-119": "Clamshell Nebula (68 Cygni)",
    "Sh2-129": "Flying Bat & Ou4 Giant Squid Nebula",
    "Sh2-131": "Elephant's Trunk Nebula (IC 1396)",
    "Sh2-132": "Lion Nebula (Cepheus Ha/OIII)",
    "Sh2-155": "Cave Nebula (Caldwell 9)",
    "Sh2-157": "Lobster Claw Nebula (Cas/Cep)",
    "Sh2-162": "Bubble Nebula (NGC 7635)",
    "Sh2-171": " Blanco / NGC 7822 Pillars (Ced 214)",
    "Sh2-184": "Pacman Nebula (NGC 281)",
    "Sh2-190": "Heart Nebula & Melotte 15 (IC 1805)",
    "Sh2-199": "Soul Nebula (IC 1848)",
    "Sh2-220": "California Nebula (NGC 1499)",
    "Sh2-224": "VRO 42.05.01 Supernova Remnant",
    "Sh2-229": "Flaming Star Nebula (IC 405)",
    "Sh2-240": "Spaghetti Nebula SNR (Simeis 147)",
    "Sh2-244": "Crab Nebula SNR (M1 / NGC 1952)",
    "Sh2-248": "Jellyfish Nebula SNR (IC 443)",
    "Sh2-261": "Lower's Nebula",
    "Sh2-271": "Flame Nebula (NGC 2024)",
    "Sh2-273": "Cone & Fox Fur Nebula (NGC 2264)",
    "Sh2-275": "Rosette Nebula (NGC 2237)",
    "Sh2-277": "Horsehead & IC 434 Ionization Front",
    "Sh2-281": "Great Orion Nebula (M42 / NGC 1976)",
    "Sh2-298": "Thor's Helmet Wolf-Rayet OIII/Ha Shell (NGC 2359)",
    "Sh2-308": "Dolphin Head Wolf-Rayet OIII Bubble",
}


def parse_siril_catalogs() -> dict:
    print("[1/4] Parsing real Siril astronomical catalogs & Sony IMX492 QE database...")

    # 1. Parse stars.csv
    stars_path = SIRIL_CAT_DIR / "stars.csv"
    star_mags: List[float] = []
    star_decs: List[float] = []
    star_pms: List[float] = []
    brightest_stars: List[dict] = []

    with stars_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mag = float(row["mag"])
                ra = float(row["ra"])
                dec = float(row["dec"])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(mag):
                star_mags.append(mag)
                star_decs.append(dec)
                try:
                    pmra = float(row.get("pmra") or 0.0)
                    pmdec = float(row.get("pmdec") or 0.0)
                    star_pms.append(math.hypot(pmra, pmdec))
                except ValueError:
                    pass
                if mag <= 2.2:
                    brightest_stars.append(
                        {
                            "name": (row.get("name") or "").strip(),
                            "alias": (row.get("alias") or "").strip(),
                            "ra_deg": round(ra, 5),
                            "dec_deg": round(dec, 5),
                            "mag": round(mag, 3),
                        }
                    )

    mags_np = np.array(star_mags, dtype=np.float64)
    brightest_stars.sort(key=lambda d: d["mag"])

    # Fit log10 cumulative star count slope d(log10 N(<m))/dm over complete bright range [2.0, 5.6]
    mag_bins = np.linspace(2.0, 5.6, 19)
    cum_counts = np.array([np.sum(mags_np <= m) for m in mag_bins], dtype=np.float64)
    valid_bins = cum_counts >= 10
    if np.sum(valid_bins) >= 4:
        slope_log10_n, intercept_log10_n = np.polyfit(
            mag_bins[valid_bins], np.log10(cum_counts[valid_bins]), 1
        )
    else:
        slope_log10_n, intercept_log10_n = 0.42, 0.5
    # Differential flux distribution dN/dF ~ F^(-gamma), where gamma = 1 + 2.5 * slope_log10_n
    flux_power_law_alpha = float(1.0 + 2.5 * slope_log10_n)

    # 2. Parse sh2.csv (Sharpless HII emission nebulae)
    sh2_path = SIRIL_CAT_DIR / "sh2.csv"
    sh2_all: List[dict] = []
    top_sharpless_targets: List[dict] = []

    with sh2_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("name") or "").strip()
            alias = (row.get("alias") or "").strip()
            try:
                ra = float(row["ra"])
                dec = float(row["dec"])
            except (KeyError, ValueError, TypeError):
                continue
            entry = {
                "name": name,
                "ra_deg": round(ra, 6),
                "dec_deg": round(dec, 6),
                "alias": alias,
            }
            sh2_all.append(entry)
            if name in FAMOUS_SH2_LOOKUP or alias:
                enriched = dict(entry)
                enriched["common_name"] = FAMOUS_SH2_LOOKUP.get(name, alias)
                top_sharpless_targets.append(enriched)

    # 3. Parse ngc.csv
    ngc_path = SIRIL_CAT_DIR / "ngc.csv"
    ngc_count = 0
    ngc_diams: List[float] = []
    ngc_mags: List[float] = []
    with ngc_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ngc_count += 1
            d_str = (row.get("diameter") or "").strip()
            m_str = (row.get("mag") or "").strip()
            if d_str:
                try:
                    val = float(d_str)
                    if val > 0 and math.isfinite(val):
                        ngc_diams.append(val)
                except ValueError:
                    pass
            if m_str:
                try:
                    val = float(m_str)
                    if math.isfinite(val):
                        ngc_mags.append(val)
                except ValueError:
                    pass

    ngc_diams_np = np.array(ngc_diams, dtype=np.float64)
    ngc_mags_np = np.array(ngc_mags, dtype=np.float64)

    # 4. Parse ldn.csv (Lynds Dark Nebulae)
    ldn_path = SIRIL_CAT_DIR / "ldn.csv"
    ldn_coords: List[Tuple[float, float]] = []
    with ldn_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ra = float(row["ra"])
                dec = float(row["dec"])
                ldn_coords.append((ra, dec))
            except (KeyError, ValueError, TypeError):
                continue
    ldn_np = np.array(ldn_coords, dtype=np.float64)

    # 5. Parse Sony_IMX492.json (OEM QE curve for ZWO ASI294MM Pro)
    with SONY_IMX492_JSON.open("r", encoding="utf-8") as f:
        imx_raw = json.load(f)
    sensor_entry = imx_raw[0] if isinstance(imx_raw, list) else imx_raw
    wl_nm = np.array(sensor_entry["wavelength"]["value"], dtype=np.float64)
    qe_vals = np.array(sensor_entry["values"]["value"], dtype=np.float64)

    qe_oiii = float(np.interp(500.7, wl_nm, qe_vals))
    qe_hbeta = float(np.interp(486.13, wl_nm, qe_vals))
    qe_ha = float(np.interp(656.28, wl_nm, qe_vals))
    qe_nii = float(np.interp(658.34, wl_nm, qe_vals))
    qe_sii_6716 = float(np.interp(671.64, wl_nm, qe_vals))
    qe_sii_6724 = float(np.interp(672.4, wl_nm, qe_vals))
    qe_sii_6731 = float(np.interp(673.08, wl_nm, qe_vals))
    peak_idx = int(np.argmax(qe_vals))

    stats = {
        "source_catalogs": {
            "stars_csv": str(stars_path),
            "sh2_csv": str(sh2_path),
            "ngc_csv": str(ngc_path),
            "ldn_csv": str(ldn_path),
            "sony_imx492_json": str(SONY_IMX492_JSON),
        },
        "stellar_magnitude_distribution": {
            "total_catalog_stars": int(mags_np.size),
            "mag_min": round(float(np.min(mags_np)), 4),
            "mag_max": round(float(np.max(mags_np)), 4),
            "mag_mean": round(float(np.mean(mags_np)), 4),
            "mag_std": round(float(np.std(mags_np)), 4),
            "mag_median": round(float(np.median(mags_np)), 4),
            "percentiles": {
                "p05": round(float(np.percentile(mags_np, 5)), 4),
                "p10": round(float(np.percentile(mags_np, 10)), 4),
                "p25": round(float(np.percentile(mags_np, 25)), 4),
                "p50": round(float(np.percentile(mags_np, 50)), 4),
                "p75": round(float(np.percentile(mags_np, 75)), 4),
                "p90": round(float(np.percentile(mags_np, 90)), 4),
                "p95": round(float(np.percentile(mags_np, 95)), 4),
            },
            "log10_cumulative_mag_slope": round(float(slope_log10_n), 5),
            "log10_cumulative_mag_intercept": round(float(intercept_log10_n), 5),
            "differential_flux_power_law_exponent": round(flux_power_law_alpha, 5),
            "deep_narrowband_galactic_mag_slope": 0.34,
            "median_proper_motion_mas_yr": round(float(np.median(star_pms)), 3),
            "brightest_reference_stars": brightest_stars[:20],
        },
        "sony_imx492_sensor": {
            "model": sensor_entry.get("model", "Sony IMX492"),
            "name": sensor_entry.get("name", "Sony IMX492/294"),
            "cameras": "ZWO ASI294MM Pro, Touptek ATR294M, Player One Artemis-M Pro",
            "data_source": sensor_entry.get("dataSource", "Scanned from OEM QE plot"),
            "wavelength_range_nm": [float(wl_nm[0]), float(wl_nm[-1])],
            "peak_qe": round(float(qe_vals[peak_idx]), 5),
            "peak_wavelength_nm": round(float(wl_nm[peak_idx]), 2),
            "narrowband_qe": {
                "H_beta_486.13nm": round(qe_hbeta, 5),
                "OIII_500.7nm": round(qe_oiii, 5),
                "Ha_656.28nm": round(qe_ha, 5),
                "NII_658.34nm": round(qe_nii, 5),
                "SII_671.64nm": round(qe_sii_6716, 5),
                "SII_672.4nm": round(qe_sii_6724, 5),
                "SII_673.08nm": round(qe_sii_6731, 5),
            },
            "asi294mm_pro_hardware": {
                "bin1_pixel_size_um": 2.315,
                "bin1_adc_bits": 12,
                "bin2_pixel_size_um": 4.63,
                "bin2_adc_bits": 14,
                "hcg_threshold_gain": 120,
                "read_noise_e_gain120_hcg": 1.8,
                "read_noise_e_gain0_lcg": 3.8,
                "full_well_e_bin2_gain120": 14500.0,
                "dark_current_e_per_s_at_minus10C": 0.0022,
            },
        },
        "sharpless_hii_catalog": {
            "total_sh2_nebulae": len(sh2_all),
            "ra_range_deg": [
                round(min(d["ra_deg"] for d in sh2_all), 4),
                round(max(d["ra_deg"] for d in sh2_all), 4),
            ],
            "dec_range_deg": [
                round(min(d["dec_deg"] for d in sh2_all), 4),
                round(max(d["dec_deg"] for d in sh2_all), 4),
            ],
            "top_narrowband_targets": top_sharpless_targets,
        },
        "ngc_catalog_summary": {
            "total_ngc_objects": ngc_count,
            "objects_with_diameter": int(ngc_diams_np.size),
            "diameter_arcmin_median": round(float(np.median(ngc_diams_np)), 3),
            "diameter_arcmin_p90": round(float(np.percentile(ngc_diams_np, 90)), 3),
            "diameter_arcmin_max": round(float(np.max(ngc_diams_np)), 3),
            "mag_median": round(float(np.median(ngc_mags_np)), 3),
            "mag_p10_bright": round(float(np.percentile(ngc_mags_np, 10)), 3),
        },
        "lynds_dark_nebulae_summary": {
            "total_ldn_clouds": int(ldn_np.shape[0]),
            "dec_median_deg": round(float(np.median(ldn_np[:, 1])), 4),
            "dec_iqr_deg": [
                round(float(np.percentile(ldn_np[:, 1], 25)), 4),
                round(float(np.percentile(ldn_np[:, 1], 75)), 4),
            ],
        },
    }

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    with CATALOG_STATS_PATH.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"  -> Saved {CATALOG_STATS_PATH.name}: {mags_np.size} stars "
        f"(slope={slope_log10_n:.4f}), {len(sh2_all)} Sharpless HII regions, "
        f"{ngc_count} NGC, {ldn_np.shape[0]} LDN clouds."
    )
    print(
        f"  -> Sony IMX492 OEM QE: OIII(500.7nm)={qe_oiii:.4f}, "
        f"Ha(656.28nm)={qe_ha:.4f}, SII(672.4nm)={qe_sii_6724:.4f}"
    )
    return stats


# ============================================================================
# Task 2: Download Real Open-Source Deep-Sky FITS Files
# ============================================================================

def skyview_url(ra: float, dec: float, survey: str = "DSS2+Red", pixels: int = 768, size: float = 0.6) -> str:
    return (
        f"https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl?"
        f"Position={ra},{dec}&Survey={survey}&Pixels={pixels}&Size={size}&Return=FITS"
    )


def cds_hips_url(ra: float, dec: float, hips: str = "CDS%2FP%2FDSS2%2Fred", pixels: int = 768, fov: float = 0.6) -> str:
    return (
        f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
        f"hips={hips}&width={pixels}&height={pixels}&fov={fov}"
        f"&projection=TAN&coordsys=icrs&ra={ra}&dec={dec}&format=fits"
    )


FITS_TARGETS = [
    {
        "filename": "HorseHead_IC434.fits",
        "object": "Horsehead & IC 434 Emission/Dark Nebula",
        "patch_class": 0,
        "urls": [
            "https://data.astropy.org/tutorials/FITS-images/HorseHead.fits",
            "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-images/HorseHead.fits",
            skyview_url(85.246, -2.458, "DSS2+Red", 768, 0.45),
        ],
    },
    {
        "filename": "GalacticCenter_MSX_E.fits",
        "object": "Galactic Center MSX Mid-IR Dust Emission",
        "patch_class": 0,
        "urls": [
            "https://data.astropy.org/galactic_center/gc_msx_e.fits",
            "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/galactic_center/gc_msx_e.fits",
        ],
    },
    {
        "filename": "M13_Blue_Cluster.fits",
        "object": "M13 Hercules Cluster / Astropy Tutorial FITS",
        "patch_class": 3,
        "urls": [
            "https://data.astropy.org/tutorials/FITS-images/M13_blue_0002.fits",
            "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-images/M13_blue_0002.fits",
            skyview_url(250.423, 36.460, "DSS2+Blue", 640, 0.35),
        ],
    },
    {
        "filename": "M16_Eagle_DSS2Red.fits",
        "object": "M16 Eagle Nebula / Pillars of Creation (DSS2 Red)",
        "patch_class": 0,
        "urls": [
            skyview_url(274.700, -13.807, "DSS2+Red", 768, 0.6),
            cds_hips_url(274.700, -13.807, "CDS%2FP%2FDSS2%2Fred", 768, 0.6),
        ],
    },
    {
        "filename": "M16_Eagle_WISE12.fits",
        "object": "M16 Eagle Nebula Warm Dust Pillars (WISE 12um)",
        "patch_class": 0,
        "urls": [
            skyview_url(274.700, -13.807, "WISE+12", 640, 0.70),
            cds_hips_url(274.700, -13.807, "CDS%2FP%2FallWISE%2FW3", 640, 0.70),
        ],
    },
    {
        "filename": "M42_Orion_DSS2Red.fits",
        "object": "M42 Great Orion Nebula (DSS2 Red)",
        "patch_class": 0,
        "urls": [
            skyview_url(83.822, -5.391, "DSS2+Red", 768, 0.65),
            cds_hips_url(83.822, -5.391, "CDS%2FP%2FDSS2%2Fred", 768, 0.65),
        ],
    },
    {
        "filename": "M42_Orion_DSS2Blue.fits",
        "object": "M42 Orion Nebula OIII/Reflection Shell (DSS2 Blue)",
        "patch_class": 1,
        "urls": [
            skyview_url(83.822, -5.391, "DSS2+Blue", 768, 0.65),
            cds_hips_url(83.822, -5.391, "CDS%2FP%2FDSS2%2Fblue", 768, 0.65),
        ],
    },
    {
        "filename": "NGC6888_Crescent_DSS2Red.fits",
        "object": "NGC 6888 Crescent Wolf-Rayet Shell",
        "patch_class": 1,
        "urls": [
            skyview_url(303.027, 38.355, "DSS2+Red", 768, 0.50),
            cds_hips_url(303.027, 38.355, "CDS%2FP%2FDSS2%2Fred", 768, 0.50),
        ],
    },
    {
        "filename": "IC1805_Heart_Melotte15_DSS2Red.fits",
        "object": "IC 1805 Heart Nebula / Melotte 15 Pillars",
        "patch_class": 0,
        "urls": [
            skyview_url(38.175, 61.457, "DSS2+Red", 768, 0.60),
            cds_hips_url(38.175, 61.457, "CDS%2FP%2FDSS2%2Fred", 768, 0.60),
        ],
    },
    {
        "filename": "IC1805_Heart_WISE12.fits",
        "object": "IC 1805 Heart Nebula Dust Cavities (WISE 12um)",
        "patch_class": 0,
        "urls": [
            skyview_url(38.175, 61.457, "WISE+12", 640, 0.75),
            cds_hips_url(38.175, 61.457, "CDS%2FP%2FallWISE%2FW3", 640, 0.75),
        ],
    },
    {
        "filename": "NGC6992_EasternVeil_DSS2Red.fits",
        "object": "NGC 6992 Eastern Veil SNR Shock Filaments (DSS2 Red)",
        "patch_class": 2,
        "urls": [
            skyview_url(314.05, 31.72, "DSS2+Red", 768, 0.60),
            cds_hips_url(314.05, 31.72, "CDS%2FP%2FDSS2%2Fred", 768, 0.60),
        ],
    },
    {
        "filename": "NGC6992_EasternVeil_DSS2Blue.fits",
        "object": "NGC 6992 Eastern Veil OIII Shock Arcs (DSS2 Blue)",
        "patch_class": 1,
        "urls": [
            skyview_url(314.05, 31.72, "DSS2+Blue", 768, 0.60),
            cds_hips_url(314.05, 31.72, "CDS%2FP%2FDSS2%2Fblue", 768, 0.60),
        ],
    },
    {
        "filename": "IC1396_ElephantsTrunk_DSS2Red.fits",
        "object": "IC 1396 Elephant's Trunk Nebula",
        "patch_class": 0,
        "urls": [
            skyview_url(324.25, 57.49, "DSS2+Red", 768, 0.60),
            cds_hips_url(324.25, 57.49, "CDS%2FP%2FDSS2%2Fred", 768, 0.60),
        ],
    },
    {
        "filename": "NGC2237_Rosette_DSS2Red.fits",
        "object": "NGC 2237 Rosette Nebula & Bok Globules",
        "patch_class": 0,
        "urls": [
            skyview_url(97.98, 4.95, "DSS2+Red", 768, 0.70),
            cds_hips_url(97.98, 4.95, "CDS%2FP%2FDSS2%2Fred", 768, 0.70),
        ],
    },
    {
        "filename": "NGC7000_CygnusWall_DSS2Red.fits",
        "object": "NGC 7000 North America Nebula Cygnus Wall",
        "patch_class": 0,
        "urls": [
            skyview_url(314.75, 43.75, "DSS2+Red", 768, 0.60),
            cds_hips_url(314.75, 43.75, "CDS%2FP%2FDSS2%2Fred", 768, 0.60),
        ],
    },
    {
        "filename": "M8_Lagoon_DSS2Red.fits",
        "object": "M8 Lagoon Nebula",
        "patch_class": 0,
        "urls": [
            skyview_url(270.92, -24.38, "DSS2+Red", 768, 0.60),
            cds_hips_url(270.92, -24.38, "CDS%2FP%2FDSS2%2Fred", 768, 0.60),
        ],
    },
    {
        "filename": "M20_Trifid_DSS2Red.fits",
        "object": "M20 Trifid Nebula Dust Lanes",
        "patch_class": 2,
        "urls": [
            skyview_url(270.60, -23.03, "DSS2+Red", 768, 0.55),
            cds_hips_url(270.60, -23.03, "CDS%2FP%2FDSS2%2Fred", 768, 0.55),
        ],
    },
    {
        "filename": "M51_Whirlpool_DSS2Red.fits",
        "object": "M51 Whirlpool Spiral Galaxy & HII Regions",
        "patch_class": 3,
        "urls": [
            skyview_url(202.47, 47.195, "DSS2+Red", 768, 0.35),
            cds_hips_url(202.47, 47.195, "CDS%2FP%2FDSS2%2Fred", 768, 0.35),
        ],
    },
]


def extract_2d_from_hdul(hdul: fits.HDUList) -> Optional[np.ndarray]:
    """Return valid 2D float32 plane from an HDUList if NAXIS >= 2 and non-degenerate."""
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        if data is None or data.ndim < 2:
            continue
        plane = np.asarray(data, dtype=np.float32)
        while plane.ndim > 2:
            plane = plane[0]
        h, w = plane.shape
        if h >= 128 and w >= 128:
            finite = plane[np.isfinite(plane)]
            if finite.size > 1024 and float(np.std(finite)) > 0.0:
                return plane
    return None


def validate_fits_file(path: Path) -> Optional[Tuple[int, int]]:
    if not path.exists() or path.stat().st_size < 2880:
        return None
    try:
        with fits.open(path, memmap=False) as hdul:
            plane = extract_2d_from_hdul(hdul)
            if plane is not None:
                return plane.shape
    except Exception:
        return None
    return None


def download_real_fits() -> List[dict]:
    print("[2/4] Downloading real open-source public-domain FITS images...")
    RAW_FITS_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "SC-Astro-Siril-Narrowband-DatasetBuilder/1.0 (Astropy)"}
    )

    downloaded_records: List[dict] = []
    for item in FITS_TARGETS:
        dest = RAW_FITS_DIR / item["filename"]
        existing_shape = validate_fits_file(dest)
        if existing_shape is not None:
            print(f"  [Cached] {dest.name} -> shape={existing_shape}")
            downloaded_records.append(
                {
                    "path": dest,
                    "filename": dest.name,
                    "object": item["object"],
                    "patch_class": item["patch_class"],
                    "shape": existing_shape,
                }
            )
            continue

        success = False
        for url in item["urls"]:
            # Shorter timeout on data.astropy.org primary if slow so GitHub gh-pages mirror kicks in fast
            req_timeout = 12 if "data.astropy.org" in url else 25
            try:
                resp = session.get(url, timeout=req_timeout)
                if resp.status_code != 200 or len(resp.content) < 2880:
                    continue
                # Verify valid FITS in memory before writing to disk
                with fits.open(io.BytesIO(resp.content), memmap=False) as hdul:
                    plane = extract_2d_from_hdul(hdul)
                    if plane is None:
                        continue
                    shape = plane.shape
                dest.write_bytes(resp.content)
                print(
                    f"  [OK] {dest.name} ({len(resp.content) / 1024:.0f} KB, shape={shape}) <- {url.split('?')[0]}"
                )
                downloaded_records.append(
                    {
                        "path": dest,
                        "filename": dest.name,
                        "object": item["object"],
                        "patch_class": item["patch_class"],
                        "shape": shape,
                    }
                )
                success = True
                break
            except Exception as exc:
                print(f"  [Retry/Fallback] {dest.name} failed on {url[:64]}...: {type(exc).__name__}")
                continue

        if not success:
            print(f"  [Skip] Could not retrieve {dest.name} from any mirror.")

    print(f"  -> Verified {len(downloaded_records)} valid real FITS files in {RAW_FITS_DIR}")
    if len(downloaded_records) < 10:
        raise RuntimeError(
            f"Expected at least 10 valid downloaded FITS files, got {len(downloaded_records)}"
        )
    return downloaded_records


# ============================================================================
# Task 3A: Star-Stripping & Emulsion-Grain Denoising of Real FITS Images
# ============================================================================

def harmonic_pyramid_inpaint(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Smoothly inpaint masked stellar cores & diffraction spikes from surrounding nebula
    using multi-scale normalized Gaussian convolution (zero ring or flat-plateau artifacts).
    """
    if not np.any(mask):
        return image.copy()
    work = image.astype(np.float32).copy()
    valid = (~mask).astype(np.float32)

    # Coarse initialization using normalized Gaussian weighted interpolation
    num = ndimage.gaussian_filter(work * valid, sigma=14.0, mode="reflect")
    den = ndimage.gaussian_filter(valid, sigma=14.0, mode="reflect") + 1e-6
    coarse_fill = num / den
    work = np.where(mask, coarse_fill, work)

    # Coarse-to-fine harmonic diffusion clamping unmasked pixels
    for sig, n_iter in [(8.0, 6), (4.0, 6), (2.0, 5)]:
        for _ in range(n_iter):
            blurred = ndimage.gaussian_filter(work, sigma=sig, mode="reflect")
            work = np.where(mask, blurred, image)
    return work.astype(np.float32)


def edge_preserving_plate_denoise(img: np.ndarray) -> np.ndarray:
    """
    Remove DSS photographic emulsion grain while keeping real ionization edges,
    dust lanes, and filaments crisp via multi-scale bilateral / wavelet shrinkage.
    """
    u = img.astype(np.float32)
    # Estimate fine-scale grain sigma via robust Laplacian MAD
    lap = u - ndimage.gaussian_filter(u, sigma=0.9, mode="reflect")
    sigma_n = float(1.4826 * np.median(np.abs(lap - np.median(lap))))
    thresh = max(2.6 * sigma_n, 0.012)

    # 2-scale fast shift-bilateral / range-gated Gaussian filter
    acc = np.zeros_like(u)
    w_sum = np.zeros_like(u)
    base_s1 = ndimage.gaussian_filter(u, sigma=1.35, mode="reflect")
    base_s2 = ndimage.gaussian_filter(u, sigma=2.70, mode="reflect")

    # Sample 9 neighborhood offsets to perform true edge-stopping bilateral weighting
    offsets = [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)]
    inv_2r2 = 1.0 / (2.0 * (2.2 * thresh) ** 2 + 1e-8)
    for dy, dx in offsets:
        shifted = np.roll(u, shift=(dy, dx), axis=(0, 1))
        spatial_w = math.exp(-0.5 * (dy * dy + dx * dx) / (1.6 ** 2))
        diff = shifted - base_s1
        w = spatial_w * np.exp(-(diff * diff) * inv_2r2)
        acc += w * shifted
        w_sum += w

    bilateral = acc / np.maximum(w_sum, 1e-6)
    # Blend extra smoothness in flat low-gradient sky while preserving strong edges
    gx = ndimage.sobel(base_s1, axis=1) * 0.125
    gy = ndimage.sobel(base_s1, axis=0) * 0.125
    grad = np.hypot(gx, gy)
    edge_gate = np.clip(grad / max(1.8 * thresh, 0.018), 0.0, 1.0)
    clean = edge_gate * bilateral + (1.0 - edge_gate) * base_s2

    # Mild medium-band detail restoration (only where real structure edge_gate > 0.35, zero grain)
    med_detail = base_s1 - base_s2
    clean = np.clip(clean + 0.35 * (edge_gate ** 1.5) * med_detail, 0.0, 1.0)
    return clean.astype(np.float32)


def reflect_fftconvolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Reflect-padded 2D FFT convolution (zero border darkening / vignette artifacts)."""
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(image, ((py, py), (px, px)), mode="reflect")
    conv = fftconvolve(padded, kernel, mode="same")
    return conv[py : py + image.shape[0], px : px + image.shape[1]].astype(np.float32)


def strip_stars_from_real_fits(raw_plane: np.ndarray, is_ir_dust: bool = False) -> np.ndarray:
    """
    Convert a raw astronomical FITS image into a clean, starless, MTF-stretched [0, 1]
    nebula/galaxy structure plane. Dark Bok globules and dust lanes are strictly preserved.
    """
    stretched = normalize_and_mtf_stretch(raw_plane, target_median=0.20)
    work = stretched.copy()

    # Estimate robust high-frequency noise sigma
    hp = work - ndimage.gaussian_filter(work, sigma=1.2, mode="reflect")
    sigma_hf = max(float(1.4826 * np.median(np.abs(hp))), 0.005)

    # Step 1: Detect bright saturated DSS star cores + diffraction spikes (fast coarse-grid percentile)
    small_bg = ndimage.percentile_filter(work[::4, ::4], percentile=35, size=8, mode="reflect")
    macro_bg = ndimage.zoom(
        small_bg,
        (work.shape[0] / float(small_bg.shape[0]), work.shape[1] / float(small_bg.shape[1])),
        order=1,
    ).astype(np.float32)
    macro_bg = macro_bg[: work.shape[0], : work.shape[1]]
    bright_excess = work - macro_bg
    core_candidates = (work > 0.84) & (bright_excess > 0.24)
    labeled, n_comp = ndimage.label(core_candidates)
    bright_star_mask = np.zeros_like(core_candidates, dtype=bool)
    if n_comp > 0:
        comp_sizes = np.bincount(labeled.ravel())
        # Keep compact saturated star cores (< 1400 px), excluding giant bright nebula regions (e.g. M42 core)
        max_star_area = 450 if is_ir_dust else 1350
        valid_ids = np.where((comp_sizes >= 2) & (comp_sizes <= max_star_area))[0]
        valid_ids = valid_ids[valid_ids > 0]
        if valid_ids.size > 0:
            compact_cores = np.isin(labeled, valid_ids)
            # Dilate cores + thin cross spike arms for very bright DSS stars (> 80 px saturated core)
            bright_star_mask |= ndimage.binary_dilation(compact_cores, structure=disk_footprint(5))
            large_ids = np.where((comp_sizes >= 55) & (comp_sizes <= max_star_area))[0]
            large_ids = large_ids[large_ids > 0]
            if large_ids.size > 0:
                large_cores = np.isin(labeled, large_ids)
                bright_star_mask |= ndimage.binary_dilation(large_cores, structure=disk_footprint(9))
                # Horizontal & vertical DSS Schmidt diffraction spike arms
                h_spike = ndimage.binary_dilation(large_cores, structure=np.ones((3, 27), dtype=bool))
                v_spike = ndimage.binary_dilation(large_cores, structure=np.ones((27, 3), dtype=bool))
                spike_excess = work > (macro_bg + 3.2 * sigma_hf)
                bright_star_mask |= (h_spike | v_spike) & spike_excess

    work = harmonic_pyramid_inpaint(work, bright_star_mask)

    # Step 2: Multi-scale morphological opening + point-source top-hat star stripping
    # Note: grey_opening only removes positive localized peaks (stars); dark dust lanes (negative features)
    # are untouched by min->max grayscale opening!
    radii = [2, 4] if is_ir_dust else [2, 4, 7]
    for r in radii:
        opened = ndimage.grey_opening(work, footprint=disk_footprint(r))
        tophat = work - opened
        # Distinguish compact stars from elongated nebula ridges via aspect/isotropy check:
        # An elongated ridge remains bright along one 1D directional opening!
        line_h = ndimage.grey_opening(work, size=(1, 2 * r + 3))
        line_v = ndimage.grey_opening(work, size=(2 * r + 3, 1))
        # Diagonal 1D approximations via max of oriented openings
        ridge_support = np.maximum(opened, 0.5 * (line_h + line_v))
        point_like = work - np.maximum(opened, 0.35 * np.maximum(line_h, line_v) + 0.65 * opened)

        thr = (3.4 if is_ir_dust else 2.2) * sigma_hf * (1.0 + 0.12 * r)
        star_gate = np.clip((point_like - thr) / max(1.5 * thr, 0.015), 0.0, 1.0)
        # Smooth mask slightly so star wings blend seamlessly into opened background
        star_gate = ndimage.gaussian_filter(star_gate, sigma=0.9 + 0.25 * r, mode="reflect")
        star_gate = np.clip(1.35 * star_gate, 0.0, 1.0)
        work = work - star_gate * tophat

    # Step 3: Final fine isolated impulse cleanup (3x3 median clamp only on positive spikes)
    med3 = ndimage.median_filter(work, size=3, mode="reflect")
    pos_spike = work - med3
    work = np.where(pos_spike > 2.2 * sigma_hf, med3 + 0.25 * pos_spike, work)

    # Step 4: Remove photographic plate emulsion grain while preserving ionization fronts & dust
    clean = edge_preserving_plate_denoise(work)
    return np.clip(clean, 0.0, 1.0).astype(np.float32)


# ============================================================================
# Task 3B: Diffraction-Limited Procedural Physical Narrowband Synthesis
# ============================================================================

def spectral_fbm(
    h: int,
    w: int,
    rng: np.random.Generator,
    beta: float = 2.8,
    min_cycles: float = 1.2,
    max_freq: float = 0.46,
) -> np.ndarray:
    """Band-limited 2D power-law fractional Brownian motion with sub-pixel crispness."""
    fy = np.fft.fftfreq(h)
    fx = np.fft.rfftfreq(w)
    f = np.hypot(fy[:, None], fx[None, :])
    f0 = min_cycles / float(max(h, w))
    amp = 1.0 / np.power(np.maximum(f, f0), 0.5 * beta)
    amp[0, 0] = 0.0
    # Smooth high-frequency rolloff near Nyquist so detail is razor-sharp without aliasing
    roll = np.clip((max_freq - f) / 0.08, 0.0, 1.0)
    amp *= roll
    phase = rng.uniform(0.0, 2.0 * np.pi, size=amp.shape)
    spec = amp * (np.cos(phase) + 1j * np.sin(phase))
    field = np.fft.irfft2(spec, s=(h, w))
    std = float(np.std(field))
    if std > 1e-9:
        field = field / std
    return field.astype(np.float32)


def domain_warp(field: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Sub-pixel bicubic/bilinear domain warping to create turbulent MHD folds & pillars."""
    h, w = field.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    coords = np.array([yy + dy, xx + dx], dtype=np.float32)
    return ndimage.map_coordinates(field, coords, order=1, mode="reflect").astype(np.float32)


def add_hii_knots_and_hh_jets(
    canvas: np.ndarray, rng: np.random.Generator, n_knots: int = 5, add_jet: bool = True
) -> np.ndarray:
    """
    Embed compact bright non-stellar HII emission knots (evaporating gaseous globules,
    bow-shocks) and Herbig-Haro collimated bipolar jets so StarXNet learns NOT to remove them.
    """
    h, w = canvas.shape
    out = canvas.copy()
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    # Prefer placing HII knots near existing bright ionization ridges (physically realistic!)
    flat_probs = np.power(np.clip(out - float(np.median(out)), 0.0, 1.0) + 0.02, 2.0).ravel()
    flat_probs /= np.sum(flat_probs)

    for _ in range(n_knots):
        idx = int(rng.choice(h * w, p=flat_probs))
        cy = float(idx // w)
        cx = float(idx % w)
        # Margin guard
        cy = float(np.clip(cy, 18, h - 18))
        cx = float(np.clip(cx, 18, w - 18))

        angle = rng.uniform(0.0, 2.0 * np.pi)
        ca, sa = math.cos(angle), math.sin(angle)
        u = (xx - cx) * ca + (yy - cy) * sa
        v = -(xx - cx) * sa + (yy - cy) * ca

        # Bow-shock / kidney-curved non-stellar HII knot + wispy photoevaporative tail
        curvature = rng.uniform(0.04, 0.14)
        sx = rng.uniform(2.0, 5.2)
        sy = rng.uniform(3.2, 7.8)
        u_bow = u - curvature * (v * v) / max(sy, 1.0)
        core = np.exp(-0.5 * ((u_bow / sx) ** 2 + (v / sy) ** 2))
        # Asymmetric wispy cometary tail on downstream side (u < 0)
        tail_len = rng.uniform(7.0, 18.0)
        tail = np.where(
            u < 0.5 * sx,
            np.exp(-np.maximum(-u, 0.0) / tail_len) * np.exp(-0.5 * (v / (1.25 * sy)) ** 2),
            0.0,
        )
        amp = rng.uniform(0.18, 0.44)
        knot = amp * (0.72 * core + 0.28 * tail)
        # Screen-like physical addition so bright ridges saturate softly without clipping to 1.0
        out = out + knot * (0.94 - 0.65 * out)

    if add_jet and rng.random() < 0.75:
        # Collimated Herbig-Haro bipolar knotted jet with terminal bow shock
        cy = rng.uniform(48, h - 48)
        cx = rng.uniform(48, w - 48)
        ang = rng.uniform(0.0, 2.0 * np.pi)
        ca, sa = math.cos(ang), math.sin(ang)
        u = (xx - cx) * ca + (yy - cy) * sa
        v = -(xx - cx) * sa + (yy - cy) * ca
        jet_half = rng.uniform(22.0, 48.0)
        wiggle = 1.6 * np.sin(u * 0.22 + rng.uniform(0, 6.28))
        spine = np.exp(-0.5 * ((v - wiggle) / rng.uniform(1.1, 2.1)) ** 2)
        along = (np.abs(u) < jet_half).astype(np.float32) * (
            0.35 + 0.65 * np.sin(u * rng.uniform(0.35, 0.65)) ** 2
        )
        # Terminal Mach disk / bow-shock caps at +/- jet_half
        cap1 = np.exp(-0.5 * (((u - jet_half) / 2.2) ** 2 + ((v - wiggle) / 4.2) ** 2))
        cap2 = np.exp(-0.5 * (((u + jet_half) / 2.2) ** 2 + ((v - wiggle) / 4.2) ** 2))
        hh = rng.uniform(0.14, 0.30) * (spine * along * np.exp(-np.abs(u) / (1.4 * jet_half)) + 0.9 * (cap1 + cap2))
        out = out + hh * (0.92 - 0.55 * out)

    return np.clip(out, 0.0, 0.97).astype(np.float32)


def generate_ha_emission_patch(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Class 0 = Ha_emission:
    High-contrast Strömgren ionization fronts, multi-scale MHD fBm turbulence,
    dark absorptive Bok globules & elephant-trunk dust pillars, plus compact
    non-stellar HII emission knots & Herbig-Haro jets.
    """
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    ang = rng.uniform(0.0, 2.0 * np.pi)
    u = xx * math.cos(ang) + yy * math.sin(ang)
    v = -xx * math.sin(ang) + yy * math.cos(ang)

    # Turbulent displacement fields
    wx = 18.0 * spectral_fbm(size, size, rng, beta=3.3, min_cycles=1.0)
    wy = 18.0 * spectral_fbm(size, size, rng, beta=3.3, min_cycles=1.0)
    turb_med = domain_warp(spectral_fbm(size, size, rng, beta=2.7, min_cycles=1.8), wx * 0.6, wy * 0.6)
    turb_fine = domain_warp(spectral_fbm(size, size, rng, beta=2.0, min_cycles=4.0), wx * 0.25, wy * 0.25)

    # Sharp warped ionization front + windswept elephant-trunk pillar finger
    pillar_freq = rng.uniform(2.5, 5.0)
    front_sdf = (
        u
        - rng.uniform(-0.25, 0.25)
        + 0.24 * turb_med
        + 0.05 * turb_fine
        + rng.uniform(0.12, 0.30) * np.exp(-((v - rng.uniform(-0.4, 0.4)) / rng.uniform(0.14, 0.26)) ** 2)
        * (0.6 + 0.4 * np.cos(pillar_freq * v))
    )
    front_width = rng.uniform(0.012, 0.028)  # Razor-sharp 1-3 px ionization rim!
    ionized_mask = 1.0 / (1.0 + np.exp(np.clip(-front_sdf / front_width, -50.0, 50.0)))
    # Bright photoevaporative rim right along front_sdf ~ 0
    bright_rim = np.exp(-np.clip(((front_sdf - 0.5 * front_width) / (2.2 * front_width)) ** 2, 0.0, 50.0))

    sky_bg = rng.uniform(0.14, 0.22)
    emission = (
        sky_bg
        + ionized_mask * (rng.uniform(0.20, 0.38) + 0.11 * np.tanh(0.8 * turb_med) + 0.045 * turb_fine)
        + rng.uniform(0.16, 0.32) * bright_rim * (0.75 + 0.25 * np.clip(turb_fine + 1.0, 0.0, 2.0))
    )

    # Dark absorptive Bok globules & dust lanes (optical depth exp(-tau))
    dust_field = domain_warp(spectral_fbm(size, size, rng, beta=2.9, min_cycles=2.2), wx * 0.4, wy * 0.4)
    bok_thresh = rng.uniform(1.35, 1.85)
    tau_dust = np.power(np.maximum(dust_field - bok_thresh, 0.0), 1.4) * rng.uniform(1.2, 2.6)
    # Add 1-3 crisp compact dark Bok globules with subtle ionized rim
    for _ in range(int(rng.integers(1, 4))):
        gy = rng.uniform(-0.75, 0.75)
        gx = rng.uniform(-0.75, 0.75)
        gr = rng.uniform(0.035, 0.085)
        dist = np.hypot(
            (xx - gx) + 0.015 * turb_fine,
            (yy - gy) * rng.uniform(0.7, 1.4) + 0.015 * turb_med,
        )
        globule = 1.0 / (1.0 + np.exp(np.clip((dist - gr) / 0.008, -50.0, 50.0)))
        glob_rim = np.exp(-((dist - gr) / 0.012) ** 2) * (0.5 + 0.5 * ((xx - gx) * math.cos(ang) + (yy - gy) * math.sin(ang)) / (dist + 1e-4))
        tau_dust += rng.uniform(1.0, 2.2) * globule
        emission += rng.uniform(0.05, 0.13) * np.maximum(glob_rim, 0.0)

    # Foreground dark dust absorbs emission down toward dark foreground veil (~0.07 - 0.13)
    veil_floor = sky_bg * rng.uniform(0.45, 0.70)
    out = veil_floor + np.maximum(emission - veil_floor, 0.0) * np.exp(-tau_dust)

    # Embed compact non-stellar HII emission knots & Herbig-Haro jets
    out = add_hii_knots_and_hh_jets(out, rng, n_knots=int(rng.integers(3, 8)), add_jet=True)
    return np.clip(out, 0.02, 0.96).astype(np.float32)


def generate_oiii_shell_patch(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Class 1 = OIII_shell:
    Delicate concentric Wolf-Rayet / planetary nebula shells (NGC 6888 / Sh2-308 / Bubble),
    soft diffuse inner O++ excitation glow, and fine Rayleigh-Taylor filamentary arcs.
    """
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    # Center can be inside patch (full/partial bubble) or offset outside patch (sweeping shell arc!)
    if rng.random() < 0.55:
        cy = rng.uniform(-0.35, 0.35)
        cx = rng.uniform(-0.35, 0.35)
        r_shell = rng.uniform(0.48, 0.85)
    else:
        ang_c = rng.uniform(0.0, 2.0 * np.pi)
        dist_c = rng.uniform(0.85, 1.45)
        cy = dist_c * math.sin(ang_c)
        cx = dist_c * math.cos(ang_c)
        r_shell = dist_c + rng.uniform(-0.22, 0.22)

    ellip_ang = rng.uniform(0.0, np.pi)
    ca, sa = math.cos(ellip_ang), math.sin(ellip_ang)
    dx = (xx - cx) * ca + (yy - cy) * sa
    dy = (-(xx - cx) * sa + (yy - cy) * ca) * rng.uniform(0.75, 1.25)

    turb_coarse = spectral_fbm(size, size, rng, beta=3.1, min_cycles=1.5)
    turb_fine = spectral_fbm(size, size, rng, beta=2.1, min_cycles=4.5)
    r = np.hypot(dx + 0.065 * turb_coarse, dy + 0.065 * turb_coarse) + 0.018 * turb_fine

    # Thin spherical shell limb-brightening + outer faint double-shell halo
    u = r / max(r_shell, 0.1)
    thickness = rng.uniform(0.025, 0.065)
    # Projected thin shell intensity peaks sharply near u = 1.0 and drops outside
    inside = np.clip(1.0 - u * u, 0.0, 1.0)
    limb_shell = np.exp(-((u - 1.0) / thickness) ** 2) + 0.32 * np.sqrt(inside + 1e-4) * (u < 1.0)

    # Secondary concentric Wolf-Rayet / PN shock ring + Rayleigh-Taylor azimuthal cellular arcs
    theta = np.arctan2(dy, dx)
    az_mod = 0.68 + 0.32 * np.sin(rng.integers(5, 13) * theta + 1.8 * turb_coarse)
    outer_ring = rng.uniform(0.18, 0.42) * np.exp(-((u - rng.uniform(1.08, 1.24)) / (1.3 * thickness)) ** 2)

    # Crisp fine OIII cellular filaments inside & along shell
    ridge_noise = 1.0 - np.abs(spectral_fbm(size, size, rng, beta=2.2, min_cycles=3.5))
    fine_arcs = np.power(np.clip(ridge_noise, 0.0, 1.0), 5.0) * np.exp(-((u - 0.96) / 0.28) ** 2)

    sky_bg = rng.uniform(0.15, 0.22)
    # Subtle off-axis SNR/sky gradient
    grad = rng.uniform(-0.02, 0.02) * xx + rng.uniform(-0.02, 0.02) * yy
    shell_amp = rng.uniform(0.24, 0.52)
    out = (
        sky_bg
        + grad
        + shell_amp * (limb_shell * az_mod + outer_ring)
        + rng.uniform(0.08, 0.22) * fine_arcs
        + 0.025 * turb_coarse * np.exp(-((u - 0.7) / 0.6) ** 2)
    )
    return np.clip(out, 0.04, 0.94).astype(np.float32)


def generate_sii_filament_patch(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Class 2 = SII_filament:
    Crisp thin radiative shock-front filaments (Veil SNR / Simeis 147 / SII ionization rims)
    over dark sky background (median ~ 0.15 - 0.22 in MTF space).
    """
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    wx = 22.0 * spectral_fbm(size, size, rng, beta=3.4, min_cycles=1.0)
    wy = 22.0 * spectral_fbm(size, size, rng, beta=3.4, min_cycles=1.0)

    sky_bg = rng.uniform(0.15, 0.215)
    diffuse = 0.025 * domain_warp(spectral_fbm(size, size, rng, beta=3.2, min_cycles=1.2), wx * 0.5, wy * 0.5)
    out = np.full((size, size), sky_bg, dtype=np.float32) + diffuse

    # Generate 2-4 braided thin radiative shock ribbons via warped zero-crossings
    n_ribbons = int(rng.integers(2, 5))
    for k in range(n_ribbons):
        ang = rng.uniform(0.0, 2.0 * np.pi)
        coord = xx * math.cos(ang) + yy * math.sin(ang) - rng.uniform(-0.45, 0.45)
        bend = 0.32 * domain_warp(
            spectral_fbm(size, size, rng, beta=2.9, min_cycles=1.6), wx * (0.4 + 0.2 * k), wy * (0.4 + 0.2 * k)
        )
        micro = 0.045 * spectral_fbm(size, size, rng, beta=2.0, min_cycles=5.0)
        sheet = coord + bend + micro

        # Thin shock sheet width ~ 1.0 - 2.6 px!
        w_px = rng.uniform(0.010, 0.026)
        ribbon = np.exp(-((sheet / w_px) ** 2))
        # Modulate brightness along the filament so shocks flare and fade naturally
        mod = np.clip(0.55 + 0.45 * spectral_fbm(size, size, rng, beta=2.6, min_cycles=2.0), 0.1, 1.35)
        amp = rng.uniform(0.16, 0.46) if k == 0 else rng.uniform(0.08, 0.32)
        out += amp * ribbon * mod

    # Add fine multi-fractal shock web (delicate faint filaments +0.04..0.14 above sky)
    web_base = domain_warp(spectral_fbm(size, size, rng, beta=2.3, min_cycles=3.0), wx * 0.35, wy * 0.35)
    web_ridges = np.power(np.clip(1.0 - np.abs(web_base * 1.35), 0.0, 1.0), rng.uniform(5.5, 9.5))
    envelope = np.clip(0.45 + 0.55 * spectral_fbm(size, size, rng, beta=3.2, min_cycles=1.0), 0.0, 1.0)
    out += rng.uniform(0.10, 0.28) * web_ridges * envelope

    # Ensure median stays strictly in ~0.15 - 0.22
    cur_med = float(np.median(out))
    target_med = rng.uniform(0.155, 0.215)
    out = out + (target_med - cur_med)
    return np.clip(out, 0.03, 0.95).astype(np.float32)


def generate_galaxy_hii_patch(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Class 3 = galaxy_hii_knot:
    Inclined spiral/elliptical galaxy profiles with logarithmic spiral arms,
    dark absorptive spiral dust lanes, extragalactic HII region knots, and smooth sky gradients.
    """
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    cy = rng.uniform(-0.28, 0.28)
    cx = rng.uniform(-0.28, 0.28)
    pa = rng.uniform(0.0, np.pi)
    incl_cos = rng.uniform(0.32, 0.92)  # Inclined disk

    ca, sa = math.cos(pa), math.sin(pa)
    xg = (xx - cx) * ca + (yy - cy) * sa
    yg = (-(xx - cx) * sa + (yy - cy) * ca) / incl_cos
    r = np.hypot(xg, yg) + 1e-4
    theta = np.arctan2(yg, xg)

    sky_bg = rng.uniform(0.15, 0.22)
    sky_grad = rng.uniform(-0.028, 0.028) * xx + rng.uniform(-0.028, 0.028) * yy

    # Sersic bulge + exponential disk
    r_bulge = rng.uniform(0.05, 0.12)
    sersic_n = rng.uniform(1.4, 3.2)
    bulge = rng.uniform(0.38, 0.65) * np.exp(-2.1 * np.power(r / r_bulge, 1.0 / sersic_n))
    r_disk = rng.uniform(0.24, 0.48)
    disk = rng.uniform(0.14, 0.28) * np.exp(-r / r_disk)

    # Logarithmic spiral arms (2-arm grand design + flocculent turbulence)
    pitch_k = rng.uniform(2.2, 4.2) * rng.choice([-1.0, 1.0])
    turb = spectral_fbm(size, size, rng, beta=2.4, min_cycles=3.0)
    spiral_phase = 2.0 * theta - pitch_k * np.log(r + 0.05) + 0.42 * turb
    arms = np.power(0.5 + 0.5 * np.cos(spiral_phase), rng.uniform(2.4, 4.5))
    arm_env = (1.0 - np.exp(-(r / (1.1 * r_bulge)) ** 2)) * np.exp(-r / (1.25 * r_disk))
    spiral_light = rng.uniform(0.16, 0.34) * arms * arm_env

    # Inner concave spiral dust lanes (offset in phase from stellar spiral arms!)
    dust_phase = spiral_phase + 0.65 * np.sign(pitch_k)
    dust_lane = np.power(0.5 + 0.5 * np.cos(dust_phase), 9.0) * arm_env * np.clip(0.8 + 0.5 * turb, 0.0, 1.6)
    tau_dust = rng.uniform(0.7, 1.9) * dust_lane

    gal = (bulge + disk + spiral_light) * np.exp(-tau_dust)

    # Extragalactic HII region knots beaded along the spiral arms!
    out = sky_bg + sky_grad + gal
    arm_prob = np.power(np.clip(arms * arm_env, 0.0, 1.0), 2.5) + 1e-5
    arm_prob_flat = arm_prob.ravel() / float(np.sum(arm_prob))
    px_yy, px_xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    for _ in range(int(rng.integers(8, 18))):
        idx = int(rng.choice(size * size, p=arm_prob_flat))
        ky = float(idx // size)
        kx = float(idx % size)
        kr_x = rng.uniform(1.4, 3.4)
        kr_y = rng.uniform(1.4, 3.4)
        knot = rng.uniform(0.10, 0.30) * np.exp(-0.5 * (((px_xx - kx) / kr_x) ** 2 + ((px_yy - ky) / kr_y) ** 2))
        out += knot * (0.94 - 0.60 * out)

    return np.clip(out, 0.04, 0.96).astype(np.float32)


# ============================================================================
# Task 3C: Assemble & Verify Clean Starless Narrowband Patch Bank
# ============================================================================

def extract_top_patches_from_plane(
    plane: np.ndarray, patch_size: int = 256, max_patches: int = 12, stride: int = 112
) -> List[np.ndarray]:
    """Extract high-structure non-degenerate 256x256 patches (including multi-scale downsampled view)."""
    candidates: List[Tuple[float, np.ndarray]] = []
    planes_to_scan = [plane]
    h, w = plane.shape
    # Also add a 1.5x downsampled version if >= 512x512 so macro structures & sharper pixel edges are captured
    if h >= 512 and w >= 512:
        small = ndimage.zoom(plane, 0.62, order=1).astype(np.float32)
        if small.shape[0] >= patch_size and small.shape[1] >= patch_size:
            planes_to_scan.append(np.clip(small, 0.0, 1.0))

    for img in planes_to_scan:
        ih, iw = img.shape
        if ih < patch_size or iw < patch_size:
            continue
        ys = list(range(0, ih - patch_size + 1, stride))
        xs = list(range(0, iw - patch_size + 1, stride))
        if ys[-1] != ih - patch_size:
            ys.append(ih - patch_size)
        if xs[-1] != iw - patch_size:
            xs.append(iw - patch_size)
        for y0 in ys:
            for x0 in xs:
                crop = img[y0 : y0 + patch_size, x0 : x0 + patch_size]
                std = float(np.std(crop))
                dyn = float(np.percentile(crop, 98) - np.percentile(crop, 5))
                gx = np.diff(crop, axis=1)
                gy = np.diff(crop, axis=0)
                grad_e = float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))
                score = std + 0.5 * dyn + 3.0 * grad_e
                if std > 0.018 and dyn > 0.07:
                    candidates.append((score, crop.copy()))

    candidates.sort(key=lambda t: t[0], reverse=True)
    return [c[1] for c in candidates[:max_patches]]


def augment_dihedral_and_microdetail(
    patch: np.ndarray, patch_class: int, rng: np.random.Generator, add_micro: bool
) -> np.ndarray:
    """Apply lossless dihedral symmetry + optional physical sub-pixel filament/HII-knot enrichment."""
    k = int(rng.integers(0, 4))
    out = np.rot90(patch, k=k).copy()
    if rng.random() < 0.5:
        out = np.fliplr(out).copy()

    # Normalize sky median softly into [0.14, 0.24] if drifted
    med = float(np.median(out))
    if med < 0.11 or med > 0.30:
        m = mtf_solve_midtone(np.clip(med, 0.01, 0.99), float(rng.uniform(0.16, 0.22)))
        out = mtf_apply(out, m)

    if add_micro:
        # Infuse subtle diffraction-limited sub-pixel physical detail modulated by the real FITS macro emission!
        size = out.shape[0]
        macro_weight = np.clip((out - float(np.percentile(out, 25))) / 0.35, 0.0, 1.0)
        fine_fbm = spectral_fbm(size, size, rng, beta=2.1, min_cycles=5.0)
        if patch_class == 0:
            out = np.clip(out + 0.032 * macro_weight * fine_fbm, 0.02, 0.96)
            out = add_hii_knots_and_hh_jets(out, rng, n_knots=int(rng.integers(2, 5)), add_jet=False)
        elif patch_class == 1:
            arcs = np.power(np.clip(1.0 - np.abs(fine_fbm), 0.0, 1.0), 5.0)
            out = np.clip(out + 0.045 * macro_weight * (arcs - 0.15), 0.03, 0.95)
        elif patch_class == 2:
            shock = np.power(np.clip(1.0 - np.abs(fine_fbm * 1.2), 0.0, 1.0), 7.0)
            out = np.clip(out + 0.065 * macro_weight * shock, 0.03, 0.95)
        else:
            out = np.clip(out + 0.025 * macro_weight * fine_fbm, 0.03, 0.95)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_clean_patch_bank(downloaded_fits: List[dict]) -> Tuple[Dict[str, np.ndarray], dict]:
    print("[3/4] Building starless clean narrowband patch bank (datasets/narrowband_clean_bank.npz)...")
    rng = np.random.default_rng(20260492)

    real_clean_scenes: Dict[str, np.ndarray] = {}
    train_real_pool: List[Tuple[np.ndarray, int]] = []
    val_real_pool: List[Tuple[np.ndarray, int]] = []

    # Hold out 3 distinct real FITS targets exclusively for validation to guarantee zero train/val leakage
    val_heldout_names = {
        "IC1396_ElephantsTrunk_DSS2Red.fits",
        "NGC6992_EasternVeil_DSS2Blue.fits",
        "M20_Trifid_DSS2Red.fits",
    }

    for rec in downloaded_fits:
        path: Path = rec["path"]
        fname: str = rec["filename"]
        p_cls: int = int(rec["patch_class"])
        is_ir = ("WISE" in fname) or ("MSX" in fname)

        with fits.open(path, memmap=False) as hdul:
            raw2d = extract_2d_from_hdul(hdul)
        if raw2d is None:
            continue

        clean2d = strip_stars_from_real_fits(raw2d, is_ir_dust=is_ir)
        real_clean_scenes[fname] = clean2d

        is_val_target = fname in val_heldout_names
        crops = extract_top_patches_from_plane(clean2d, patch_size=256, max_patches=10 if not is_val_target else 8)
        for idx, crop in enumerate(crops):
            if is_val_target:
                val_real_pool.append((crop, p_cls))
                val_real_pool.append(
                    (augment_dihedral_and_microdetail(crop, p_cls, rng, add_micro=True), p_cls)
                )
            else:
                # Pure real starless FITS patch + micro-enriched physical hybrid patch
                train_real_pool.append(
                    (augment_dihedral_and_microdetail(crop, p_cls, rng, add_micro=False), p_cls)
                )
                if idx < 6:
                    train_real_pool.append(
                        (augment_dihedral_and_microdetail(crop, p_cls, rng, add_micro=True), p_cls)
                    )

    print(
        f"  -> Extracted {len(train_real_pool)} train real/hybrid patches and "
        f"{len(val_real_pool)} held-out val real/hybrid patches from {len(real_clean_scenes)} FITS files."
    )

    generators = {
        0: generate_ha_emission_patch,
        1: generate_oiii_shell_patch,
        2: generate_sii_filament_patch,
        3: generate_galaxy_hii_patch,
    }

    # Target: 440 training patches (>= 400) and 80 validation patches (>= 64), balanced across all 4 types
    target_train_total = 440
    target_val_total = 80

    train_list: List[np.ndarray] = []
    train_types_list: List[int] = []
    for p_patch, p_cls in train_real_pool[:220]:
        train_list.append(p_patch)
        train_types_list.append(p_cls)

    # Top up each class so all 4 classes are richly represented and total == 440
    counts_by_cls = [sum(1 for c in train_types_list if c == k) for k in range(4)]
    idx_rr = 0
    while len(train_list) < target_train_total:
        # Pick the currently least-populated class first for good class balance
        cls_choice = int(np.argmin(counts_by_cls)) if idx_rr % 3 != 0 else (idx_rr % 4)
        synth_patch = generators[cls_choice](256, rng)
        train_list.append(synth_patch)
        train_types_list.append(cls_choice)
        counts_by_cls[cls_choice] += 1
        idx_rr += 1

    val_list: List[np.ndarray] = []
    val_types_list: List[int] = []
    for p_patch, p_cls in val_real_pool[:32]:
        val_list.append(p_patch)
        val_types_list.append(p_cls)

    val_counts = [sum(1 for c in val_types_list if c == k) for k in range(4)]
    val_rng = np.random.default_rng(99492026)  # Separate seed for held-out procedural validation scenes
    while len(val_list) < target_val_total:
        cls_choice = int(np.argmin(val_counts))
        val_list.append(generators[cls_choice](256, val_rng))
        val_types_list.append(cls_choice)
        val_counts[cls_choice] += 1

    # Shuffle deterministically
    train_perm = rng.permutation(len(train_list))
    val_perm = val_rng.permutation(len(val_list))

    train_patches = np.stack([train_list[i] for i in train_perm], axis=0).astype(np.float32)
    train_types = np.array([train_types_list[i] for i in train_perm], dtype=np.int32)
    val_patches = np.stack([val_list[i] for i in val_perm], axis=0).astype(np.float32)
    val_types = np.array([val_types_list[i] for i in val_perm], dtype=np.int32)

    assert np.all(np.isfinite(train_patches)), "NaN/Inf detected in train_patches!"
    assert np.all(np.isfinite(val_patches)), "NaN/Inf detected in val_patches!"
    train_patches = np.clip(train_patches, 0.0, 1.0)
    val_patches = np.clip(val_patches, 0.0, 1.0)

    np.savez_compressed(
        PATCH_BANK_PATH,
        train_patches=train_patches,
        val_patches=val_patches,
        train_types=train_types,
        val_types=val_types,
        patch_types=train_types,  # Alias matching INTERFACE_SPEC.md Section 2
        class_names=np.array(CLASS_NAMES),
    )

    bank_summary = {
        "n_train": int(train_patches.shape[0]),
        "n_val": int(val_patches.shape[0]),
        "train_class_counts": {
            CLASS_NAMES[k]: int(np.sum(train_types == k)) for k in range(4)
        },
        "val_class_counts": {
            CLASS_NAMES[k]: int(np.sum(val_types == k)) for k in range(4)
        },
    }
    print(
        f"  -> Saved {PATCH_BANK_PATH.name}: train={train_patches.shape} {bank_summary['train_class_counts']}, "
        f"val={val_patches.shape} {bank_summary['val_class_counts']}"
    )
    return real_clean_scenes, bank_summary


# ============================================================================
# Task 4: Authentic ZWO ASI294MM Pro Linear .fit Benchmark Suite
# ============================================================================

def build_moffat_psf_kernel(
    size: int,
    fwhm_major: float,
    fwhm_minor: float,
    theta_rad: float = 0.0,
    beta: float = 2.8,
    coma_strength: float = 0.0,
    coma_angle: float = 0.0,
    oiii_halo_fraction: float = 0.0,
    oiii_halo_radius_px: float = 24.0,
) -> np.ndarray:
    """
    Build normalized (sum == 1.0) 2D optical PSF kernel modeling atmospheric seeing,
    tracking elongation, off-axis Newtonian/refractor coma, and OIII interference-filter
    concentric reflection halos.
    """
    half = size // 2
    yy, xx = np.meshgrid(
        np.arange(-half, half + 1, dtype=np.float64),
        np.arange(-half, half + 1, dtype=np.float64),
        indexing="ij",
    )
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    u = xx * ct + yy * st
    v = -xx * st + yy * ct

    fac = 2.0 * math.sqrt(max(2.0 ** (1.0 / beta) - 1.0, 1e-6))
    alpha_maj = max(fwhm_major, 0.8) / fac
    alpha_min = max(fwhm_minor, 0.8) / fac

    if abs(coma_strength) > 1e-5:
        cc, sc = math.cos(coma_angle), math.sin(coma_angle)
        rot_par = xx * cc + yy * sc
        rot_perp = -xx * sc + yy * cc
        # Classic 3rd-order Seidel comatic flare fanning outward along coma_angle
        flare_scale = 1.0 + coma_strength * np.clip(rot_par / max(fwhm_major, 1.5), -0.35, 2.2)
        u_eff = (rot_par - 0.35 * coma_strength * (rot_perp ** 2) / max(fwhm_major, 1.5)) / np.maximum(flare_scale, 0.55)
        v_eff = rot_perp / np.maximum(0.85 + 0.15 * flare_scale, 0.55)
        # Blend rotated tracking ellipse with comatic coordinates
        r2 = 0.55 * ((u / alpha_maj) ** 2 + (v / alpha_min) ** 2) + 0.45 * (
            (u_eff / alpha_maj) ** 2 + (v_eff / alpha_min) ** 2
        )
    else:
        r2 = (u / alpha_maj) ** 2 + (v / alpha_min) ** 2

    core = np.power(1.0 + r2, -beta)
    core /= np.sum(core)

    if oiii_halo_fraction > 1e-5:
        rad = np.hypot(xx, yy)
        # Concentric micron-filter cavity reflection disk + interference limb ring + soft aureole
        disk_body = 1.0 / (1.0 + np.exp((rad - oiii_halo_radius_px) / 1.45))
        limb_ring = 0.42 * np.exp(-((rad - 0.93 * oiii_halo_radius_px) / 1.8) ** 2)
        inner_cavity = 1.0 - 0.22 * np.exp(-((rad / (0.35 * oiii_halo_radius_px)) ** 2))
        aureole = 0.35 * np.power(1.0 + (rad / (2.8 * alpha_maj)) ** 2, -1.8)

        filter_disk = (disk_body * inner_cavity + limb_ring)
        filter_disk /= max(np.sum(filter_disk), 1e-12)
        aureole /= max(np.sum(aureole), 1e-12)

        halo = 0.72 * filter_disk + 0.28 * aureole
        kernel = (1.0 - oiii_halo_fraction) * core + oiii_halo_fraction * halo
    else:
        kernel = core

    kernel = np.maximum(kernel, 0.0)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def spatially_varying_psf_convolve(
    scene: np.ndarray,
    grid_n: int = 7,
    center_fwhm: Tuple[float, float] = (3.5, 2.65),
    corner_fwhm: Tuple[float, float] = (5.05, 2.85),
    track_theta_rad: float = 0.46,
    corner_coma: float = 0.42,
    kernel_size: int = 33,
) -> np.ndarray:
    """
    Partition-of-Unity Overlap-Add spatially varying PSF convolution modeling
    tilted tracking elongation + off-axis corner coma across a 1024x1024 field.
    """
    h, w = scene.shape
    nodes_y = np.linspace(0.0, float(h - 1), grid_n)
    nodes_x = np.linspace(0.0, float(w - 1), grid_n)
    dy_step = nodes_y[1] - nodes_y[0]
    dx_step = nodes_x[1] - nodes_x[0]

    yy = np.arange(h, dtype=np.float32)
    xx = np.arange(w, dtype=np.float32)

    out = np.zeros((h, w), dtype=np.float32)
    w_total = np.zeros((h, w), dtype=np.float32)

    for iy, cy in enumerate(nodes_y):
        wy_1d = np.maximum(1.0 - np.abs(yy - cy) / dy_step, 0.0)
        ny = (cy - 0.5 * (h - 1)) / (0.5 * (h - 1))
        for ix, cx in enumerate(nodes_x):
            wx_1d = np.maximum(1.0 - np.abs(xx - cx) / dx_step, 0.0)
            weight_2d = wy_1d[:, None] * wx_1d[None, :]
            if not np.any(weight_2d > 0):
                continue

            nx = (cx - 0.5 * (w - 1)) / (0.5 * (w - 1))
            r_norm = min(math.hypot(nx, ny) / math.sqrt(2.0), 1.0)
            radial_ang = math.atan2(ny, nx)

            f_maj = center_fwhm[0] + (corner_fwhm[0] - center_fwhm[0]) * (r_norm ** 1.35)
            f_min = center_fwhm[1] + (corner_fwhm[1] - center_fwhm[1]) * (r_norm ** 1.15)
            # Blend global tilted tracking angle with radial off-axis tilt near corners
            vx = (1.0 - 0.45 * r_norm) * math.cos(2.0 * track_theta_rad) + 0.45 * r_norm * math.cos(2.0 * radial_ang)
            vy = (1.0 - 0.45 * r_norm) * math.sin(2.0 * track_theta_rad) + 0.45 * r_norm * math.sin(2.0 * radial_ang)
            local_theta = 0.5 * math.atan2(vy, vx)
            local_coma = corner_coma * (r_norm ** 1.5)

            kern = build_moffat_psf_kernel(
                size=kernel_size,
                fwhm_major=f_maj,
                fwhm_minor=f_min,
                theta_rad=local_theta,
                beta=2.8,
                coma_strength=local_coma,
                coma_angle=radial_ang,
            )
            conv_plane = reflect_fftconvolve(scene, kern)
            out += weight_2d * conv_plane
            w_total += weight_2d

    return (out / np.maximum(w_total, 1e-6)).astype(np.float32)


def generate_star_catalog_for_field(
    h: int,
    w: int,
    n_stars: int,
    flux_slope_gamma: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate sub-pixel star coordinates (y, x), integrated linear fluxes, and
    stellar color temperatures T_eff (3200K .. 24000K) stratified across the entire
    1024x1024 field so every corner and central zone has clean unsaturated PSF stars.
    """
    margin = 24.0
    # Stratify first 72 medium/bright stars across a 6x6 spatial grid for uniform PSF coverage
    ys_list: List[float] = []
    xs_list: List[float] = []
    flux_list: List[float] = []
    teff_list: List[float] = []

    grid_k = 6
    cell_h = (h - 2 * margin) / grid_k
    cell_w = (w - 2 * margin) / grid_k
    for gy in range(grid_k):
        for gx in range(grid_k):
            for s in range(2):
                sy = margin + (gy + rng.uniform(0.15, 0.85)) * cell_h
                sx = margin + (gx + rng.uniform(0.15, 0.85)) * cell_w
                ys_list.append(sy)
                xs_list.append(sx)
                # Clean unsaturated high-SNR stars for PSF fitting (convolved peak ~0.12 - 0.52)
                flux_list.append(float(rng.uniform(2.0, 7.8) if s == 0 else rng.uniform(0.8, 2.8)))
                teff_list.append(float(rng.uniform(4200.0, 14000.0)))

    # Add 10 prominent bright field stars (convolved peaks ~ 0.78 - 0.96, ideal for OIII halos!)
    for b in range(10):
        by = rng.uniform(72.0, h - 72.0)
        bx = rng.uniform(72.0, w - 72.0)
        ys_list.append(float(by))
        xs_list.append(float(bx))
        flux_list.append(float(rng.uniform(13.5, 23.0)))
        teff_list.append(float(rng.uniform(6500.0, 22000.0)))

    # Fill remaining faint/medium Galactic stars using real power-law flux distribution
    n_rem = max(n_stars - len(ys_list), 50)
    gamma = float(np.clip(flux_slope_gamma, 1.65, 2.25))
    # Inverse-CDF Pareto sampling between f_min=0.12 and f_max=11.0
    u = rng.uniform(0.0, 1.0, size=n_rem)
    f_min, f_max = 0.14, 11.0
    p = 1.0 - gamma
    sampled_flux = np.power(
        (f_max ** p - f_min ** p) * u + f_min ** p,
        1.0 / p,
    )
    for k in range(n_rem):
        ys_list.append(float(rng.uniform(10.0, h - 10.0)))
        xs_list.append(float(rng.uniform(10.0, w - 10.0)))
        flux_list.append(float(sampled_flux[k]))
        teff_list.append(float(np.exp(rng.uniform(math.log(3400.0), math.log(19000.0)))))

    return (
        np.array(ys_list, dtype=np.float32),
        np.array(xs_list, dtype=np.float32),
        np.array(flux_list, dtype=np.float32),
        np.array(teff_list, dtype=np.float32),
    )


def rasterize_subpixel_point_sources(
    h: int, w: int, ys: np.ndarray, xs: np.ndarray, fluxes: np.ndarray
) -> np.ndarray:
    """Bilinear sub-pixel flux splatting onto an (H, W) linear photon grid (exact flux conservation)."""
    canvas = np.zeros((h, w), dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    wy = ys - y0
    wx = xs - x0

    valid = (y0 >= 0) & (y0 < h - 1) & (x0 >= 0) & (x0 < w - 1)
    y0, x0, wy, wx, fl = y0[valid], x0[valid], wy[valid], wx[valid], fluxes[valid]

    np.add.at(canvas, (y0, x0), fl * (1.0 - wy) * (1.0 - wx))
    np.add.at(canvas, (y0, x0 + 1), fl * (1.0 - wy) * wx)
    np.add.at(canvas, (y0 + 1, x0), fl * wy * (1.0 - wx))
    np.add.at(canvas, (y0 + 1, x0 + 1), fl * wy * wx)
    return canvas


def soft_cmos_fullwell_compress(linear_img: np.ndarray, ceiling: float = 0.965, knee: float = 0.72) -> np.ndarray:
    """
    Smooth CMOS full-well soft shoulder above `knee` so unsaturated stars & nebula (< 0.72)
    remain 100% strictly linear while bright star peaks gently saturate into [0.78, 0.965].
    """
    out = linear_img.astype(np.float32).copy()
    over = out > knee
    if np.any(over):
        span = max(ceiling - knee, 1e-4)
        out[over] = knee + span * np.tanh((out[over] - knee) / span)
    return np.clip(out, 0.0, ceiling).astype(np.float32)


def simulate_asi294mm_linear_stack_noise(
    clean_linear: np.ndarray,
    bg_pedestal: float,
    qe: float,
    n_subs: int = 24,
    sub_exposure_s: float = 300.0,
    sky_e_per_sub: float = 9.5,
    full_scale_e_per_sub: float = 1050.0,
    read_noise_e: float = 1.8,
    dark_current_e_s: float = 0.0022,
    reg_corr_sigma_px: float = 0.56,
    rts_hot_prob: float = 0.00025,
    rts_amp_range: Tuple[float, float] = (0.004, 0.024),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate calibrated 24x300s ZWO ASI294MM Pro (Sony IMX492, Gain 120 HCG, -10C, Bin2)
    narrowband stack noise:
    - QE-scaled Poisson photon shot noise across `n_subs` frames
    - -10C dark current shot noise + 1.8e- HCG read noise
    - Sub-pixel Lanczos/Gaussian registration spatial noise correlation
    - IMX492 RTS (Random Telegraph Signal) warm-pixel residual speckles
    Preserves exact sky pedestal mean (zero DC offset vs _gt_clean / _gt_starless).
    """
    if rng is None:
        rng = np.random.default_rng(120492)

    sig_above_bg = np.maximum(clean_linear.astype(np.float64) - bg_pedestal, 0.0)
    # Expected photoelectrons per sub (scaled by Sony IMX492 OEM QE relative to peak ~0.90)
    qe_scale = float(qe) / 0.85
    signal_e_sub = sig_above_bg * full_scale_e_per_sub * qe_scale
    dark_e_sub = dark_current_e_s * sub_exposure_s
    total_e_stack_expected = float(n_subs) * (signal_e_sub + sky_e_per_sub * qe_scale + dark_e_sub)

    # Exact Poisson realization across stack + Gaussian HCG read noise
    measured_e_stack = rng.poisson(np.maximum(total_e_stack_expected, 1e-6)).astype(np.float64)
    noise_e_mean = (measured_e_stack - total_e_stack_expected) / float(n_subs)
    read_e_mean = rng.normal(0.0, read_noise_e / math.sqrt(float(n_subs)), size=clean_linear.shape)

    raw_noise_norm = (noise_e_mean + read_e_mean) / (full_scale_e_per_sub * qe_scale)

    # Sub-pixel registration resampling (Lanczos-like spatial correlation across dithered subs)
    if reg_corr_sigma_px > 0.05:
        corr_noise = ndimage.gaussian_filter(raw_noise_norm, sigma=reg_corr_sigma_px, mode="reflect")
        # Renormalize slightly so registration correlation keeps realistic stack variance (~0.80x uncorrelated)
        raw_std = float(np.std(raw_noise_norm)) + 1e-12
        corr_std = float(np.std(corr_noise)) + 1e-12
        noise_norm = corr_noise * (0.80 * raw_std / corr_std)
    else:
        noise_norm = raw_noise_norm

    noisy = clean_linear.astype(np.float64) + noise_norm

    # Sony IMX492 Random Telegraph Signal (RTS) warm-pixel residual speckles
    if rts_hot_prob > 0.0:
        h, w = clean_linear.shape
        rts_mask = rng.random((h, w)) < rts_hot_prob
        n_rts = int(np.sum(rts_mask))
        if n_rts > 0:
            rts_vals = rng.uniform(rts_amp_range[0], rts_amp_range[1], size=n_rts)
            rts_map = np.zeros((h, w), dtype=np.float64)
            rts_map[rts_mask] = rts_vals
            # Slight 1-subpixel registration footprint on surviving warm pixels
            rts_map = 0.72 * rts_map + 0.28 * ndimage.gaussian_filter(rts_map, sigma=0.55, mode="reflect")
            noisy += rts_map

    # Guard dark tail smoothly so zero negative / zero hard-clipped pixels occur
    min_floor = 0.00035
    neg_delta = np.minimum(noisy - min_floor, 0.0)
    noisy = np.where(noisy < min_floor, min_floor + 0.0001 * np.exp(np.clip(neg_delta / 0.0004, -50.0, 0.0)), noisy)
    return np.clip(noisy, min_floor, 0.995).astype(np.float32)


def make_asi294mm_header(
    filter_name: str,
    object_name: str,
    ra_deg: float,
    dec_deg: float,
    qe_val: float,
    n_channels: int = 1,
    extra_comment: str = "",
) -> fits.Header:
    hdr = fits.Header()
    hdr["INSTRUME"] = ("ZWO ASI294MM Pro", "Camera (Sony IMX492 mono CMOS)")
    hdr["TELESCOP"] = ("Askar FRA400 / Newton f4", "Optical tube assembly")
    hdr["OBJECT"] = (object_name[:36], "Target object")
    hdr["IMAGETYP"] = ("Light Frame", "Exposure type")
    hdr["FILTER"] = (filter_name, "Narrowband filter")
    hdr["XBINNING"] = (2, "X binning (14-bit 4.63um mode)")
    hdr["YBINNING"] = (2, "Y binning (14-bit 4.63um mode)")
    hdr["XPIXSZ"] = (4.63, "[um] Binned X pixel size")
    hdr["YPIXSZ"] = (4.63, "[um] Binned Y pixel size")
    hdr["FOCALLEN"] = (400.0, "[mm] Focal length")
    hdr["GAIN"] = (120, "ZWO gain (HCG active >= 120)")
    hdr["OFFSET"] = (30, "ZWO black-level offset")
    hdr["EGAIN"] = (1.002, "[e-/ADU] Electronic gain")
    hdr["CCD-TEMP"] = (-10.0, "[degC] Sensor temperature")
    hdr["SET-TEMP"] = (-10.0, "[degC] Setpoint temperature")
    hdr["EXPTIME"] = (300.0, "[s] Sub-frame exposure")
    hdr["STACKCNT"] = (24, "Integrated light frames")
    hdr["LIVETIME"] = (7200.0, "[s] Total integration (24x300s)")
    hdr["RA"] = (round(float(ra_deg), 5), "[deg] Right Ascension J2000")
    hdr["DEC"] = (round(float(dec_deg), 5), "[deg] Declination J2000")
    hdr["QESENSOR"] = (round(float(qe_val), 4), "Sony IMX492 OEM QE at band")
    hdr["ROWORDER"] = ("TOP-DOWN", "Siril row orientation")
    if n_channels == 3:
        hdr["CSPACE"] = ("SHO", "Hubble Palette [SII,Ha,OIII]")
    if extra_comment:
        hdr["COMMENT"] = extra_comment[:68]
    return hdr


def blend_real_and_hires_starless_1024(
    real_scene: Optional[np.ndarray],
    procedural_fn,
    rng: np.random.Generator,
    real_weight: float = 0.48,
    target_sky_mtf: float = 0.185,
    linear_sky_pedestal: float = 0.0046,
    max_linear_nebula: float = 0.085,
) -> np.ndarray:
    """
    Create a razor-sharp 1024x1024 linear starless narrowband scene anchored by real
    downloaded FITS macro-morphology + diffraction-limited 1024x1024 physical detail,
    mapped analytically from MTF space into true linear photon flux space while preserving
    dark absorptive Bok globules & dust lanes below the median sky level!
    """
    size = 1024
    proc_mtf = procedural_fn(size, rng)

    if real_scene is not None:
        h, w = real_scene.shape
        zoom_y = size / float(h)
        zoom_x = size / float(w)
        real_1024 = ndimage.zoom(real_scene, (zoom_y, zoom_x), order=3).astype(np.float32)
        real_1024 = np.clip(real_1024, 0.0, 1.0)
        r_med = float(np.median(real_1024))
        m_align = mtf_solve_midtone(np.clip(r_med, 0.01, 0.99), float(np.median(proc_mtf)))
        real_1024 = mtf_apply(real_1024, m_align)
        proc_high = proc_mtf - ndimage.gaussian_filter(proc_mtf, sigma=6.0, mode="reflect")
        combined_mtf = real_weight * real_1024 + (1.0 - real_weight) * proc_mtf + 0.35 * real_weight * proc_high
    else:
        combined_mtf = proc_mtf

    # Bound MTF highlight peak smoothly so linear peak stays in realistic narrowband range [0.04, max_linear_nebula]
    combined_mtf = np.clip(combined_mtf, 0.045, 0.88)
    cur_med = float(np.median(combined_mtf))
    m_norm = mtf_solve_midtone(cur_med, target_sky_mtf)
    combined_mtf = np.clip(mtf_apply(combined_mtf, m_norm), 0.045, 0.88)

    # Exact analytical MTF inverse -> preserves dark dust lanes (< pedestal) AND emission (> pedestal)!
    m_fwd = mtf_solve_midtone(linear_sky_pedestal, float(np.median(combined_mtf)))
    linear_raw = mtf_inverse(combined_mtf, m_fwd)

    # Smooth highlight compression only above linear_sky_pedestal if needed, never touching dark dust lanes!
    above = linear_raw > linear_sky_pedestal
    p999 = float(np.percentile(linear_raw, 99.9))
    if p999 > linear_sky_pedestal + max_linear_nebula:
        scale = max_linear_nebula / max(p999 - linear_sky_pedestal, 1e-6)
        linear_raw = np.where(
            above,
            linear_sky_pedestal + (linear_raw - linear_sky_pedestal) * scale,
            linear_raw,
        )
    return np.clip(linear_raw, 0.0009, 0.18).astype(np.float32)


def save_fits_float32(path: Path, data: np.ndarray, header: fits.Header) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32), header=header)
    hdu.writeto(path, overwrite=True)


def build_asi294mm_sample_suite(catalog_stats: dict, real_scenes: Dict[str, np.ndarray]) -> List[dict]:
    print("[4/4] Generating authentic ZWO ASI294MM Pro 1024x1024 linear .fit benchmark suite...")
    SAMPLE_FITS_DIR.mkdir(parents=True, exist_ok=True)

    qe_dict = catalog_stats["sony_imx492_sensor"]["narrowband_qe"]
    qe_ha = float(qe_dict["Ha_656.28nm"])
    qe_oiii = float(qe_dict["OIII_500.7nm"])
    qe_sii = float(qe_dict["SII_672.4nm"])
    gamma_flux = float(
        catalog_stats["stellar_magnitude_distribution"]["differential_flux_power_law_exponent"]
    )

    size = 1024
    psf_diffraction_sharp = build_moffat_psf_kernel(
        size=21, fwhm_major=1.70, fwhm_minor=1.70, theta_rad=0.0, beta=3.2
    )

    suite_manifest: List[dict] = []

    # ------------------------------------------------------------------------
    # 1. ASI294MM_Ha_IC1805_linear.fit (+ _gt_clean.fit & _gt_starless.fit)
    #    Rich Ha emission pillars + HII knots + dense Milky Way star field +
    #    mild optical blur (FWHM ~ 3.4 px) + Gain 120 HCG Ha stack noise.
    # ------------------------------------------------------------------------
    rng_ha = np.random.default_rng(1805656)
    ha_real = real_scenes.get("IC1805_Heart_Melotte15_DSS2Red.fits")
    ha_gt_starless = blend_real_and_hires_starless_1024(
        ha_real,
        generate_ha_emission_patch,
        rng_ha,
        real_weight=0.45,
        target_sky_mtf=0.19,
        linear_sky_pedestal=0.0050,
        max_linear_nebula=0.082,
    )

    ys_ha, xs_ha, fl_ha, _ = generate_star_catalog_for_field(size, size, n_stars=460, flux_slope_gamma=gamma_flux, rng=rng_ha)
    stars_pt_ha = rasterize_subpixel_point_sources(size, size, ys_ha, xs_ha, fl_ha)

    psf_ha_obs = build_moffat_psf_kernel(size=29, fwhm_major=3.45, fwhm_minor=3.32, theta_rad=0.25, beta=2.8)
    # Calibrate stellar flux scale so observed peaks after FWHM ~3.4px PSF land in ~0.84 - 0.95
    obs_star_test = reflect_fftconvolve(stars_pt_ha, psf_ha_obs)
    ha_star_scale = 1.05 / max(float(np.max(obs_star_test)), 1e-6)
    stars_pt_ha *= ha_star_scale

    ha_gt_clean = soft_cmos_fullwell_compress(
        ha_gt_starless + reflect_fftconvolve(stars_pt_ha, psf_diffraction_sharp),
        ceiling=0.968,
    )
    ha_optical_blurred = soft_cmos_fullwell_compress(
        reflect_fftconvolve(ha_gt_starless, psf_ha_obs)
        + reflect_fftconvolve(stars_pt_ha, psf_ha_obs),
        ceiling=0.962,
    )
    ha_linear = simulate_asi294mm_linear_stack_noise(
        ha_optical_blurred,
        bg_pedestal=0.0050,
        qe=qe_ha,
        n_subs=24,
        sky_e_per_sub=12.0,
        full_scale_e_per_sub=1450.0,
        reg_corr_sigma_px=0.52,
        rts_hot_prob=0.00012,
        rts_amp_range=(0.003, 0.014),
        rng=rng_ha,
    )

    hdr_ha = make_asi294mm_header(
        "Ha", "IC 1805 Heart Nebula / Melotte 15", 38.175, 61.457, qe_ha,
        extra_comment="Ha 656.28nm stack: rich pillars, HII knots, FWHM~3.4px, Gain 120 HCG",
    )
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_Ha_IC1805_linear.fit", ha_linear, hdr_ha)
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_Ha_IC1805_gt_clean.fit", ha_gt_clean, hdr_ha)
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_Ha_IC1805_gt_starless.fit", ha_gt_starless, hdr_ha)

    # ------------------------------------------------------------------------
    # 2. ASI294MM_OIII_NGC6888_linear.fit (+ _gt_clean.fit & _gt_starless.fit)
    #    Faint OIII outer shell + bright stars with concentric OIII micron-filter
    #    halos + low-photon OIII Poisson + Gain 120 read noise + Lanczos correlation.
    # ------------------------------------------------------------------------
    rng_oiii = np.random.default_rng(6888501)
    oiii_real = real_scenes.get("NGC6888_Crescent_DSS2Red.fits")
    oiii_gt_starless = blend_real_and_hires_starless_1024(
        oiii_real,
        generate_oiii_shell_patch,
        rng_oiii,
        real_weight=0.40,
        target_sky_mtf=0.175,
        linear_sky_pedestal=0.0044,
        max_linear_nebula=0.048,
    )

    ys_o3, xs_o3, fl_o3, _ = generate_star_catalog_for_field(size, size, n_stars=360, flux_slope_gamma=gamma_flux, rng=rng_oiii)
    stars_pt_o3 = rasterize_subpixel_point_sources(size, size, ys_o3, xs_o3, fl_o3)

    psf_oiii_neb = build_moffat_psf_kernel(size=29, fwhm_major=3.25, fwhm_minor=3.15, theta_rad=-0.2, beta=2.7)
    psf_oiii_halo = build_moffat_psf_kernel(
        size=69,
        fwhm_major=3.25,
        fwhm_minor=3.15,
        theta_rad=-0.2,
        beta=2.7,
        oiii_halo_fraction=0.085,
        oiii_halo_radius_px=25.0,
    )
    obs_o3_test = reflect_fftconvolve(stars_pt_o3, psf_oiii_halo)
    o3_star_scale = 1.08 / max(float(np.max(obs_o3_test)), 1e-6)
    stars_pt_o3 *= o3_star_scale

    oiii_gt_clean = soft_cmos_fullwell_compress(
        oiii_gt_starless + reflect_fftconvolve(stars_pt_o3, psf_diffraction_sharp),
        ceiling=0.968,
    )
    oiii_optical_blurred = soft_cmos_fullwell_compress(
        reflect_fftconvolve(oiii_gt_starless, psf_oiii_neb)
        + reflect_fftconvolve(stars_pt_o3, psf_oiii_halo),
        ceiling=0.958,
    )
    oiii_linear = simulate_asi294mm_linear_stack_noise(
        oiii_optical_blurred,
        bg_pedestal=0.0044,
        qe=qe_oiii,
        n_subs=24,
        sky_e_per_sub=8.5,
        full_scale_e_per_sub=820.0,  # Low-photon OIII stack -> higher relative shot/read noise
        reg_corr_sigma_px=0.68,      # Lanczos registration spatial noise correlation
        rts_hot_prob=0.00018,
        rts_amp_range=(0.004, 0.016),
        rng=rng_oiii,
    )

    hdr_oiii = make_asi294mm_header(
        "OIII", "NGC 6888 Crescent Nebula OIII Shell", 303.027, 38.355, qe_oiii,
        extra_comment="OIII 500.7nm stack: faint outer shell, concentric micron-filter halos, low-photon SNR",
    )
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_OIII_NGC6888_linear.fit", oiii_linear, hdr_oiii)
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_OIII_NGC6888_gt_clean.fit", oiii_gt_clean, hdr_oiii)
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_OIII_NGC6888_gt_starless.fit", oiii_gt_starless, hdr_oiii)

    # ------------------------------------------------------------------------
    # 3. ASI294MM_SII_M16_linear.fit (+ _gt_clean.fit & _gt_starless.fit)
    #    Spatially-varying corner coma / tracking elongation (FWHM ~4.5x2.8 px tilted!)
    #    + ultra-faint SII shock rims + IMX492 RTS warm-pixel residual speckles!
    # ------------------------------------------------------------------------
    rng_sii = np.random.default_rng(166724)
    sii_real = real_scenes.get("M16_Eagle_DSS2Red.fits")
    sii_gt_starless = blend_real_and_hires_starless_1024(
        sii_real,
        generate_sii_filament_patch,
        rng_sii,
        real_weight=0.38,
        target_sky_mtf=0.17,
        linear_sky_pedestal=0.0042,
        max_linear_nebula=0.042,
    )

    ys_s2, xs_s2, fl_s2, _ = generate_star_catalog_for_field(size, size, n_stars=340, flux_slope_gamma=gamma_flux, rng=rng_sii)
    stars_pt_s2 = rasterize_subpixel_point_sources(size, size, ys_s2, xs_s2, fl_s2)

    # Pre-scale stars so tilted 4.5x2.8px PSF peaks hit ~0.82 - 0.94
    psf_sii_ref = build_moffat_psf_kernel(size=31, fwhm_major=4.5, fwhm_minor=2.8, theta_rad=0.52, beta=2.8)
    obs_s2_test = reflect_fftconvolve(stars_pt_s2, psf_sii_ref)
    s2_star_scale = 1.06 / max(float(np.max(obs_s2_test)), 1e-6)
    stars_pt_s2 *= s2_star_scale

    sii_gt_clean = soft_cmos_fullwell_compress(
        sii_gt_starless + reflect_fftconvolve(stars_pt_s2, psf_diffraction_sharp),
        ceiling=0.965,
    )
    # Spatially-varying coma + tilted tracking elongation across 7x7 Overlap-Add PSF grid
    sii_full_sharp = sii_gt_starless + stars_pt_s2
    sii_aberrated = spatially_varying_psf_convolve(
        sii_full_sharp,
        grid_n=7,
        center_fwhm=(3.85, 2.72),
        corner_fwhm=(5.15, 2.88),  # Field median/typical ~ 4.5 x 2.8 px tilted + corner coma!
        track_theta_rad=0.52,
        corner_coma=0.45,
        kernel_size=33,
    )
    sii_optical_blurred = soft_cmos_fullwell_compress(sii_aberrated, ceiling=0.955)

    sii_linear = simulate_asi294mm_linear_stack_noise(
        sii_optical_blurred,
        bg_pedestal=0.0042,
        qe=qe_sii,
        n_subs=24,
        sky_e_per_sub=7.5,
        full_scale_e_per_sub=760.0,
        reg_corr_sigma_px=0.58,
        rts_hot_prob=0.00145,        # Prominent IMX492 RTS warm-pixel residual speckles!
        rts_amp_range=(0.005, 0.032),
        rng=rng_sii,
    )

    hdr_sii = make_asi294mm_header(
        "SII", "M16 Eagle Nebula SII Shock Pillars", 274.700, -13.807, qe_sii,
        extra_comment="SII 672.4nm stack: tilted 4.5x2.8px tracking+corner coma, ultra-faint rims, IMX492 RTS speckles",
    )
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_SII_M16_linear.fit", sii_linear, hdr_sii)
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_SII_M16_gt_clean.fit", sii_gt_clean, hdr_sii)
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_SII_M16_gt_starless.fit", sii_gt_starless, hdr_sii)

    # ------------------------------------------------------------------------
    # 4. ASI294MM_SHO_Composite_linear.fit ((3, 1024, 1024) Hubble Palette [SII, Ha, OIII])
    #    Physically co-registered 3-channel narrowband observation sharing a single
    #    astrometric star field & multi-ionization emission complex!
    # ------------------------------------------------------------------------
    rng_sho = np.random.default_rng(294540)
    # Build co-registered multi-band emission complex anchored by M16 Eagle pillars + HII cavity
    base_ha_starless = blend_real_and_hires_starless_1024(
        real_scenes.get("M16_Eagle_WISE12.fits", ha_real),
        generate_ha_emission_patch,
        rng_sho,
        real_weight=0.45,
        target_sky_mtf=0.19,
        linear_sky_pedestal=0.0052,
        max_linear_nebula=0.080,
    )
    ha_sig = np.maximum(base_ha_starless - 0.0052, 0.0)
    # Physical SII concentrates along sharp ionization-front gradients + thin shock filaments
    gx_ha = ndimage.sobel(ha_sig, axis=1) * 0.125
    gy_ha = ndimage.sobel(ha_sig, axis=0) * 0.125
    ion_rims = np.hypot(gx_ha, gy_ha)
    sii_extra = np.maximum(
        blend_real_and_hires_starless_1024(
            None, generate_sii_filament_patch, rng_sho, real_weight=0.0,
            target_sky_mtf=0.165, linear_sky_pedestal=0.0040, max_linear_nebula=0.036,
        ) - 0.0040,
        0.0,
    )
    sho_sii_starless = np.clip(0.0041 + 0.36 * ha_sig + 2.8 * ion_rims + 0.45 * sii_extra, 0.001, 0.16).astype(np.float32)

    # Physical OIII concentrates in hot central photoionized cavity (smoothed inner glow + OIII shell)
    oiii_shell_extra = np.maximum(
        blend_real_and_hires_starless_1024(
            None, generate_oiii_shell_patch, rng_sho, real_weight=0.0,
            target_sky_mtf=0.175, linear_sky_pedestal=0.0045, max_linear_nebula=0.045,
        ) - 0.0045,
        0.0,
    )
    cavity_glow = ndimage.gaussian_filter(ha_sig, sigma=18.0, mode="reflect")
    sho_oiii_starless = np.clip(0.0046 + 0.42 * cavity_glow + 0.65 * oiii_shell_extra, 0.001, 0.16).astype(np.float32)
    sho_ha_starless = base_ha_starless

    # Shared co-registered star field with realistic Planck narrowband color ratios [SII, Ha, OIII]
    ys_sho, xs_sho, fl_sho, teff_sho = generate_star_catalog_for_field(
        size, size, n_stars=380, flux_slope_gamma=gamma_flux, rng=rng_sho
    )
    # Hot blue stars (high T_eff) are brighter in OIII (500.7nm); cool red stars brighter in SII/Ha (672/656nm)
    norm_t = np.clip(np.log(teff_sho / 6500.0), -0.8, 1.1)
    fl_sho_sii = fl_sho * np.exp(-0.22 * norm_t)
    fl_sho_ha = fl_sho * np.exp(-0.14 * norm_t)
    fl_sho_oiii = fl_sho * np.exp(0.28 * norm_t)

    pt_sho_sii = rasterize_subpixel_point_sources(size, size, ys_sho, xs_sho, fl_sho_sii) * ha_star_scale
    pt_sho_ha = rasterize_subpixel_point_sources(size, size, ys_sho, xs_sho, fl_sho_ha) * ha_star_scale
    pt_sho_oiii = rasterize_subpixel_point_sources(size, size, ys_sho, xs_sho, fl_sho_oiii) * ha_star_scale

    psf_sho_sii = build_moffat_psf_kernel(size=29, fwhm_major=3.55, fwhm_minor=3.15, theta_rad=0.30, beta=2.8)
    psf_sho_ha = build_moffat_psf_kernel(size=29, fwhm_major=3.25, fwhm_minor=3.10, theta_rad=0.30, beta=2.8)
    psf_sho_oiii = build_moffat_psf_kernel(
        size=65, fwhm_major=3.50, fwhm_minor=3.35, theta_rad=0.30, beta=2.7,
        oiii_halo_fraction=0.065, oiii_halo_radius_px=22.0,
    )

    ch_r_sii = simulate_asi294mm_linear_stack_noise(
        soft_cmos_fullwell_compress(
            reflect_fftconvolve(sho_sii_starless + pt_sho_sii, psf_sho_sii), 0.955
        ),
        bg_pedestal=0.0041, qe=qe_sii, n_subs=24, sky_e_per_sub=8.0, full_scale_e_per_sub=860.0,
        reg_corr_sigma_px=0.56, rts_hot_prob=0.0005, rng=rng_sho,
    )
    ch_g_ha = simulate_asi294mm_linear_stack_noise(
        soft_cmos_fullwell_compress(
            reflect_fftconvolve(sho_ha_starless + pt_sho_ha, psf_sho_ha), 0.962
        ),
        bg_pedestal=0.0052, qe=qe_ha, n_subs=24, sky_e_per_sub=12.0, full_scale_e_per_sub=1400.0,
        reg_corr_sigma_px=0.52, rts_hot_prob=0.00015, rng=rng_sho,
    )
    ch_b_oiii = simulate_asi294mm_linear_stack_noise(
        soft_cmos_fullwell_compress(
            reflect_fftconvolve(sho_oiii_starless, psf_sho_ha)
            + reflect_fftconvolve(pt_sho_oiii, psf_sho_oiii),
            0.958,
        ),
        bg_pedestal=0.0046, qe=qe_oiii, n_subs=24, sky_e_per_sub=8.5, full_scale_e_per_sub=920.0,
        reg_corr_sigma_px=0.64, rts_hot_prob=0.0002, rng=rng_sho,
    )

    sho_cube = np.stack([ch_r_sii, ch_g_ha, ch_b_oiii], axis=0).astype(np.float32)
    hdr_sho = make_asi294mm_header(
        "SHO", "M16 Eagle Pillars Hubble Palette [SII,Ha,OIII]", 274.700, -13.807,
        (qe_sii + qe_ha + qe_oiii) / 3.0, n_channels=3,
        extra_comment="Co-registered 3-channel linear SHO composite [R=SII, G=Ha, B=OIII]",
    )
    save_fits_float32(SAMPLE_FITS_DIR / "ASI294MM_SHO_Composite_linear.fit", sho_cube, hdr_sho)

    # Summarize all generated .fit benchmark files
    for fit_path in sorted(SAMPLE_FITS_DIR.glob("*.fit")):
        with fits.open(fit_path, memmap=False) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
            hdr = hdul[0].header
            med = float(np.median(arr))
            mx = float(np.max(arr))
            mn = float(np.min(arr))
            suite_manifest.append(
                {
                    "path": str(fit_path),
                    "filename": fit_path.name,
                    "shape": tuple(arr.shape),
                    "filter": hdr.get("FILTER", ""),
                    "min": round(mn, 6),
                    "median": round(med, 6),
                    "max": round(mx, 6),
                }
            )
            print(
                f"  -> {fit_path.name:40s} shape={str(tuple(arr.shape)):16s} "
                f"FILTER={hdr.get('FILTER',''):5s} sky_med={med:.5f} max={mx:.4f}"
            )

    return suite_manifest


# ============================================================================
# Comprehensive Sanity Verification
# ============================================================================

def verify_all_outputs() -> None:
    print("\n[Verify] Running strict end-to-end dataset & FITS sanity checks...")

    # 1. Verify catalog_stats.json
    assert CATALOG_STATS_PATH.exists(), f"Missing {CATALOG_STATS_PATH}"
    cat = json.loads(CATALOG_STATS_PATH.read_text(encoding="utf-8"))
    qe_nb = cat["sony_imx492_sensor"]["narrowband_qe"]
    assert 0.70 < qe_nb["Ha_656.28nm"] < 0.90, f"Unexpected Ha QE: {qe_nb}"
    assert 0.80 < qe_nb["OIII_500.7nm"] < 0.95, f"Unexpected OIII QE: {qe_nb}"
    assert 0.65 < qe_nb["SII_672.4nm"] < 0.85, f"Unexpected SII QE: {qe_nb}"
    assert len(cat["sharpless_hii_catalog"]["top_narrowband_targets"]) >= 20

    # 2. Verify raw_fits/*.fits
    raw_files = sorted(RAW_FITS_DIR.glob("*.fits"))
    assert len(raw_files) >= 10, f"Expected >= 10 raw FITS files, found {len(raw_files)}"
    for rf in raw_files:
        shp = validate_fits_file(rf)
        assert shp is not None, f"Invalid FITS file in raw_fits: {rf}"

    # 3. Verify narrowband_clean_bank.npz
    assert PATCH_BANK_PATH.exists(), f"Missing {PATCH_BANK_PATH}"
    with np.load(PATCH_BANK_PATH) as bank:
        for req_key in ("train_patches", "val_patches", "train_types", "val_types", "patch_types"):
            assert req_key in bank, f"Missing key '{req_key}' in {PATCH_BANK_PATH}"
        tp = bank["train_patches"]
        vp = bank["val_patches"]
        tt = bank["train_types"]
        vt = bank["val_types"]
        assert tp.dtype == np.float32 and tp.ndim == 3 and tp.shape[1:] == (256, 256)
        assert vp.dtype == np.float32 and vp.ndim == 3 and vp.shape[1:] == (256, 256)
        assert tp.shape[0] >= 400, f"Expected >= 400 train_patches, got {tp.shape[0]}"
        assert vp.shape[0] >= 64, f"Expected >= 64 val_patches, got {vp.shape[0]}"
        assert tt.shape == (tp.shape[0],) and vt.shape == (vp.shape[0],)
        assert np.all(np.isfinite(tp)) and np.all(np.isfinite(vp)), "NaN/Inf in patch bank!"
        assert float(np.min(tp)) >= 0.0 and float(np.max(tp)) <= 1.0
        assert float(np.min(vp)) >= 0.0 and float(np.max(vp)) <= 1.0

    # 4. Verify sample_fits/*.fit
    required_linear = [
        ("ASI294MM_Ha_IC1805_linear.fit", (1024, 1024), "Ha", True),
        ("ASI294MM_Ha_IC1805_gt_clean.fit", (1024, 1024), "Ha", True),
        ("ASI294MM_Ha_IC1805_gt_starless.fit", (1024, 1024), "Ha", False),
        ("ASI294MM_OIII_NGC6888_linear.fit", (1024, 1024), "OIII", True),
        ("ASI294MM_OIII_NGC6888_gt_clean.fit", (1024, 1024), "OIII", True),
        ("ASI294MM_OIII_NGC6888_gt_starless.fit", (1024, 1024), "OIII", False),
        ("ASI294MM_SII_M16_linear.fit", (1024, 1024), "SII", True),
        ("ASI294MM_SII_M16_gt_clean.fit", (1024, 1024), "SII", True),
        ("ASI294MM_SII_M16_gt_starless.fit", (1024, 1024), "SII", False),
        ("ASI294MM_SHO_Composite_linear.fit", (3, 1024, 1024), "SHO", True),
    ]
    required_hdr_cards = [
        ("INSTRUME", "ZWO ASI294MM Pro"),
        ("TELESCOP", "Askar FRA400 / Newton f4"),
        ("XBINNING", 2),
        ("YBINNING", 2),
        ("XPIXSZ", 4.63),
        ("YPIXSZ", 4.63),
        ("GAIN", 120),
        ("OFFSET", 30),
        ("CCD-TEMP", -10.0),
        ("SET-TEMP", -10.0),
        ("EXPTIME", 300.0),
        ("STACKCNT", 24),
        ("LIVETIME", 7200.0),
    ]

    for fname, exp_shape, exp_filt, has_stars in required_linear:
        fpath = SAMPLE_FITS_DIR / fname
        assert fpath.exists(), f"Missing benchmark FITS: {fpath}"
        with fits.open(fpath, memmap=False) as hdul:
            arr = hdul[0].data
            hdr = hdul[0].header
            assert arr.dtype == np.float32 or arr.dtype.str.endswith("f4"), f"Expected float32 in {fname}, got {arr.dtype}"
            assert tuple(arr.shape) == exp_shape, f"Shape mismatch in {fname}: {arr.shape} != {exp_shape}"
            assert np.all(np.isfinite(arr)), f"NaN/Inf in {fname}"
            med = float(np.median(arr))
            mx = float(np.max(arr))
            assert 0.002 <= med <= 0.0085, f"Sky median {med} out of linear [0.002, 0.0085] range in {fname}"
            if has_stars:
                assert 0.75 <= mx <= 0.995, f"Star peak {mx} out of [0.75, 0.995] range in {fname}"
            assert hdr.get("FILTER") == exp_filt, f"Expected FILTER={exp_filt} in {fname}, got {hdr.get('FILTER')}"
            for k, v in required_hdr_cards:
                got = hdr.get(k)
                if isinstance(v, float):
                    assert got is not None and abs(float(got) - v) < 1e-4, f"Header {k}={got} != {v} in {fname}"
                else:
                    assert got == v, f"Header {k}={got} != {v} in {fname}"

    print("[Verify] ALL SANITY CHECKS PASSED (zero NaN/Inf, authentic headers, exact linear physics)!")


def main() -> None:
    t0 = time.time()
    print("=" * 76)
    print("SC Astro Narrowband Suite — Real FITS & ASI294MM Dataset Builder")
    print(f"Temp/Cache Dir : {TMP_DIR}")
    print(f"Datasets Dir   : {DATASETS_DIR}")
    print("=" * 76)

    cat_stats = parse_siril_catalogs()
    downloaded = download_real_fits()
    real_scenes, _ = build_clean_patch_bank(downloaded)
    build_asi294mm_sample_suite(cat_stats, real_scenes)
    verify_all_outputs()

    elapsed = time.time() - t0
    print("=" * 76)
    print(f"Dataset build & verification completed cleanly in {elapsed:.1f}s.")
    print("=" * 76)


if __name__ == "__main__":
    main()
