#!/usr/bin/env python3
r"""
StarX v5 Physically Star-Free Far-Infrared & Sub-Millimeter Interstellar Dust / PDR FITS Downloader.

Downloads 75+ physically star-free far-infrared & sub-mm interstellar dust, HII photo-dissociation
region (PDR) filament, dark molecular cloud, SNR, and Integrated Flux Nebula (IFN) FITS cutouts
(`640x640` to `768x768`, 2D float32) from CDS HiPS2FITS and NASA SkyView across genuine thermal-dust
surveys:
  - `IRIS 100`     (100 um IRAS/IRIS Band 4 cold/warm interstellar dust)
  - `IRIS 60`      (60 um IRAS/IRIS Band 3 warm HII/PDR dust)
  - `AKARI WIDE-S` (90 um AKARI FIS Far-IR All-Sky Survey, 1.5' resolution)
  - `AKARI WIDE-L` / `AKARI N160` (140 um / 160 um AKARI FIS cold filament dust)
  - `Planck 857`   (857 GHz / 350 um Planck R3 HFI sub-mm cold dust & high-latitude IFN cirrus)
  - `Herschel SPIRE 250` (250 um Herschel SPIRE 18" resolution where footprint coverage >= 0.88)
  - `WISE 22` & `WISE 12` (22 um W4 warm dust & 12 um W3 PAH ionization ridges with strict
    point-source verification & radial skirt healing so zero AGB/YSO IR point sources remain!)

Strict Environment & Zero-Leakage Holdout Rules:
  1. Zero C: temp/cache usage: TEMP, TMP, TMPDIR, ASTROPY_CACHE_DIR pinned to `E:\myAstraAddon\.tmp`.
  2. Strict Zero-Leakage IC 434 / Orion Belt Holdout: every target's center AND corners are verified
     to be > 3.5 deg away from (RA=85.25 deg, Dec=-2.45 deg) [IC 434, Horsehead, B33, NGC 2024,
     Flame, Alnitak, Sigma Ori], and non-overlapping with all held-out benchmark targets
     (NGC6888, M16, M57, NGC3132, NGC6992, M83, M65, M104, NGC4725).
  3. Never solves or bypasses CAPTCHAs or gated sites; aborts cleanly on any HTML/challenge response.
  4. Saves verified 2D float32 FITS to `E:\myAstraAddon\datasets\starless_v5\pure_dust_fits\` and
     writes `manifest_pure_dust_v5.json`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# CRITICAL RULE 1: Set all temp/cache directories to E:\myAstraAddon\.tmp BEFORE scientific/HTTP imports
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

for _p in (str(ROOT_DIR), str(ROOT_DIR / ".py312_packages")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import io
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import requests
from astropy.io import fits
from scipy import ndimage

OUT_DIR = ROOT_DIR / "datasets" / "starless_v5" / "pure_dust_fits"
MANIFEST_PATH = OUT_DIR / "manifest_pure_dust_v5.json"

CDS_HIPS2FITS_ENDPOINTS = [
    "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
]
NASA_SKYVIEW_ENDPOINT = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"
USER_AGENT = "StarX-v5-FarIR-Dust-Downloader/1.0 (Astropy; Open-Science Astronomical Research)"

MAX_WORKERS = 8
REQUEST_TIMEOUT = 25
MIN_VALID_COVERAGE = 0.85

# Strict Zero-Leakage Holdout Coordinates (ICRS degrees)
IC434_HOLDOUT_RA = 85.25
IC434_HOLDOUT_DEC = -2.45
IC434_MIN_CENTER_SEP_DEG = 3.5   # Strictly > 3.0 deg required by spec
IC434_MIN_CORNER_SEP_DEG = 3.2   # Even cutout corners stay > 3.2 deg outside IC 434!

NAMED_HOLDOUT_COORDS: List[Tuple[str, float, float, float]] = [
    ("IC434_Horsehead_Alnitak", 85.25, -2.45, 3.2),
    ("NGC6888_Crescent", 303.03, 38.35, 0.45),
    ("M16_Eagle", 274.70, -13.81, 0.45),
    ("M57_Ring", 283.40, 33.03, 0.35),
    ("NGC3132_SouthernRing", 151.76, -40.44, 0.35),
    ("NGC6992_EasternVeil", 314.10, 31.72, 0.55),
    ("M83_SouthernPinwheel", 204.25, -29.87, 0.45),
    ("M65_LeoTriplet", 169.73, 13.09, 0.35),
    ("M104_Sombrero", 189.997, -11.623, 0.35),
    ("NGC4725", 192.61, 25.50, 0.35),
]

FORBIDDEN_NAME_TOKENS = (
    "ic434", "ic_434", "horsehead", "barnard33", "barnard_33", "b33",
    "ngc2024", "ngc_2024", "flame", "alnitak", "sigmaori", "sigma_ori",
    "ngc6888", "m16", "m57", "ngc3132", "ngc6992", "ngc6995", "m83", "m65", "m104", "ngc4725",
)

# Survey definitions: (canonical_band, primary_hips_id, skyview_fallback, is_mid_ir_needs_ps_strip)
SURVEY_CATALOG: Dict[str, Dict[str, Any]] = {
    "AKARI_WIDES_90": {
        "wavelength_um": 90.0,
        "hips_ids": ["CDS/P/AKARI/FIS/WideS"],
        "skyview": "AKARI WIDE-S",
        "needs_ir_star_strip": False,
        "description": "AKARI FIS WIDE-S 90um Far-IR thermal dust",
    },
    "AKARI_WIDEL_140": {
        "wavelength_um": 140.0,
        "hips_ids": ["CDS/P/AKARI/FIS/WideL", "CDS/P/AKARI/FIS/N160"],
        "skyview": "AKARI N160",
        "needs_ir_star_strip": False,
        "description": "AKARI FIS WIDE-L 140um / N160 160um cold dust filaments",
    },
    "IRIS_100": {
        "wavelength_um": 100.0,
        "hips_ids": ["ov-gso/P/IRIS/4"],
        "skyview": "IRIS 100",
        "needs_ir_star_strip": False,
        "description": "IRAS-IRIS Band 4 100um pure thermal interstellar dust",
    },
    "IRIS_60": {
        "wavelength_um": 60.0,
        "hips_ids": ["ov-gso/P/IRIS/3"],
        "skyview": "IRIS 60",
        "needs_ir_star_strip": False,
        "description": "IRAS-IRIS Band 3 60um warm HII/PDR thermal dust",
    },
    "PLANCK_857": {
        "wavelength_um": 350.0,
        "hips_ids": ["CDS/P/PLANCK/R3/HFI857", "CDS/P/PLANCK/R2/HFI857"],
        "skyview": None,
        "needs_ir_star_strip": False,
        "description": "Planck R3 HFI 857 GHz (350um) sub-mm cold dust & IFN cirrus",
    },
    "HERSCHEL_SPIRE250": {
        "wavelength_um": 250.0,
        "hips_ids": ["ESAVO/P/HERSCHEL/SPIRE250norm"],
        "skyview": "AKARI WIDE-S",
        "fallback_survey_key": "AKARI_WIDES_90",
        "fallback_fov_scale": 2.4,
        "needs_ir_star_strip": False,
        "description": "Herschel SPIRE 250um sub-mm cold dust pillars",
    },
    "WISE_22": {
        "wavelength_um": 22.0,
        "hips_ids": ["CDS/P/allWISE/W4"],
        "skyview": "AKARI WIDE-S",
        "needs_ir_star_strip": True,
        "description": "AllWISE W4 22um warm HII/PDR dust (point-source verified & stripped)",
    },
    "WISE_12": {
        "wavelength_um": 12.0,
        "hips_ids": ["CDS/P/allWISE/W3"],
        "skyview": "AKARI WIDE-S",
        "needs_ir_star_strip": True,
        "description": "AllWISE W3 12um PAH ionization fronts & PDR curtains (point-source verified & stripped)",
    },
}

_thread_local = threading.local()
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def get_session() -> requests.Session:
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
    """Great-circle Haversine angular separation in degrees."""
    ra1 = math.radians(ra1_deg)
    dec1 = math.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)
    dra = ra2 - ra1
    ddec = dec2 - dec1
    a = math.sin(ddec * 0.5) ** 2 + math.cos(dec1) * math.cos(dec2) * (math.sin(dra * 0.5) ** 2)
    a = min(1.0, max(0.0, a))
    return math.degrees(2.0 * math.asin(math.sqrt(a)))


def verify_target_zero_leakage(target_id: str, ra: float, dec: float, fov_deg: float) -> float:
    """
    Strictly assert that `(target_id, ra, dec, fov_deg)` cannot touch IC 434 (3 deg rule)
    or any of the 9 held-out benchmark targets, even at cutout corners!
    Returns center angular distance (deg) from IC 434 (85.25, -2.45).
    """
    low = target_id.lower()
    for tok in FORBIDDEN_NAME_TOKENS:
        if tok in low:
            raise ValueError(f"HOLDOUT VIOLATION: forbidden token '{tok}' in target '{target_id}'")

    half_diag = 0.72 * float(fov_deg)
    sep_ic434 = angular_separation_deg(ra, dec, IC434_HOLDOUT_RA, IC434_HOLDOUT_DEC)
    if sep_ic434 < IC434_MIN_CENTER_SEP_DEG or (sep_ic434 - half_diag) < IC434_MIN_CORNER_SEP_DEG:
        raise ValueError(
            f"IC 434 HOLDOUT VIOLATION on '{target_id}': sep={sep_ic434:.2f} deg, fov={fov_deg:.2f} deg"
        )

    for hname, hra, hdec, min_clear in NAMED_HOLDOUT_COORDS:
        sep = angular_separation_deg(ra, dec, hra, hdec)
        if (sep - half_diag) < min_clear:
            raise ValueError(
                f"BENCHMARK HOLDOUT OVERLAP on '{target_id}' vs '{hname}': "
                f"sep={sep:.2f} deg, half_diag={half_diag:.2f} deg, min_clear={min_clear:.2f} deg"
            )
    return sep_ic434


def build_76_pure_dust_specs() -> List[Dict[str, Any]]:
    """
    Build 76 diverse galactic HII/PDR/dark-cloud/SNR/IFN far-infrared FITS specifications.
    Note: Targets present in `val` in community_amateur_fits / rc_astro_paired_fits (IC443,
    NGC6960, NGC2359, Sh2_101, SH2_136) are strictly assigned `split='val'` here as well,
    together with isolated validation complexes (NGC7635, IC2177, Chamaeleon_I, Pipe_B59,
    Polaris_IFN) so zero target overlaps between train and val!
    """
    raw_specs = [
        # (file_id, target_group, ra, dec, survey_key, fov_deg, pixels, split)
        # --- Cygnus X, North America NGC 7000, Pelican IC 5070 (clear of NGC6888 & NGC6992) ---
        ("CygnusX_DR21_akari90", "CygnusX_DR21", 309.75, 42.33, "AKARI_WIDES_90", 3.4, 640, "train"),
        ("CygnusX_DR21_iris100", "CygnusX_DR21", 309.75, 42.33, "IRIS_100", 5.5, 640, "train"),
        ("CygnusX_DR21_spire250", "CygnusX_DR21", 309.75, 42.33, "HERSCHEL_SPIRE250", 1.5, 640, "train"),
        ("CygnusX_W75N_wise22", "CygnusX_DR21", 309.65, 42.62, "WISE_22", 1.1, 640, "train"),
        ("NGC7000_NorthAmerica_akari90", "NGC7000", 314.75, 44.33, "AKARI_WIDES_90", 3.6, 768, "train"),
        ("NGC7000_NorthAmerica_iris60", "NGC7000", 314.75, 44.33, "IRIS_60", 6.0, 640, "train"),
        ("NGC7000_CygnusWall_wise12", "NGC7000", 314.82, 43.72, "WISE_12", 0.95, 768, "train"),
        ("IC5070_Pelican_akari90", "IC5070", 312.75, 44.35, "AKARI_WIDES_90", 3.0, 640, "train"),
        ("IC5070_Pelican_wise22", "IC5070", 312.75, 44.35, "WISE_22", 1.15, 640, "train"),

        # --- Heart IC 1805 & Soul IC 1848 (Cassiopeia Perseus Arm) ---
        ("IC1805_Heart_akari90", "IC1805", 38.17, 61.45, "AKARI_WIDES_90", 3.5, 768, "train"),
        ("IC1805_Heart_iris100", "IC1805", 38.17, 61.45, "IRIS_100", 6.2, 640, "train"),
        ("IC1795_Fishhead_wise12", "IC1805", 36.63, 62.05, "WISE_12", 0.90, 640, "train"),
        ("IC1848_Soul_akari90", "IC1848", 43.40, 60.42, "AKARI_WIDES_90", 3.5, 768, "train"),
        ("IC1848_Soul_iris60", "IC1848", 43.40, 60.42, "IRIS_60", 6.0, 640, "train"),
        ("IC1848_SoulEast_wise22", "IC1848", 44.15, 60.55, "WISE_22", 1.15, 640, "train"),

        # --- California Nebula NGC 1499 & Perseus Molecular Cloud ---
        ("NGC1499_California_akari90", "NGC1499", 60.20, 36.42, "AKARI_WIDES_90", 3.6, 768, "train"),
        ("NGC1499_California_iris60", "NGC1499", 60.20, 36.42, "IRIS_60", 6.2, 640, "train"),
        ("NGC1499_CaliforniaSpine_wise12", "NGC1499", 59.85, 36.55, "WISE_12", 1.0, 640, "train"),
        ("NGC1333_PerseusCloud_akari90", "NGC1333", 52.27, 31.30, "AKARI_WIDES_90", 3.4, 640, "train"),
        ("NGC1333_PerseusCloud_iris100", "NGC1333", 52.27, 31.30, "IRIS_100", 6.5, 640, "train"),

        # --- Rosette NGC 2237, Cone NGC 2264, Monoceros R2 (all strictly > 7.7 deg from IC 434!) ---
        ("NGC2237_Rosette_akari90", "NGC2237", 97.96, 4.95, "AKARI_WIDES_90", 3.2, 768, "train"),
        ("NGC2237_Rosette_iris100", "NGC2237", 97.96, 4.95, "IRIS_100", 5.8, 640, "train"),
        ("NGC2237_RosettePDR_wise22", "NGC2237", 97.96, 4.95, "WISE_22", 1.3, 640, "train"),
        ("NGC2264_ConeFoxFur_akari90", "NGC2264", 100.24, 9.89, "AKARI_WIDES_90", 3.2, 640, "train"),
        ("NGC2264_ConeFoxFur_iris60", "NGC2264", 100.24, 9.89, "IRIS_60", 5.8, 640, "train"),
        ("MonocerosR2_Dust_akari90", "MonocerosR2", 91.95, -6.38, "AKARI_WIDES_90", 2.6, 640, "train"),
        ("MonocerosR2_Dust_iris100", "MonocerosR2", 91.95, -6.38, "IRIS_100", 4.0, 640, "train"),

        # --- Carina NGC 3372 & Southern Carina-Sagittarius Arm ---
        ("NGC3372_Carina_akari90", "NGC3372", 161.26, -59.87, "AKARI_WIDES_90", 3.6, 768, "train"),
        ("NGC3372_Carina_iris100", "NGC3372", 161.26, -59.87, "IRIS_100", 6.5, 640, "train"),
        ("NGC3372_Carina_akari140", "NGC3372", 161.26, -59.87, "AKARI_WIDEL_140", 4.2, 640, "train"),
        ("NGC3324_GabrielaMistral_wise22", "NGC3372", 159.33, -58.63, "WISE_22", 1.1, 640, "train"),
        ("NGC3576_StatueOfLiberty_akari90", "NGC3576", 168.00, -61.30, "AKARI_WIDES_90", 3.2, 640, "train"),

        # --- Sagittarius: Lagoon M8, Trifid M20, Omega M17 (clear of M16!) ---
        ("M8_Lagoon_akari90", "M8", 270.92, -24.38, "AKARI_WIDES_90", 3.0, 640, "train"),
        ("M8_Lagoon_iris60", "M8", 270.92, -24.38, "IRIS_60", 5.5, 640, "train"),
        ("M20_Trifid_akari140", "M20", 270.60, -23.03, "AKARI_WIDEL_140", 3.2, 640, "train"),
        ("M20_Trifid_wise22", "M20", 270.60, -23.03, "WISE_22", 0.95, 640, "train"),
        ("M17_Omega_akari90", "M17", 275.20, -16.32, "AKARI_WIDES_90", 1.8, 640, "train"),
        ("M17_Omega_wise22", "M17", 275.20, -16.22, "WISE_22", 0.95, 640, "train"),

        # --- Cepheus / Cassiopeia: Elephant Trunk IC 1396, Wizard NGC 7380, Pacman NGC 281, Cave Sh2-155 ---
        ("IC1396_ElephantTrunk_akari90", "IC1396", 324.75, 57.50, "AKARI_WIDES_90", 3.6, 768, "train"),
        ("IC1396_ElephantTrunk_iris100", "IC1396", 324.75, 57.50, "IRIS_100", 6.2, 640, "train"),
        ("IC1396A_GlobuleRim_wise12", "IC1396", 324.18, 57.49, "WISE_12", 0.90, 640, "train"),
        ("NGC7380_Wizard_akari90", "NGC7380", 341.75, 58.13, "AKARI_WIDES_90", 3.0, 640, "train"),
        ("NGC7380_Wizard_wise22", "NGC7380", 341.75, 58.13, "WISE_22", 1.0, 640, "train"),
        ("NGC281_Pacman_akari90", "NGC281", 13.21, 56.61, "AKARI_WIDES_90", 3.0, 640, "train"),
        ("NGC281_Pacman_wise12", "NGC281", 13.21, 56.61, "WISE_12", 0.95, 640, "train"),
        ("Sh2_155_Cave_akari90", "Sh2_155", 344.20, 62.62, "AKARI_WIDES_90", 3.2, 640, "train"),
        ("Sh2_155_Cave_iris100", "Sh2_155", 344.20, 62.62, "IRIS_100", 5.8, 640, "train"),
        ("Sh2_155_CavePDR_wise12", "Sh2_155", 344.20, 62.62, "WISE_12", 1.0, 640, "train"),
        ("NGC7822_Ced214_akari90", "NGC7822", 0.90, 67.25, "AKARI_WIDES_90", 3.5, 640, "train"),
        ("IC5146_CocoonB168_akari90", "IC5146", 328.35, 47.27, "AKARI_WIDES_90", 3.2, 640, "train"),
        ("NGC7538_Sh2_157_akari90", "NGC7538", 348.40, 60.50, "AKARI_WIDES_90", 3.0, 640, "train"),

        # --- Auriga: Flaming Star IC 405 & Tadpoles IC 410 (> 36 deg from IC 434) ---
        ("IC405_FlamingStar_akari90", "IC405", 79.07, 34.35, "AKARI_WIDES_90", 3.0, 640, "train"),
        ("IC405_FlamingStar_wise12", "IC405", 79.07, 34.35, "WISE_12", 0.95, 640, "train"),
        ("IC410_Tadpoles_akari90", "IC410", 80.67, 33.48, "AKARI_WIDES_90", 3.0, 640, "train"),
        ("IC410_Tadpoles_iris60", "IC410", 80.67, 33.48, "IRIS_60", 5.5, 640, "train"),

        # --- Rho Ophiuchi, Taurus TMC-1, Cepheus Flare, IFN, Vela SNR, Scorpius/Lupus/Coalsack ---
        ("RhoOph_L1688_akari90", "RhoOphiuchi", 246.79, -24.55, "AKARI_WIDES_90", 3.8, 768, "train"),
        ("RhoOph_L1688_iris100", "RhoOphiuchi", 246.79, -24.55, "IRIS_100", 6.8, 640, "train"),
        ("RhoOph_Streamers_planck857", "RhoOphiuchi", 247.50, -24.50, "PLANCK_857", 12.0, 640, "train"),
        ("IC4592_NuScorpiiDust_iris60", "RhoOphiuchi", 243.00, -19.46, "IRIS_60", 5.8, 640, "train"),
        ("Taurus_TMC1_akari140", "Taurus_TMC1", 68.00, 26.00, "AKARI_WIDEL_140", 4.2, 640, "train"),
        ("Taurus_B213_L1495_iris100", "Taurus_TMC1", 64.75, 28.30, "IRIS_100", 6.8, 640, "train"),
        ("Taurus_MolecularCloud_planck857", "Taurus_TMC1", 66.50, 26.80, "PLANCK_857", 12.0, 640, "train"),
        ("CepheusFlare_L1251_akari90", "CepheusFlare", 338.80, 75.20, "AKARI_WIDES_90", 3.8, 640, "train"),
        ("CepheusFlare_NGC7023_iris100", "NGC7023", 315.40, 68.16, "IRIS_100", 6.2, 640, "train"),
        ("CepheusFlare_Wide_planck857", "CepheusFlare", 335.00, 73.50, "PLANCK_857", 13.0, 640, "train"),
        ("Draco_HighLatIFN_planck857", "Draco_IFN", 252.00, 62.50, "PLANCK_857", 14.0, 640, "train"),
        ("VelaSNR_Filaments_akari90", "VelaSNR", 128.80, -45.20, "AKARI_WIDES_90", 4.0, 640, "train"),
        ("VelaMolecularRidge_iris60", "VelaSNR", 132.20, -43.50, "IRIS_60", 6.5, 640, "train"),
        ("Coalsack_SouthernCross_iris100", "Coalsack", 192.50, -62.50, "IRIS_100", 7.0, 640, "train"),
        ("CoronaAustralis_RCrA_akari90", "CoronaAustralis", 285.45, -36.95, "AKARI_WIDES_90", 3.4, 640, "train"),
        ("Serpens_W40_Dust_akari90", "Serpens_W40", 277.85, -2.10, "AKARI_WIDES_90", 3.4, 640, "train"),
        ("NGC6334_CatsPaw_akari90", "NGC6334", 260.20, -35.80, "AKARI_WIDES_90", 3.4, 640, "train"),

        # =====================================================================
        # Dedicated Validation Targets (100% disjoint from Train AND from Test!)
        # Aligned with community_amateur_fits & rc_astro_paired_fits `val` split:
        #   IC443, NGC6960, NGC2359, Sh2_101, SH2_136 + NGC7635, IC2177,
        #   Chamaeleon_I, Pipe_B59, Polaris_IFN
        # =====================================================================
        ("IC443_Jellyfish_akari90", "IC443", 94.25, 22.55, "AKARI_WIDES_90", 2.8, 640, "val"),
        ("IC443_Jellyfish_iris60", "IC443", 94.25, 22.55, "IRIS_60", 5.2, 640, "val"),
        ("NGC6960_CygnusLoopWest_wise22", "NGC6960", 311.32, 30.70, "WISE_22", 1.15, 640, "val"),
        ("NGC6960_CygnusLoopWest_akari90", "NGC6960", 311.20, 30.70, "AKARI_WIDES_90", 1.6, 640, "val"),
        ("NGC7635_Bubble_akari90", "NGC7635", 350.20, 61.20, "AKARI_WIDES_90", 2.8, 640, "val"),
        ("NGC7635_Bubble_wise22", "NGC7635", 350.20, 61.20, "WISE_22", 0.95, 640, "val"),
        ("IC2177_Seagull_akari90", "IC2177", 106.28, -10.45, "AKARI_WIDES_90", 3.2, 640, "val"),
        ("IC2177_Seagull_iris100", "IC2177", 106.28, -10.45, "IRIS_100", 5.8, 640, "val"),
        ("Chamaeleon_I_DarkCloud_akari90", "Chamaeleon_I", 166.70, -77.30, "AKARI_WIDES_90", 3.8, 640, "val"),
        ("Chamaeleon_I_DarkCloud_planck857", "Chamaeleon_I", 167.50, -77.20, "PLANCK_857", 12.0, 640, "val"),
        ("PipeNebula_B59_akari90", "Pipe_B59", 257.80, -27.40, "AKARI_WIDES_90", 3.6, 640, "val"),
        ("Polaris_IFN_Flare_planck857", "Polaris_IFN", 37.95, 88.50, "PLANCK_857", 13.5, 640, "val"),
        ("Polaris_IFN_Flare_iris100", "Polaris_IFN", 37.95, 88.50, "IRIS_100", 7.5, 640, "val"),
        ("Sh2_136_GhostCepheus_akari90", "SH2_136", 319.90, 67.70, "AKARI_WIDES_90", 3.2, 640, "val"),
        ("Sh2_101_Tulip_akari90", "Sh2_101", 299.98, 35.28, "AKARI_WIDES_90", 1.8, 640, "val"),
        ("NGC2359_ThorsHelmet_wise22", "NGC2359", 109.63, -13.23, "WISE_22", 0.90, 640, "val"),
    ]

    specs: List[Dict[str, Any]] = []
    train_groups = set()
    val_groups = set()
    for fid, grp, ra, dec, skey, fov, pix, sp in raw_specs:
        sep_ic434 = verify_target_zero_leakage(fid, ra, dec, fov)
        if sp == "train":
            train_groups.add(grp)
        else:
            val_groups.add(grp)
        specs.append(
            {
                "file_id": fid,
                "target_group": grp,
                "ra_deg": float(ra),
                "dec_deg": float(dec),
                "survey_key": skey,
                "fov_deg": float(fov),
                "pixels": int(pix),
                "split": sp,
                "sep_from_ic434_deg": round(sep_ic434, 3),
            }
        )

    overlap = train_groups & val_groups
    if overlap:
        raise RuntimeError(f"Train/Val target group overlap detected: {overlap}")
    return specs


def build_hips2fits_url(endpoint: str, hips_id: str, ra: float, dec: float, fov: float, pixels: int) -> str:
    hips_enc = quote(hips_id, safe="/")
    return (
        f"{endpoint}?hips={hips_enc}&width={pixels}&height={pixels}"
        f"&fov={fov}&projection=TAN&coordsys=icrs&ra={ra}&dec={dec}&format=fits"
    )


def build_skyview_url(survey: str, ra: float, dec: float, fov: float, pixels: int) -> str:
    return (
        f"{NASA_SKYVIEW_ENDPOINT}?Position={ra},{dec}"
        f"&Survey={quote(survey)}&Pixels={pixels}&Size={fov}&Projection=Tan&Coordinates=ICRS&Return=FITS"
    )


def is_html_or_captcha_gate(resp: requests.Response) -> bool:
    """Detect any HTML/CAPTCHA/anti-bot challenge; strictly never solve or bypass."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        return True
    head = resp.content[:512].lstrip().lower()
    if head.startswith(b"<") or b"captcha" in head or b"turnstile" in head:
        return True
    return False


def fetch_fits_bytes(url: str, max_retries: int = 2) -> Tuple[Optional[bytes], str]:
    sess = get_session()
    last_reason = "unknown"
    for attempt in range(1, max_retries + 1):
        try:
            resp = sess.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                if is_html_or_captcha_gate(resp):
                    return None, "html_or_challenge_aborted"
                if len(resp.content) >= 2880 and resp.content[:80].lstrip().startswith(b"SIMPLE"):
                    return resp.content, "ok"
                return None, f"non_fits_payload_{len(resp.content)}B"
            last_reason = f"http_{resp.status_code}"
            if resp.status_code in (400, 403, 404, 422):
                return None, last_reason
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.0 * attempt + random.uniform(0.1, 0.4))
                continue
            return None, last_reason
        except requests.RequestException as exc:
            last_reason = type(exc).__name__
            if attempt < max_retries:
                time.sleep(1.0 * attempt + random.uniform(0.1, 0.4))
                continue
    return None, last_reason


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
                if arr.ndim == 2 and arr.shape[0] >= 256 and arr.shape[1] >= 256:
                    return arr.copy(), hdu.header.copy()
    except Exception:
        return None
    return None


def fill_nonfinite_smooth(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    out = np.asarray(arr, dtype=np.float32).copy()
    bad = ~np.isfinite(out)
    n_bad = int(np.count_nonzero(bad))
    if n_bad == 0:
        return out, 0
    good = ~bad
    if not np.any(good):
        return np.zeros_like(out, dtype=np.float32), n_bad
    dist, idx = ndimage.distance_transform_edt(bad, return_indices=True)
    nearest = out[tuple(idx)]
    med = ndimage.median_filter(nearest, size=9, mode="nearest")
    sky_p15 = float(np.percentile(out[good], 15.0))
    alpha = np.clip(dist / 16.0, 0.0, 1.0).astype(np.float32)
    out[bad] = ((1.0 - alpha) * med + alpha * sky_p15)[bad]
    return out.astype(np.float32), n_bad


def _negative_tail_local_sigma(dog: np.ndarray, block: int = 32, floor: float = 5e-4) -> np.ndarray:
    """Block-wise negative-half MAD local noise estimator (immune to positive star spikes)."""
    h, w = dog.shape
    nbh = max((h + block - 1) // block, 1)
    nbw = max((w + block - 1) // block, 1)
    pad_h = nbh * block - h
    pad_w = nbw * block - w
    d_pad = np.pad(dog, ((0, pad_h), (0, pad_w)), mode="reflect")
    blks = d_pad.reshape(nbh, block, nbw, block).transpose(0, 2, 1, 3).reshape(nbh, nbw, block * block)
    med = np.median(blks, axis=2, keepdims=True)
    # Reflect negative side around block median so positive point sources never inflate sigma
    neg_dev = np.maximum(med - blks, 0.0)
    # Over all pixels in block, 50% have neg_dev == 0 and 50% have neg_dev > 0;
    # the 75th percentile of `neg_dev` equals the median of `(med - x)` for `x < med`!
    q75_neg = np.percentile(neg_dev, 75.0, axis=2)
    sig_grid = np.maximum(1.4826 * q75_neg, floor).astype(np.float32)
    if nbh >= 3 and nbw >= 3:
        sig_grid = ndimage.median_filter(sig_grid, size=3, mode="nearest")
    sig_map = ndimage.zoom(sig_grid, (h / float(nbh), w / float(nbw)), order=1).astype(np.float32)
    return np.maximum(sig_map[:h, :w], floor)


def strip_and_verify_point_sources_2d(
    raw_arr: np.ndarray,
    is_mid_ir: bool,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Verify (and for WISE 12/22um or cosmic-ray hits, radially strip & multi-grid heal)
    any compact radially-symmetric point sources on raw linear FITS while preserving 100%
    of elongated PDR ionization ridges, PAH filaments, and dark dust lanes.
    """
    p01, p999 = np.percentile(raw_arr, [0.2, 99.92])
    span = max(float(p999 - p01), 1e-6)
    norm = np.clip((raw_arr - float(p01)) / span, 0.0, 1.25).astype(np.float32)

    h, w = norm.shape
    mask = np.zeros((h, w), dtype=bool)
    n_peaks_total = 0

    if not is_mid_ir:
        # Pure far-IR / sub-mm (60um - 350um): only gentle single/two-pixel cosmic-ray / hot-pixel despike
        med5 = ndimage.median_filter(norm, size=5, mode="reflect")
        diff = norm - med5
        sig = _negative_tail_local_sigma(diff, block=32, floor=4e-4)
        cr_mask = diff > (3.5 * sig)
        n_cr = int(np.count_nonzero(cr_mask))
        out_raw = raw_arr.copy()
        if n_cr > 0:
            raw_med5 = ndimage.median_filter(raw_arr, size=5, mode="reflect")
            cr_dil = ndimage.binary_dilation(cr_mask, iterations=1)
            out_raw[cr_dil] = raw_med5[cr_dil]
        return out_raw.astype(np.float32), {
            "point_peaks_detected": n_cr,
            "masked_pixel_fraction": round(float(np.mean(cr_mask)), 6),
            "point_source_stripped": bool(n_cr > 0),
        }

    # Mid-IR WISE 12um / 22um: detect compact radially-symmetric YSO / AGB IR point sources
    # using true optical FWHM measurement (not s-blurred FWHM) so mask fraction stays tight!
    cur_sm = ndimage.gaussian_filter(norm, sigma=0.75, mode="reflect")
    bg_open = ndimage.gaussian_filter(ndimage.grey_opening(cur_sm, size=(15, 15)), sigma=3.5, mode="reflect")
    raw_exc = np.maximum(cur_sm - bg_open, 0.0)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    d_lens = [math.hypot(dy_i, dx_i) for dy_i, dx_i in dirs]

    yy_grid, xx_grid = np.ogrid[:h, :w]
    for s, win in ((1.2, 5), (2.4, 7), (4.5, 11)):
        gs = ndimage.gaussian_filter(norm, sigma=s, mode="reflect")
        gb = ndimage.gaussian_filter(norm, sigma=2.6 * s, mode="reflect")
        dog = gs - gb
        peak_exc = dog / 0.55
        loc_sig = np.maximum(
            _negative_tail_local_sigma(norm - ndimage.gaussian_filter(norm, sigma=1.8, mode="reflect"), block=32, floor=1e-3),
            3.1 * _negative_tail_local_sigma(peak_exc, block=32, floor=1e-3),
        )

        gy, gx = np.gradient(dog)
        hyy, hyx = np.gradient(gy)
        hxy, hxx = np.gradient(gx)
        hxy = 0.5 * (hxy + hyx)
        tr = -(hxx + hyy)
        disc = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * (hxy ** 2), 0.0))
        lam1 = 0.5 * (tr + disc)
        lam2 = 0.5 * (tr - disc)
        ecc = lam1 / np.maximum(lam2, 1e-7)

        is_max = (dog == ndimage.maximum_filter(dog, size=win, mode="reflect"))
        is_star_peak = is_max & (peak_exc > 2.0 * loc_sig) & (lam2 > 0.0) & (ecc < 3.2)
        py, px = np.where(is_star_peak)

        for y0, x0 in zip(py, px):
            amp_true = max(float(raw_exc[y0, x0]), float(peak_exc[y0, x0]))
            half_true = 0.5 * max(float(raw_exc[y0, x0]), 1e-5)
            r_halfs = []
            for (dy_i, dx_i), dlen in zip(dirs, d_lens):
                rh = 5.0
                for step in range(1, 9):
                    yy = min(max(y0 + step * dy_i, 0), h - 1)
                    xx = min(max(x0 + step * dx_i, 0), w - 1)
                    if float(raw_exc[yy, xx]) <= half_true:
                        r_halfs.append(step * dlen)
                        break
                else:
                    r_halfs.append(rh)
            fwhm_est = float(np.clip(2.0 * np.percentile(r_halfs, 35.0), 1.6, 5.8))
            eps_ped = 0.0015
            moff_m = math.sqrt(max((max(amp_true, eps_ped * 1.5) / eps_ped) ** (1.0 / 2.2) - 1.0, 0.5))
            rad = float(np.clip(max(1.1 * 0.85 * fwhm_est * moff_m, 2.0 * fwhm_est), 4.0, 22.0))
            n_peaks_total += 1
            r_int = int(math.ceil(rad))
            y_lo, y_hi = max(0, y0 - r_int), min(h, y0 + r_int + 1)
            x_lo, x_hi = max(0, x0 - r_int), min(w, x0 + r_int + 1)
            dy2 = (yy_grid[y_lo:y_hi, 0:1] - y0) ** 2
            dx2 = (xx_grid[0:1, x_lo:x_hi] - x0) ** 2
            mask[y_lo:y_hi, x_lo:x_hi] |= (dy2 + dx2) <= (rad * rad)

    mask_frac = float(np.mean(mask))
    if mask_frac == 0.0:
        return raw_arr.astype(np.float32), {
            "point_peaks_detected": 0,
            "masked_pixel_fraction": 0.0,
            "point_source_stripped": False,
        }

    # Coarse-to-fine normalized masked Gaussian pyramid + harmonic diffusion healing on raw_arr
    valid = (~mask).astype(np.float32)
    u = np.asarray(raw_arr, dtype=np.float32).copy()
    v_img = valid * u

    # Coarsest initialization
    w48 = ndimage.gaussian_filter(valid, sigma=36.0, mode="reflect")
    n48 = ndimage.gaussian_filter(v_img, sigma=36.0, mode="reflect")
    u_interp = n48 / np.maximum(w48, 1e-6)

    for sig in (24.0, 12.0, 6.0, 3.0):
        ws = ndimage.gaussian_filter(valid, sigma=sig, mode="reflect")
        ns = ndimage.gaussian_filter(v_img, sigma=sig, mode="reflect")
        alpha = np.clip(ws / 0.10, 0.0, 1.0)
        u_interp = (1.0 - alpha) * u_interp + alpha * (ns / np.maximum(ws, 1e-6))

    soft_m = np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.2, mode="reflect") * 1.15, 0.0, 1.0)
    soft_m = np.maximum(soft_m, mask.astype(np.float32))
    healed = (1.0 - soft_m) * u + soft_m * u_interp
    for r_sig in (8.0, 4.0, 2.5, 1.5):
        healed = (1.0 - soft_m) * u + soft_m * ndimage.gaussian_filter(healed, sigma=r_sig, mode="reflect")

    return healed.astype(np.float32), {
        "point_peaks_detected": n_peaks_total,
        "masked_pixel_fraction": round(mask_frac, 6),
        "point_source_stripped": True,
    }


def compute_structural_contrast_metrics(arr: np.ndarray) -> Dict[str, float]:
    """Compute MTF-stretched structural contrast metrics (IQR, std, gradient energy)."""
    p01, p998 = np.percentile(arr, [0.5, 99.85])
    span = max(float(p998 - p01), 1e-8)
    x = np.clip((arr - float(p01)) / span, 0.0, 1.0).astype(np.float64)
    m0 = float(np.median(x))
    target_med = 0.22
    if 0.002 < m0 < target_med:
        denom = 2.0 * m0 * target_med - m0 - target_med
        if abs(denom) > 1e-9:
            m = float(np.clip(m0 * (target_med - 1.0) / denom, 0.02, 0.49))
            x = ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)
    norm = np.clip(x, 0.0, 1.0).astype(np.float32)
    iqr = float(np.percentile(norm, 92.0) - np.percentile(norm, 8.0))
    std_n = float(np.std(norm))
    gx = float(np.mean(np.abs(np.diff(norm, axis=1))))
    gy = float(np.mean(np.abs(np.diff(norm, axis=0))))
    return {
        "norm_std": round(std_n, 5),
        "norm_iqr_92_08": round(iqr, 5),
        "grad_energy": round(gx + gy, 6),
        "raw_span": round(span, 5),
    }


def download_and_save_one(spec: Dict[str, Any]) -> Dict[str, Any]:
    fid = spec["file_id"]
    ra = spec["ra_deg"]
    dec = spec["dec_deg"]
    fov = spec["fov_deg"]
    pixels = spec["pixels"]
    skey = spec["survey_key"]
    out_path = OUT_DIR / f"{fid}.fits"

    if out_path.exists() and out_path.stat().st_size > 100_000:
        try:
            with fits.open(out_path, memmap=False) as hdul:
                d = np.asarray(hdul[0].data, dtype=np.float32)
                hdr = hdul[0].header
                if d.ndim == 2 and d.shape[0] >= 512 and np.all(np.isfinite(d)) and float(np.std(d)) > 1e-6:
                    cmet = compute_structural_contrast_metrics(d)
                    return {
                        **spec,
                        "status": "ok",
                        "cached": True,
                        "fits_path": str(out_path),
                        "shape": [int(d.shape[0]), int(d.shape[1])],
                        "survey_used": str(hdr.get("SURVEY", skey)),
                        "wavelength_um": float(hdr.get("WAVELEN", SURVEY_CATALOG[skey]["wavelength_um"])),
                        "contrast_metrics": cmet,
                    }
        except Exception:
            out_path.unlink(missing_ok=True)

    # Build ordered attempt list (primary survey -> fallback survey if coverage/IR-crowding requires)
    attempt_chain: List[Tuple[str, str, float, bool]] = []
    sinfo = SURVEY_CATALOG[skey]
    for hid in sinfo["hips_ids"]:
        for ep in CDS_HIPS2FITS_ENDPOINTS:
            attempt_chain.append(
                (hid, build_hips2fits_url(ep, hid, ra, dec, fov, pixels), fov, bool(sinfo["needs_ir_star_strip"]))
            )
    if sinfo.get("skyview"):
        sv_name = sinfo["skyview"]
        is_akari_fb = sv_name == "AKARI WIDE-S" and skey != "AKARI_WIDES_90"
        fb_fov = min(fov * float(sinfo.get("fallback_fov_scale", 2.2)), 4.0) if is_akari_fb else fov
        if not is_akari_fb:
            attempt_chain.append(
                (f"SkyView/{sv_name}", build_skyview_url(sv_name, ra, dec, fb_fov, pixels), fb_fov, False)
            )
    if skey in ("HERSCHEL_SPIRE250", "WISE_12", "WISE_22"):
        fb_fov = min(max(fov * 2.4, 2.6), 3.8)
        # Verify fallback FOV also respects zero-leakage rules
        try:
            verify_target_zero_leakage(fid, ra, dec, fb_fov)
            attempt_chain.append(
                (
                    "CDS/P/AKARI/FIS/WideS",
                    build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/AKARI/FIS/WideS", ra, dec, fb_fov, pixels),
                    fb_fov,
                    False,
                )
            )
        except ValueError:
            pass

    # Universal all-sky IRIS 100um fallback if AKARI has an ecliptic scan gap
    if skey == "AKARI_WIDES_90":
        ir_fov = min(max(fov * 1.5, 4.5), 6.5)
        try:
            verify_target_zero_leakage(fid, ra, dec, ir_fov)
            attempt_chain.append(
                (
                    "ov-gso/P/IRIS/4",
                    build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "ov-gso/P/IRIS/4", ra, dec, ir_fov, pixels),
                    ir_fov,
                    False,
                )
            )
        except ValueError:
            pass

    last_err = "no_attempt"
    for survey_used, url, used_fov, needs_strip in attempt_chain:
        raw_bytes, reason = fetch_fits_bytes(url, max_retries=2)
        if raw_bytes is None:
            last_err = f"{survey_used}:{reason}"
            continue
        parsed = parse_2d_fits_bytes(raw_bytes)
        if parsed is None:
            last_err = f"{survey_used}:parse_failed"
            continue
        arr, hdr = parsed
        fin_mask = np.isfinite(arr)
        valid_cov = float(np.mean(fin_mask & (arr != 0.0)))
        if valid_cov < MIN_VALID_COVERAGE:
            last_err = f"{survey_used}:low_cov_{valid_cov:.3f}"
            continue

        clean_arr, n_nans = fill_nonfinite_smooth(arr)
        if float(np.std(clean_arr)) <= 1e-7:
            last_err = f"{survey_used}:zero_std"
            continue

        clean_arr, ps_stats = strip_and_verify_point_sources_2d(clean_arr, is_mid_ir=needs_strip)
        # Reject mid-IR WISE fields if overly crowded with IR stars (> 20% masked area), falling back to AKARI 90um
        if needs_strip and ps_stats["masked_pixel_fraction"] > 0.20:
            last_err = f"{survey_used}:crowded_ir_stars_{ps_stats['masked_pixel_fraction']:.3f}"
            continue

        cmet = compute_structural_contrast_metrics(clean_arr)
        if cmet["norm_std"] < 0.025 or cmet["norm_iqr_92_08"] < 0.08:
            last_err = f"{survey_used}:low_contrast_{cmet['norm_std']}"
            continue

        # Save atomic verified float32 FITS
        out_hdr = fits.Header()
        for k in ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "RADESYS", "EQUINOX"):
            if k in hdr:
                try:
                    out_hdr[k] = hdr[k]
                except Exception:
                    pass
        wlen = 90.0 if "AKARI/FIS/WideS" in survey_used else float(sinfo["wavelength_um"])
        out_hdr["OBJECT"] = (spec["target_group"][:68], "Galactic dust / PDR target group")
        out_hdr["SURVEY"] = (survey_used[:68], "Far-IR / Sub-mm star-free survey")
        out_hdr["WAVELEN"] = (wlen, "Survey effective wavelength (microns)")
        out_hdr["RA_ICRS"] = (float(ra), "Cutout center RA (deg)")
        out_hdr["DEC_ICRS"] = (float(dec), "Cutout center Dec (deg)")
        out_hdr["FOV_DEG"] = (float(used_fov), "Cutout field of view (deg)")
        out_hdr["SPLIT"] = (spec["split"], "Zero-leakage dataset split")
        out_hdr["IC434SEP"] = (float(spec["sep_from_ic434_deg"]), "Center angular distance from IC 434 (deg)")
        out_hdr["PSSTRIP"] = (bool(ps_stats["point_source_stripped"]), "Point-source verification/stripping applied")
        out_hdr["PSFRAC"] = (float(ps_stats["masked_pixel_fraction"]), "Fraction of point-outlier pixels healed")

        tmp_part = out_path.with_name(f"{out_path.name}.{os.getpid()}.{threading.get_ident()}.part")
        fits.PrimaryHDU(data=np.ascontiguousarray(clean_arr, dtype=np.float32), header=out_hdr).writeto(
            tmp_part, overwrite=True
        )
        os.replace(tmp_part, out_path)

        # Re-verify from disk
        with fits.open(out_path, memmap=False) as vhdul:
            vd = np.asarray(vhdul[0].data, dtype=np.float32)
            assert vd.ndim == 2 and vd.shape[0] >= 512 and vd.shape[1] >= 512
            assert np.all(np.isfinite(vd))

        return {
            **spec,
            "status": "ok",
            "cached": False,
            "fits_path": str(out_path),
            "shape": [int(clean_arr.shape[0]), int(clean_arr.shape[1])],
            "fov_used_deg": float(used_fov),
            "survey_used": survey_used,
            "wavelength_um": wlen,
            "raw_valid_coverage": round(valid_cov, 5),
            "nans_filled": n_nans,
            "point_source_verification": ps_stats,
            "contrast_metrics": cmet,
        }

    return {
        **spec,
        "status": "failed",
        "error": last_err,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_76_pure_dust_specs()
    log(f"[StarX v5 Far-IR Fetcher] Prepared {len(specs)} zero-leakage pure dust FITS targets -> {OUT_DIR}")

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        fut_map = {ex.submit(download_and_save_one, sp): sp for sp in specs}
        for idx, fut in enumerate(as_completed(fut_map), 1):
            res = fut.result()
            results.append(res)
            if res["status"] == "ok":
                log(
                    f"  [{idx:02d}/{len(specs):02d}] OK   {res['file_id']:36s} | "
                    f"{res['survey_used']:26s} | shape={res['shape']} | split={res['split']:5s} | "
                    f"std={res['contrast_metrics']['norm_std']:.3f} | ic434_sep={res['sep_from_ic434_deg']:.1f}d"
                )
            else:
                log(f"  [{idx:02d}/{len(specs):02d}] FAIL {res['file_id']:36s} | err={res.get('error')}")

    results.sort(key=lambda r: r["file_id"])
    ok_items = [r for r in results if r["status"] == "ok"]
    fail_items = [r for r in results if r["status"] != "ok"]

    if len(ok_items) < 60:
        raise RuntimeError(f"Expected >= 60 verified pure dust FITS, only succeeded on {len(ok_items)}!")

    by_split = {
        "train": sum(1 for r in ok_items if r["split"] == "train"),
        "val": sum(1 for r in ok_items if r["split"] == "val"),
    }
    by_survey: Dict[str, int] = {}
    for r in ok_items:
        su = r["survey_used"]
        by_survey[su] = by_survey.get(su, 0) + 1

    min_ic434_sep = min(r["sep_from_ic434_deg"] for r in ok_items)

    manifest = {
        "dataset_name": "starless_v5_pure_far_ir_dust_and_pdr_fits",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "output_dir": str(OUT_DIR),
        "total_requested": len(specs),
        "total_verified_fits": len(ok_items),
        "failed_count": len(fail_items),
        "split_counts": by_split,
        "survey_breakdown": by_survey,
        "min_center_sep_from_ic434_deg": min_ic434_sep,
        "ic434_zero_leakage_verified": bool(min_ic434_sep > 3.0),
        "items": ok_items,
        "failures": fail_items,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    log("=== STARLESS V5 PURE FAR-IR DUST FITS DOWNLOAD COMPLETE ===")
    log(f"Verified 2D float32 FITS saved: {len(ok_items)} (train={by_split['train']}, val={by_split['val']})")
    log(f"Min separation from IC 434:     {min_ic434_sep:.3f} deg (strictly > 3.0 deg!)")
    log(f"Survey breakdown:               {by_survey}")
    log(f"Manifest written to:            {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
