#!/usr/bin/env python3
r"""
Wide-Scale Tough Cases (140 Distinct Crowded Star Fields, Globular/Open Clusters,
Bright Beacon Star Halos, Camera-Lens Wide-Field & LDN/Reflection Dark Dust)
+ 40 Co-Registered Official ESA Gaia DR3 flux-G FITS Downloader.

Exclusive outputs:
  - E:\myAstraAddon\datasets\wide_scale\tough_cases\<id>_obs.fits     (140 files, 384x384 float32 TAN ICRS)
  - E:\myAstraAddon\datasets\wide_scale\tough_cases\<id>_gaia_g.fits  (40 files, 384x384 float32 TAN ICRS)
  - E:\myAstraAddon\datasets\wide_scale\tough_cases\manifest_tough_cases.json

Parses Siril's installed astronomical catalogues:
  - C:\Program Files\Siril\share\siril\catalogue\messier.csv
  - C:\Program Files\Siril\share\siril\catalogue\ldn.csv
  - C:\Program Files\Siril\share\siril\catalogue\ngc.csv
  - C:\Program Files\Siril\share\siril\catalogue\stars.csv

Sub-categories (140 distinct targets total):
  1. dark_reflection_dust (45 targets): 10 famous reflection/dark dust complexes +
     35 well-spaced Lynds Dark Nebulae parsed from ldn.csv (fov=0.65 deg)
  2. star_clusters        (50 targets): 39 Messier + 11 NGC globular & rich open
     clusters parsed from messier.csv & ngc.csv (fov=0.35 deg)
  3. widefield_crowded    (25 targets): Camera-lens wide-field (fov=1.8..2.6 deg)
     crowded Milky Way star clouds & emission complexes along Galactic l = 0..351 deg
  4. beacon_star_halos    (20 targets): Extreme mag 0-6 bright beacon stars on
     nebulae/galaxies parsed from stars.csv (SXT/BXT halo torture tests)

Train/Test split:
  - Every 5th target (28 targets across all 4 sub-categories: 9 + 10 + 5 + 4) is
    marked "split": "test" (strictly held out); remaining 112 are "split": "train".
"""

from __future__ import annotations

import os
import sys

# CRITICAL RULE 1: Enforce zero C: temp/cache usage BEFORE importing numpy/scipy/requests/astropy
from pathlib import Path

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

import csv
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


SIRIL_CAT_DIR = Path(r"C:\Program Files\Siril\share\siril\catalogue")
OUT_DIR = ROOT_DIR / "datasets" / "wide_scale" / "tough_cases"
MANIFEST_PATH = OUT_DIR / "manifest_tough_cases.json"

IMAGE_SIZE = 384
MAX_WORKERS = 8
REQUEST_TIMEOUT = 20

CDS_HIPS2FITS_ENDPOINTS = [
    "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
]
NASA_SKYVIEW_ENDPOINT = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"
USER_AGENT = "Wide-Scale-ToughCases-Downloader/1.0 (Astropy; Research)"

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
        _thread_local.session = sess
    return sess


def _to_unit_xyz(ra_deg: float, dec_deg: float) -> Tuple[float, float, float]:
    ra_rad = math.radians(ra_deg)
    dec_rad = math.radians(dec_deg)
    cos_d = math.cos(dec_rad)
    return (cos_d * math.cos(ra_rad), cos_d * math.sin(ra_rad), math.sin(dec_rad))


def angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    u = _to_unit_xyz(ra1, dec1)
    v = _to_unit_xyz(ra2, dec2)
    dot = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1] + u[2] * v[2]))
    return math.degrees(math.acos(dot))


def _angular_sep_xyz(u: Tuple[float, float, float], v: Tuple[float, float, float]) -> float:
    dot = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1] + u[2] * v[2]))
    return math.degrees(math.acos(dot))


def _opt_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        token = s.split()[0]
        try:
            return float(token)
        except ValueError:
            return None


class SirilCatalogues:
    """Parser for Siril's messier.csv, ldn.csv, ngc.csv, and stars.csv."""

    def __init__(self, cat_dir: Path = SIRIL_CAT_DIR) -> None:
        self.cat_dir = cat_dir
        self.messier: Dict[str, Dict[str, Any]] = {}
        self.ngc: Dict[str, Dict[str, Any]] = {}
        self.ldn: List[Dict[str, Any]] = []
        self.ldn_by_name: Dict[str, Dict[str, Any]] = {}
        self.stars: List[Dict[str, Any]] = []
        self.stars_by_name: Dict[str, Dict[str, Any]] = {}
        self.stars_by_alias: Dict[str, Dict[str, Any]] = {}
        self._load_all()

    def _load_all(self) -> None:
        messier_path = self.cat_dir / "messier.csv"
        ngc_path = self.cat_dir / "ngc.csv"
        ldn_path = self.cat_dir / "ldn.csv"
        stars_path = self.cat_dir / "stars.csv"

        for req_path in (messier_path, ngc_path, ldn_path, stars_path):
            if not req_path.exists():
                raise FileNotFoundError(f"Required Siril catalogue not found: {req_path}")

        with messier_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nm = row["name"].strip()
                self.messier[nm] = {
                    "name": nm,
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "diameter": _opt_float(row.get("diameter")),
                    "mag": _opt_float(row.get("mag")),
                    "alias": (row.get("alias") or "").strip(),
                }

        with ngc_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nm = row["name"].strip()
                self.ngc[nm] = {
                    "name": nm,
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "diameter": _opt_float(row.get("diameter")),
                    "mag": _opt_float(row.get("mag")),
                    "alias": (row.get("alias") or "").strip(),
                }

        with ldn_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nm = row["name"].strip()
                entry = {
                    "name": nm,
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                }
                self.ldn.append(entry)
                self.ldn_by_name[nm] = entry

        with stars_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nm = row["name"].strip()
                alias_raw = (row.get("alias") or "").strip()
                entry = {
                    "name": nm,
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "mag": _opt_float(row.get("mag")),
                    "alias": alias_raw,
                }
                self.stars.append(entry)
                self.stars_by_name[nm.lower()] = entry
                if alias_raw:
                    for part in alias_raw.split("/"):
                        p = part.strip().lower()
                        if p and p not in self.stars_by_alias:
                            self.stars_by_alias[p] = entry

    def lookup_star(self, key: str) -> Dict[str, Any]:
        k = key.strip().lower()
        if k in self.stars_by_name:
            return self.stars_by_name[k]
        if k in self.stars_by_alias:
            return self.stars_by_alias[k]
        raise KeyError(f"Star '{key}' not found in Siril stars.csv")


def build_140_tough_case_targets(cats: SirilCatalogues) -> List[Dict[str, Any]]:
    """
    Construct the 140 distinct tough-case celestial targets across 4 sub-categories:
      - dark_reflection_dust (45): 10 famous reflection/dark dust complexes + 35 well-spaced LDNs
      - star_clusters        (50): 39 Messier + 11 NGC globular & rich open clusters
      - widefield_crowded    (25): fov=1.8..2.6 deg Milky Way star clouds (l=0..351 deg)
      - beacon_star_halos    (20): Extreme bright beacon stars on nebulae/galaxies
    """
    # -------------------------------------------------------------------------
    # Sub-category 2: star_clusters (50 targets, fov=0.35)
    # -------------------------------------------------------------------------
    messier_cluster_ids = [
        "M2", "M3", "M4", "M5", "M6", "M7", "M10", "M11", "M12", "M14",
        "M15", "M19", "M22", "M23", "M25", "M28", "M30", "M35", "M36", "M37",
        "M38", "M41", "M44", "M46", "M47", "M50", "M52", "M53", "M55", "M62",
        "M67", "M68", "M71", "M75", "M79", "M80", "M92", "M103", "M107",
    ]
    ngc_cluster_specs = [
        ("NGC869_DoubleClusterA", "NGC869"),
        ("NGC884_DoubleClusterB", "NGC884"),
        ("NGC5139_OmegaCentauri", "NGC5139"),
        ("NGC104_47Tucanae", "NGC104"),
        ("NGC3603", "NGC3603"),
        ("NGC7789_CarolinesRose", "NGC7789"),
        ("NGC6791", "NGC6791"),
        ("NGC2158", "NGC2158"),
        ("NGC6397", "NGC6397"),
        ("NGC6752", "NGC6752"),
        ("NGC188", "NGC188"),
    ]

    star_cluster_targets: List[Dict[str, Any]] = []
    for m_id in messier_cluster_ids:
        row = cats.messier[m_id]
        star_cluster_targets.append(
            {
                "id": m_id,
                "subcategory": "star_clusters",
                "ra": round(row["ra"], 5),
                "dec": round(row["dec"], 5),
                "fov": 0.35,
                "band_pref": "ha_or_red",
                "catalog_source": f"messier.csv:{m_id}",
                "notes": row["alias"] or m_id,
            }
        )
    for t_id, ngc_key in ngc_cluster_specs:
        row = cats.ngc[ngc_key]
        star_cluster_targets.append(
            {
                "id": t_id,
                "subcategory": "star_clusters",
                "ra": round(row["ra"], 5),
                "dec": round(row["dec"], 5),
                "fov": 0.35,
                "band_pref": "ha_or_red",
                "catalog_source": f"ngc.csv:{ngc_key}",
                "notes": row["alias"] or t_id,
            }
        )
    assert len(star_cluster_targets) == 50

    # -------------------------------------------------------------------------
    # Sub-category 3: widefield_crowded (25 targets, fov=1.8..2.6 deg, l=0..351 deg)
    # -------------------------------------------------------------------------
    m24_row = cats.messier["M24"]
    widefield_specs = [
        ("M24_SagittariusStarCloud", round(m24_row["ra"], 5), round(m24_row["dec"], 5), 2.20, "messier.csv:M24", "Galactic l=15.7 deg Small Sagittarius Star Cloud"),
        ("Baades_Window", 270.89600, -30.03600, 2.00, "galactic_plane_l001", "Galactic l=1.0 deg Baade's Window extreme bulge star density"),
        ("Galactic_Center_SagA_Wide", 267.60000, -29.50000, 2.40, "galactic_plane_l000", "Galactic l=0.0 deg Sagittarius center dust & star clouds"),
        ("Serpens_M16_M17_Wide", 274.95000, -15.00000, 2.40, "galactic_plane_l016", "Galactic l=16.0 deg Serpens-Sagittarius M16/M17 wide star cloud"),
        ("Scutum_Cloud_Wide", 280.80000, -6.20000, 2.40, "galactic_plane_l027", "Galactic l=26.5 deg Scutum Star Cloud & dark lanes"),
        ("Aquila_Rift_Wide", 286.60000, 8.30000, 2.50, "galactic_plane_l042", "Galactic l=42.0 deg Great Aquila Rift crowded Milky Way"),
        ("Vulpecula_Coathanger_Wide", 294.80000, 22.20000, 2.20, "galactic_plane_l058", "Galactic l=58.0 deg Vulpecula crowded star field"),
        ("Cygnus_Rift_Wide", 306.80000, 39.50000, 2.50, "galactic_plane_l078", "Galactic l=78.0 deg Cygnus Rift & IC 1318 wide complex"),
        ("NorthAmerica_Pelican_Wide", 313.80000, 44.10000, 2.60, "galactic_plane_l085", "Galactic l=84.8 deg NGC 7000 + IC 5070 camera-lens field"),
        ("Lacerta_Cygnus_Border_Wide", 326.50000, 52.00000, 2.20, "galactic_plane_l097", "Galactic l=96.5 deg Northern Cygnus-Lacerta Milky Way"),
        ("Cepheus_Wide", 339.00000, 61.00000, 2.40, "galactic_plane_l107", "Galactic l=107.0 deg Cepheus OB2 emission & dark clouds"),
        ("Cassiopeia_Wide", 8.50000, 63.20000, 2.50, "galactic_plane_l121", "Galactic l=120.5 deg Cassiopeia crowded Milky Way star clouds"),
        ("Perseus_HeartSoul_Wide", 40.60000, 60.90000, 2.60, "galactic_plane_l136", "Galactic l=136.0 deg Heart & Soul Perseus arm wide field"),
        ("Auriga_Wide", 81.20000, 34.20000, 2.40, "galactic_plane_l173", "Galactic l=173.0 deg Auriga IC 405/410/M38 camera-lens field"),
        ("Gemini_IC443_M35_Wide", 93.50000, 23.20000, 2.30, "galactic_plane_l189", "Galactic l=188.5 deg Gemini anticenter star cloud & SNR"),
        ("Monoceros_Wide", 99.20000, 8.20000, 2.50, "galactic_plane_l204", "Galactic l=204.0 deg Monoceros Cone-Rosette wide Milky Way"),
        ("Orion_Belt_Wide", 84.10000, -1.30000, 2.60, "galactic_plane_l206", "Galactic l=205.5 deg Orion's Belt wide beacon & dust complex"),
        ("CanisMajor_Seagull_Wide", 106.40000, -11.20000, 2.30, "galactic_plane_l225", "Galactic l=224.5 deg Canis Major OB1 Seagull wide field"),
        ("Puppis_StarCloud_Wide", 117.80000, -26.80000, 2.20, "galactic_plane_l243", "Galactic l=243.0 deg Puppis rich Galactic star field"),
        ("Vela_SNR_Wide", 128.80000, -45.20000, 2.60, "galactic_plane_l264", "Galactic l=263.5 deg Vela Supernova Remnant crowded filaments"),
        ("Carina_Arm_Wide", 161.10000, -59.80000, 2.50, "galactic_plane_l288", "Galactic l=287.6 deg Carina spiral arm extreme star density"),
        ("Crux_Coalsack_Wide", 190.50000, -62.50000, 2.40, "galactic_plane_l302", "Galactic l=301.5 deg Southern Cross & Coalsack dark cloud"),
        ("Centaurus_Norma_Wide", 217.50000, -60.80000, 2.30, "galactic_plane_l315", "Galactic l=315.0 deg Centaurus-Norma Milky Way star cloud"),
        ("Ara_StarCloud_Wide", 250.00000, -48.80000, 2.20, "galactic_plane_l337", "Galactic l=336.5 deg Ara OB1 star cloud & dark lanes"),
        ("Scorpius_Tail_Wide", 260.60000, -35.50000, 2.40, "galactic_plane_l351", "Galactic l=351.2 deg Scorpius Tail NGC 6334/6357 wide field"),
    ]
    widefield_targets: List[Dict[str, Any]] = [
        {
            "id": t_id,
            "subcategory": "widefield_crowded",
            "ra": ra,
            "dec": dec,
            "fov": fov,
            "band_pref": "wide_ha_or_red",
            "catalog_source": src,
            "notes": notes,
        }
        for (t_id, ra, dec, fov, src, notes) in widefield_specs
    ]
    assert len(widefield_targets) == 25

    # -------------------------------------------------------------------------
    # Sub-category 4: beacon_star_halos (20 targets, parsed from stars.csv)
    # -------------------------------------------------------------------------
    beacon_specs = [
        # (id, stars.csv lookup key, explicit_ra, explicit_dec, fov, band_pref, notes)
        ("Mirach_NGC404_Ghost", "bet And", 17.433, 35.620, 0.35, "blue", "Mag 2.05 Mirach halo + NGC 404 dwarf galaxy"),
        ("Alnitak_ZetaOri", "zet Ori A", 85.190, -1.943, 0.45, "ha_or_red", "Mag 1.90 Alnitak halo on Flame/Horsehead H-alpha"),
        ("Sadr_GammaCyg", "gam Cyg", 305.557, 40.257, 0.45, "ha_or_red", "Mag 2.23 Sadr beacon on IC 1318 H-alpha"),
        ("Deneb_AlphaCyg", "alf Cyg", 310.358, 45.280, 0.45, "ha_or_red", "Mag 1.25 Deneb halo near North America Nebula"),
        ("GammaCas_IC59_63", "gam Cas", 14.177, 60.717, 0.60, "blue", "Mag 2.39 Gamma Cas halo + IC 59/63 reflection ghosts"),
        ("Antares_AlphaSco", "alf Sco", 247.352, -26.432, 0.55, "ha_or_red", "Mag 0.91 Antares supergiant halo in Rho Oph"),
        ("Regulus_LeoI", "alf Leo", 152.093, 11.967, 0.45, "blue", "Mag 1.40 Regulus halo on Leo I dwarf spheroidal"),
        ("Rigel_BetaOri", "bet Ori", None, None, 0.50, "blue", "Mag 0.13 Rigel extreme blue beacon halo"),
        ("Alnilam_EpsOri", "eps Ori", None, None, 0.45, "blue", "Mag 1.69 Alnilam halo + NGC 1990 reflection"),
        ("Mintaka_DeltaOri", "del Ori", None, None, 0.45, "blue", "Mag 2.41 Mintaka Orion Belt beacon halo"),
        ("ZetaOph", "zet Oph", None, None, 0.55, "ha_or_red", "Mag 2.56 Zeta Oph O9.5V star in Sh2-27 HII"),
        ("Pleione_M45", "28 Tau", None, None, 0.40, "blue", "Pleione + Atlas M45 eastern reflection halos"),
        ("Electra_M45", "17 Tau", None, None, 0.40, "blue", "Mag 3.70 Electra M45 western reflection halo"),
        ("Alcyone_M45", "eta Tau", None, None, 0.40, "blue", "Mag 2.87 Alcyone brightest Pleiad reflection halo"),
        ("DeltaSco", "del Sco", None, None, 0.50, "ha_or_red", "Mag 2.32 Dschubba halo on Scorpius dust/H-alpha"),
        ("PiSco", "pi. Sco", None, None, 0.50, "ha_or_red", "Mag 2.91 Fang halo inside Sh2-1 complex"),
        ("XiPer_Menkib", "ksi Per", None, None, 0.50, "ha_or_red", "Mag 4.06 Menkib beacon adjacent to NGC 1499"),
        ("AE_Aurigae", "AE Aur", None, None, 0.45, "blue", "AE Aurigae ionizing star inside IC 405 Flaming Star"),
        ("MuCep_GarnetStar", "mu. Cep", None, None, 0.50, "ha_or_red", "Herschel's Garnet Star supergiant on IC 1396 rim"),
        ("EtaCarinae_Core", "eta Car", None, None, 0.40, "ha_or_red", "Eta Carinae Homunculus & Keyhole extreme core"),
    ]
    beacon_targets: List[Dict[str, Any]] = []
    for (t_id, star_key, exp_ra, exp_dec, fov, band_pref, notes) in beacon_specs:
        s_row = cats.lookup_star(star_key)
        ra = exp_ra if exp_ra is not None else round(s_row["ra"], 5)
        dec = exp_dec if exp_dec is not None else round(s_row["dec"], 5)
        beacon_targets.append(
            {
                "id": t_id,
                "subcategory": "beacon_star_halos",
                "ra": ra,
                "dec": dec,
                "fov": fov,
                "band_pref": band_pref,
                "star_mag": s_row["mag"],
                "catalog_source": f"stars.csv:{s_row['name']}",
                "notes": notes,
            }
        )
    assert len(beacon_targets) == 20

    # -------------------------------------------------------------------------
    # Sub-category 1: dark_reflection_dust (45 targets, fov=0.65)
    #   - 10 famous reflection/dark dust complexes
    #   - 35 well-spaced Lynds Dark Nebulae parsed from ldn.csv (fov=0.65)
    # -------------------------------------------------------------------------
    merope_row = cats.lookup_star("23 Tau")
    ngc7023_row = cats.ngc["NGC7023"]
    ngc1333_row = cats.ngc["NGC1333"]
    rho_oph_row = cats.lookup_star("rho Oph A")
    ldn1251_row = cats.ldn_by_name["LdN-1251"]

    famous_dust_targets: List[Dict[str, Any]] = [
        {
            "id": "M45_Pleiades_Merope",
            "subcategory": "dark_reflection_dust",
            "ra": round(merope_row["ra"], 5),
            "dec": round(merope_row["dec"], 5),
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "messier.csv:M45+stars.csv:23 Tau",
            "notes": "Merope reflection nebula IC 349 striated dust filaments",
        },
        {
            "id": "IC2118_WitchHead",
            "subcategory": "dark_reflection_dust",
            "ra": 76.22500,
            "dec": -7.25000,
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "ic.csv:IC2118",
            "notes": "Witch Head blue reflection dust cloud illuminated by Rigel",
        },
        {
            "id": "NGC7023_Iris",
            "subcategory": "dark_reflection_dust",
            "ra": round(ngc7023_row["ra"], 5),
            "dec": round(ngc7023_row["dec"], 5),
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "ngc.csv:NGC7023",
            "notes": "Iris reflection nebula + surrounding LBN/LDN Cepheus dark dust",
        },
        {
            "id": "NGC1333_PerseusDust",
            "subcategory": "dark_reflection_dust",
            "ra": round(ngc1333_row["ra"], 5),
            "dec": round(ngc1333_row["dec"], 5),
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "ngc.csv:NGC1333",
            "notes": "NGC 1333 Perseus molecular cloud reflection & Herbig-Haro dust",
        },
        {
            "id": "Rho_Ophiuchi_AntaresDust",
            "subcategory": "dark_reflection_dust",
            "ra": round(rho_oph_row["ra"], 5),
            "dec": round(rho_oph_row["dec"], 5),
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "stars.csv:rho Oph A",
            "notes": "Rho Ophiuchi reflection nebula IC 4604 & dark dust lanes",
        },
        {
            "id": "B33_OrionDust",
            "subcategory": "dark_reflection_dust",
            "ra": 85.24580,
            "dec": -2.45830,
            "fov": 0.65,
            "band_pref": "ha_or_red",
            "catalog_source": "Barnard:B33",
            "notes": "Barnard 33 Horsehead dark dust cloud & NGC 2023 dust",
        },
        {
            "id": "B68_DarkGlobule",
            "subcategory": "dark_reflection_dust",
            "ra": 260.65830,
            "dec": -23.82640,
            "fov": 0.65,
            "band_pref": "ha_or_red",
            "catalog_source": "Barnard:B68",
            "notes": "Barnard 68 opaque Bok globule against crowded Ophiuchus starfield",
        },
        {
            "id": "LDN1251_RottenFish",
            "subcategory": "dark_reflection_dust",
            "ra": round(ldn1251_row["ra"], 5),
            "dec": round(ldn1251_row["dec"], 5),
            "fov": 0.65,
            "band_pref": "ha_or_red",
            "catalog_source": "ldn.csv:LdN-1251",
            "notes": "LDN 1251 Rotten Fish dark molecular cloud in Cepheus flare",
        },
        {
            "id": "VdB141_GhostNebula",
            "subcategory": "dark_reflection_dust",
            "ra": 319.22500,
            "dec": 68.26000,
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "VdB:VdB141_Sh2-136",
            "notes": "vdB 141 Ghost reflection & Bok globule dust complex",
        },
        {
            "id": "VdB152_WolfCave",
            "subcategory": "dark_reflection_dust",
            "ra": 333.32000,
            "dec": 70.25500,
            "fov": 0.65,
            "band_pref": "blue",
            "catalog_source": "VdB:VdB152_B175",
            "notes": "vdB 152 Wolf's Cave reflection tip & Barnard 175 dark pillar",
        },
    ]

    # Select 35 well-spaced LDNs from ldn.csv via deterministic spherical max-min
    # separation against ALL 105 already-defined targets so zero fields collide.
    occupied_xyz: List[Tuple[float, float, float]] = [
        _to_unit_xyz(t["ra"], t["dec"])
        for t in (famous_dust_targets + star_cluster_targets + widefield_targets + beacon_targets)
    ]

    chosen_ldns: List[Dict[str, Any]] = []
    chosen_names = {"LdN-1251"}  # already included as LDN1251_RottenFish

    # Iconic well-separated LDN dark clouds as deterministic seeds (verified >= 3 deg from all 105 targets)
    seed_ldn_names = ["LdN-43", "LdN-673", "LdN-1235", "LdN-1495", "LdN-1622"]
    for s_name in seed_ldn_names:
        if s_name in cats.ldn_by_name:
            entry = cats.ldn_by_name[s_name]
            xyz = _to_unit_xyz(entry["ra"], entry["dec"])
            min_sep = min(_angular_sep_xyz(xyz, occ) for occ in occupied_xyz)
            if min_sep >= 2.0:
                chosen_ldns.append(entry)
                chosen_names.add(s_name)
                occupied_xyz.append(xyz)

    ldn_pool = [
        (entry, _to_unit_xyz(entry["ra"], entry["dec"]))
        for entry in cats.ldn
        if entry["name"] not in chosen_names
    ]

    while len(chosen_ldns) < 35:
        best_entry: Optional[Dict[str, Any]] = None
        best_xyz: Optional[Tuple[float, float, float]] = None
        best_min_dist = -1.0
        for entry, xyz in ldn_pool:
            if entry["name"] in chosen_names:
                continue
            min_d = min(_angular_sep_xyz(xyz, occ) for occ in occupied_xyz)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_entry = entry
                best_xyz = xyz
        assert best_entry is not None and best_xyz is not None
        chosen_ldns.append(best_entry)
        chosen_names.add(best_entry["name"])
        occupied_xyz.append(best_xyz)

    ldn_targets: List[Dict[str, Any]] = []
    for entry in chosen_ldns:
        # Format e.g. "LdN-673" -> "LDN0673"
        num_part = entry["name"].split("-")[-1]
        ldn_id = f"LDN{int(num_part):04d}" if num_part.isdigit() else entry["name"].replace("-", "")
        ldn_targets.append(
            {
                "id": ldn_id,
                "subcategory": "dark_reflection_dust",
                "ra": round(entry["ra"], 5),
                "dec": round(entry["dec"], 5),
                "fov": 0.65,
                "band_pref": "ha_or_red",
                "catalog_source": f"ldn.csv:{entry['name']}",
                "notes": f"Lynds Dark Nebula {entry['name']} silhouette & dust field",
            }
        )

    dark_reflection_targets = famous_dust_targets + ldn_targets
    assert len(dark_reflection_targets) == 45

    all_targets = (
        dark_reflection_targets
        + star_cluster_targets
        + widefield_targets
        + beacon_targets
    )
    assert len(all_targets) == 140

    # Assign 1..140 index, strict every-5th "test" split (28 test, 112 train),
    # and 40 stratified co-registered Official ESA Gaia DR3 flux-G selections
    # (10 dark_reflection_dust + 14 star_clusters + 8 widefield_crowded + 8 beacon_star_halos = 40).
    gaia_selected_indices = set(
        # 10 in dark_reflection_dust (1..45): 8 train + 2 test
        [1, 3, 5, 7, 9, 12, 18, 25, 33, 41]
        # 14 in star_clusters (46..95): 11 train + 3 test
        + [46, 48, 50, 53, 57, 61, 65, 69, 73, 77, 85, 87, 88, 90]
        # 8 in widefield_crowded (96..120): 6 train + 2 test
        + [96, 97, 100, 103, 108, 112, 115, 116]
        # 8 in beacon_star_halos (121..140): 6 train + 2 test
        + [121, 122, 123, 125, 126, 128, 134, 140]
    )
    assert len(gaia_selected_indices) == 40

    seen_ids = set()
    for idx, tgt in enumerate(all_targets, start=1):
        assert tgt["id"] not in seen_ids, f"Duplicate target id: {tgt['id']}"
        seen_ids.add(tgt["id"])
        tgt["index"] = idx
        tgt["split"] = "test" if (idx % 5 == 0) else "train"
        tgt["fetch_gaia_g"] = idx in gaia_selected_indices

    return all_targets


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


def build_skyview_url(
    survey: str,
    ra: float,
    dec: float,
    fov: float,
    size: int = IMAGE_SIZE,
) -> str:
    survey_enc = quote(survey, safe="+")
    return (
        f"{NASA_SKYVIEW_ENDPOINT}?Position={ra},{dec}"
        f"&Survey={survey_enc}&Pixels={size}&Size={fov}"
        f"&Projection=Tan&Coordinates=ICRS&Return=FITS"
    )


def is_captcha_or_challenge(resp: requests.Response) -> bool:
    """Strictly detect anti-bot/CAPTCHA HTML pages; NEVER bypass or solve them."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        snippet = resp.text[:2048].lower()
        for marker in ("captcha", "turnstile", "verify you are human", "cf-challenge", "hcaptcha", "recaptcha"):
            if marker in snippet:
                return True
    return False


def fetch_fits_bytes(url: str, max_retries: int = 3) -> Optional[bytes]:
    """Fetch raw FITS bytes with timeout=20 and retries; immediately abort on non-FITS/CAPTCHA."""
    sess = get_session()
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=REQUEST_TIMEOUT)
            if is_captcha_or_challenge(resp):
                return None
            if resp.status_code == 200 and len(resp.content) >= 2880:
                head = resp.content[:80].lstrip()
                if head.startswith(b"SIMPLE"):
                    return resp.content
                return None
            if resp.status_code in (400, 404):
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.1 * (attempt + 1) + random.uniform(0.1, 0.5))
                continue
            return None
        except requests.RequestException:
            if attempt < max_retries - 1:
                time.sleep(1.1 * (attempt + 1) + random.uniform(0.1, 0.5))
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
    """Replace any NaN/Inf pixels with smooth 2D neighborhood median while keeping valid pixels bit-exact."""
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
    default_survey: str = "unknown",
    is_gaia: bool = False,
) -> Dict[str, Any]:
    """Re-open saved FITS from disk with astropy.io.fits and verify 384x384 float32 finite 2D integrity."""
    if not out_path.exists() or out_path.stat().st_size < 2880:
        raise RuntimeError(f"Missing or truncated FITS file: {out_path}")

    with fits.open(out_path, memmap=False) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header
        if data is None or data.ndim != 2:
            raise RuntimeError(f"Invalid FITS dimensions in {out_path}")
        if data.dtype.kind != "f" or data.dtype.itemsize != 4:
            raise RuntimeError(f"Expected float32 BITPIX=-32 in {out_path}, got {data.dtype}")
        arr = np.asarray(data, dtype=np.float32)
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"Expected ({IMAGE_SIZE}, {IMAGE_SIZE}), got {arr.shape} in {out_path}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values found in {out_path}")

        std_val = float(np.std(arr))
        nonzero_count = int(np.count_nonzero(arr))
        nonzero_frac = float(nonzero_count / arr.size)

        if is_gaia:
            if nonzero_count < 5 or float(np.max(arr)) <= 0.0 or std_val <= 0.0:
                raise RuntimeError(f"Empty Gaia DR3 flux-G map in {out_path}")
        else:
            if std_val <= 1e-6 or nonzero_frac <= 0.65:
                raise RuntimeError(
                    f"Degenerate observation FITS in {out_path} (std={std_val}, nz_frac={nonzero_frac:.3f})"
                )

        survey = str(hdr.get("SURVEY", default_survey))
        nanfill = int(hdr.get("NANFILL", 0))
        return {
            "filename": out_path.name,
            "path": str(out_path),
            "survey": survey,
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": "float32",
            "file_size_bytes": int(out_path.stat().st_size),
            "nans_replaced": nanfill,
            "nonzero_pixels": nonzero_count,
            "verified": True,
            "stats": {
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
                "mean": round(float(np.mean(arr)), 5),
                "median": round(float(np.median(arr)), 5),
                "std": round(std_val, 5),
                "nonzero_fraction": round(nonzero_frac, 6),
            },
        }


def save_and_verify_fits(
    out_path: Path,
    clean_data: np.ndarray,
    header: fits.Header,
    target: Dict[str, Any],
    survey_name: str,
    nans_replaced: int,
    is_gaia: bool = False,
) -> Dict[str, Any]:
    hdr = header.copy()
    for key in ("BSCALE", "BZERO", "BLANK"):
        if key in hdr:
            del hdr[key]

    hdr["OBJECT"] = (str(target["id"])[:68], "Tough-case target identifier")
    hdr["SUBCAT"] = (str(target["subcategory"])[:68], "Tough-case sub-category")
    hdr["SPLIT"] = (str(target["split"])[:16], "Dataset train/test split")
    hdr["SURVEY"] = (survey_name[:68], "Astronomical survey HiPS/SkyView ID")
    hdr["RA_ICRS"] = (float(target["ra"]), "Target center RA (deg, ICRS)")
    hdr["DEC_ICRS"] = (float(target["dec"]), "Target center Dec (deg, ICRS)")
    hdr["FOV_DEG"] = (float(target["fov"]), "Cutout field of view (deg)")
    hdr["CATSRC"] = (str(target["catalog_source"])[:68], "Catalogue coordinate origin")
    hdr["NANFILL"] = (int(nans_replaced), "NaN pixels sanitized")

    tmp_part = out_path.with_name(f"{out_path.name}.{os.getpid()}.{threading.get_ident()}.part")
    fits.PrimaryHDU(data=np.asarray(clean_data, dtype=np.float32), header=hdr).writeto(
        tmp_part, overwrite=True
    )
    os.replace(tmp_part, out_path)
    return verify_saved_fits(out_path, default_survey=survey_name, is_gaia=is_gaia)


def build_obs_candidates(target: Dict[str, Any]) -> List[Tuple[str, str, float]]:
    """
    Return ordered list of (survey_label, url, min_valid_frac) candidates for <id>_obs.fits:
      - "blue"           (reflection dust & O/B/A beacon halos): CDS/P/DSS2/blue -> SkyView DSS2+Blue -> DSS2/red
      - "wide_ha_or_red" (1.8..2.6 deg widefield): CDS/P/IPHAS/DR2/halpha (min_valid=0.88) -> CDS/P/DSS2/red -> SkyView
      - "ha_or_red"      (LDN dark dust, star clusters, HII/red beacons): CDS/P/IPHAS/DR2/halpha -> CDS/P/DSS2/red -> SkyView
    """
    ra, dec, fov = target["ra"], target["dec"], target["fov"]
    pref = target["band_pref"]
    cands: List[Tuple[str, str, float]] = []

    if pref == "blue":
        for ep in CDS_HIPS2FITS_ENDPOINTS:
            cands.append(("CDS/P/DSS2/blue", build_hips2fits_url(ep, "CDS/P/DSS2/blue", ra, dec, fov), 0.65))
        cands.append(("NASA_SkyView/DSS2+Blue", build_skyview_url("DSS2+Blue", ra, dec, fov), 0.65))
        for ep in CDS_HIPS2FITS_ENDPOINTS:
            cands.append(("CDS/P/DSS2/red", build_hips2fits_url(ep, "CDS/P/DSS2/red", ra, dec, fov), 0.65))
    else:
        min_iphas_frac = 0.88 if pref == "wide_ha_or_red" else 0.70
        # IPHAS DR2 covers Northern Galactic plane (-5 < Dec < +65); skip hopeless far-south calls for speed
        if dec > -6.0:
            cands.append(
                (
                    "CDS/P/IPHAS/DR2/halpha",
                    build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/IPHAS/DR2/halpha", ra, dec, fov),
                    min_iphas_frac,
                )
            )
        for ep in CDS_HIPS2FITS_ENDPOINTS:
            cands.append(("CDS/P/DSS2/red", build_hips2fits_url(ep, "CDS/P/DSS2/red", ra, dec, fov), 0.65))
        cands.append(("NASA_SkyView/DSS2+Red", build_skyview_url("DSS2+Red", ra, dec, fov), 0.65))
        cands.append(("NASA_SkyView/DSS", build_skyview_url("DSS", ra, dec, fov), 0.65))
    return cands


def download_obs_fits(target: Dict[str, Any]) -> Dict[str, Any]:
    out_path = OUT_DIR / f"{target['id']}_obs.fits"
    if out_path.exists():
        try:
            return verify_saved_fits(out_path, is_gaia=False)
        except Exception:
            out_path.unlink(missing_ok=True)

    for survey_label, url, min_valid_frac in build_obs_candidates(target):
        retries = 2 if "IPHAS" in survey_label else 3
        raw_bytes = fetch_fits_bytes(url, max_retries=retries)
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
        if fin_frac > min_valid_frac and valid_frac > min_valid_frac and std_val > 1e-6:
            clean_arr, n_filled = fill_nans_with_local_median(arr, kernel_size=9)
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_arr,
                header=hdr,
                target=target,
                survey_name=survey_label,
                nans_replaced=n_filled,
                is_gaia=False,
            )
            info["raw_valid_fraction"] = round(valid_frac, 6)
            return info

    raise RuntimeError(f"Failed all observation survey candidates for {target['id']}")


def download_gaia_g_fits(target: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not target.get("fetch_gaia_g", False):
        return None

    out_path = OUT_DIR / f"{target['id']}_gaia_g.fits"
    if out_path.exists():
        try:
            return verify_saved_fits(out_path, default_survey="CDS/P/DM/flux-G/I/355/gaiadr3", is_gaia=True)
        except Exception:
            out_path.unlink(missing_ok=True)

    ra, dec, fov = target["ra"], target["dec"], target["fov"]
    candidates = [
        ("CDS/P/DM/flux-G/I/355/gaiadr3", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/DM/flux-G/I/355/gaiadr3", ra, dec, fov)),
        ("CDS/P/DM/flux-G/I/355/gaiadr3", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[1], "CDS/P/DM/flux-G/I/355/gaiadr3", ra, dec, fov)),
        ("CDS/P/DM/flux-Rp/I/355/gaiadr3", build_hips2fits_url(CDS_HIPS2FITS_ENDPOINTS[0], "CDS/P/DM/flux-Rp/I/355/gaiadr3", ra, dec, fov)),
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
        n_nans = int(np.sum(~fin_mask))
        clean_gaia = np.where(fin_mask, arr, 0.0).astype(np.float32)
        clean_gaia = np.maximum(clean_gaia, 0.0).astype(np.float32)
        pos_px = int(np.count_nonzero(clean_gaia > 0.0))
        std_val = float(np.std(clean_gaia))
        if pos_px >= 5 and std_val > 0.0:
            info = save_and_verify_fits(
                out_path=out_path,
                clean_data=clean_gaia,
                header=hdr,
                target=target,
                survey_name=survey_label,
                nans_replaced=n_nans,
                is_gaia=True,
            )
            return info

    raise RuntimeError(f"Failed Official ESA Gaia DR3 flux-G download for {target['id']}")


def process_target(target: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    obs_info = download_obs_fits(target)
    gaia_info = download_gaia_g_fits(target)
    dt = time.perf_counter() - t0

    gaia_str = f" | gaia_g=OK(nz={gaia_info['nonzero_pixels']})" if gaia_info else ""
    log(
        f"[{target['index']:03d}/140] [{target['split']:5s}] [{target['subcategory']:20s}] "
        f"{target['id']:28s} -> {obs_info['survey']}{gaia_str} ({dt:.1f}s)"
    )

    return {
        "index": target["index"],
        "id": target["id"],
        "subcategory": target["subcategory"],
        "split": target["split"],
        "ra_deg": target["ra"],
        "dec_deg": target["dec"],
        "fov_deg": target["fov"],
        "projection": "TAN",
        "coordsys": "ICRS",
        "resolution": [IMAGE_SIZE, IMAGE_SIZE],
        "band_preference": target["band_pref"],
        "catalog_source": target["catalog_source"],
        "notes": target["notes"],
        "star_mag": target.get("star_mag"),
        "obs_fits": obs_info,
        "gaia_g_fits": gaia_info,
    }


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("=== Subagent R3: Wide-Scale Tough Cases (140 Targets + 40 Gaia DR3 flux-G) Downloader ===")
    log(f"Siril catalogues : {SIRIL_CAT_DIR}")
    log(f"Output directory : {OUT_DIR}")
    log(f"Temp/Cache dir   : {TMP_DIR}")

    cats = SirilCatalogues(SIRIL_CAT_DIR)
    log(
        f"Loaded Siril CSVs: messier={len(cats.messier)}, ngc={len(cats.ngc)}, "
        f"ldn={len(cats.ldn)}, stars={len(cats.stars)}"
    )

    targets = build_140_tough_case_targets(cats)
    log(
        f"Built {len(targets)} distinct targets | workers={MAX_WORKERS} | timeout={REQUEST_TIMEOUT}s | "
        f"resolution={IMAGE_SIZE}x{IMAGE_SIZE} float32 TAN ICRS\n"
    )

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    errors: List[str] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        fut_map = {pool.submit(process_target, tgt): tgt for tgt in targets}
        for fut in as_completed(fut_map):
            tgt = fut_map[fut]
            try:
                results_by_idx[tgt["index"]] = fut.result()
            except Exception as exc:
                err_msg = f"Target {tgt['index']} ({tgt['id']}) failed: {exc}"
                log(f"[ERROR] {err_msg}")
                errors.append(err_msg)

    ordered = [results_by_idx[i] for i in sorted(results_by_idx.keys())]

    # Independent disk-level astropy.io.fits verification pass across EVERY .fits file in OUT_DIR
    disk_fits_files = sorted(OUT_DIR.glob("*.fits"))
    verified_obs = 0
    verified_gaia_g = 0
    survey_breakdown: Dict[str, int] = {}
    subcat_counts: Dict[str, Dict[str, int]] = {}
    corrupt_files: List[str] = []

    for item in ordered:
        sc = item["subcategory"]
        sp = item["split"]
        if sc not in subcat_counts:
            subcat_counts[sc] = {"total": 0, "train": 0, "test": 0, "gaia_g": 0}
        subcat_counts[sc]["total"] += 1
        subcat_counts[sc][sp] += 1

        obs = item.get("obs_fits")
        if obs:
            chk = verify_saved_fits(Path(obs["path"]), obs["survey"], is_gaia=False)
            verified_obs += 1
            sv = chk["survey"]
            survey_breakdown[sv] = survey_breakdown.get(sv, 0) + 1

        gg = item.get("gaia_g_fits")
        if gg:
            verify_saved_fits(Path(gg["path"]), gg["survey"], is_gaia=True)
            verified_gaia_g += 1
            subcat_counts[sc]["gaia_g"] += 1

    # Also check every FITS file physically present in OUT_DIR
    verified_on_disk_total = 0
    for fpath in disk_fits_files:
        try:
            verify_saved_fits(fpath, is_gaia=fpath.name.endswith("_gaia_g.fits"))
            verified_on_disk_total += 1
        except Exception as exc:
            corrupt_files.append(f"{fpath.name}: {exc}")

    train_count = sum(1 for item in ordered if item["split"] == "train")
    test_count = sum(1 for item in ordered if item["split"] == "test")
    elapsed_s = round(time.perf_counter() - t_start, 2)

    manifest = {
        "dataset": "wide_scale_tough_cases",
        "description": (
            "140 Wide-Scale Tough-Case Celestial Targets (Crowded Star Clusters, Bright Beacon Star Halos, "
            "Camera-Lens Wide-Field Milky Way Clouds & LDN/Reflection Dark Dust) + 40 Co-Registered "
            "Official ESA Gaia DR3 flux-G FITS Maps (384x384 float32 TAN ICRS)"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(OUT_DIR),
        "siril_catalogue_dir": str(SIRIL_CAT_DIR),
        "framing": {
            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,
            "dtype": "float32",
            "projection": "TAN",
            "coordsys": "ICRS",
        },
        "summary": {
            "requested_targets": len(targets),
            "completed_targets": len(ordered),
            "train_targets": train_count,
            "test_targets_held_out": test_count,
            "verified_obs_fits": verified_obs,
            "verified_gaia_dr3_flux_g_fits": verified_gaia_g,
            "total_verified_fits_files": verified_on_disk_total,
            "subcategory_breakdown": subcat_counts,
            "obs_survey_breakdown": survey_breakdown,
            "corrupt_files": corrupt_files,
            "errors": errors,
            "elapsed_seconds": elapsed_s,
        },
        "targets": ordered,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    log("\n=== WIDE-SCALE TOUGH CASES FINAL AUDIT ===")
    log(json.dumps(manifest["summary"], indent=2))
    log(f"Manifest written to: {MANIFEST_PATH}")

    if (
        len(ordered) != 140
        or verified_obs != 140
        or verified_gaia_g != 40
        or verified_on_disk_total != 180
        or test_count != 28
        or train_count != 112
        or corrupt_files
        or errors
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
