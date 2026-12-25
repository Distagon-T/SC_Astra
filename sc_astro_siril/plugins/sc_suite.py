#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
SC Astro Narrowband Suite — Unified 4-Tab Flagship Workstation for Siril 1.4.6
==============================================================================
Combines BlurXTerminator, StarXTerminator, NoiseXTerminator, and the 1-Click
Narrowband Pipeline (BXT -> SXT -> NXT) tailored for ZWO ASI294MM Pro (IMX492)
monochrome Ha / OIII / SII & SHO / HOO deep-sky astrophotography.

Execution Modes:
  1. Siril 1.4.6 Interactive 4-Tab PyQt6 Flagship GUI (Scripts -> SC_Astro_Studio)
  2. Siril 1.4.6 Headless / pyscript CLI:
       pyscript SC_Astro_Studio.py --apply --steps bxt,sxt,nxt
  3. Standalone FITS Batch Pipeline CLI:
       python SC_Astro_Studio.py --input in.fit --output out.fit --stars-output stars.fit
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. CRITICAL ENVIRONMENT & DISK BOOTSTRAP (Zero C: drive downloads/temp!)
# ---------------------------------------------------------------------------
sys.dont_write_bytecode = True
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_THIS_FILE = Path(__file__).resolve()
_PLUGINS_DIR = _THIS_FILE.parent
_REPO_ROOT = _PLUGINS_DIR.parent.parent
_ADDON_ROOT = (
    Path(r"E:\myAstraAddon")
    if (sys.platform == "win32" and Path(r"E:\myAstraAddon").exists())
    else _REPO_ROOT
)
_PACKAGES_DIR = _ADDON_ROOT / ".py312_packages"

if sys.platform == "win32" and _ADDON_ROOT.exists():
    _TMP_DIR = _ADDON_ROOT / ".tmp"
    _ASTROPY_CACHE = _TMP_DIR / "astropy"
    try:
        _TMP_DIR.mkdir(parents=True, exist_ok=True)
        _ASTROPY_CACHE.mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = str(_TMP_DIR)
        os.environ["TMP"] = str(_TMP_DIR)
        os.environ["ASTROPY_CACHE_DIR"] = str(_ASTROPY_CACHE)
    except Exception:
        pass

for _p in (_PLUGINS_DIR, _PACKAGES_DIR, _ADDON_ROOT, _REPO_ROOT):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.insert(0, _ps)

for _siril_pymod in (
    Path(os.environ.get("LOCALAPPDATA", "")) / "siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "org.siril.Siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "siril" / ".python_module",
    Path.home() / ".local" / "share" / "siril" / ".python_module",
):
    if _siril_pymod.is_dir() and str(_siril_pymod) not in sys.path:
        sys.path.append(str(_siril_pymod))

# IMPORTANT (Windows DLL Load Order): Import torch BEFORE PyQt6!
try:
    import torch  # noqa: F401
except Exception:
    torch = None  # type: ignore

import numpy as np

try:
    import sirilpy as s
except Exception:
    s = None  # type: ignore

try:
    from sc_astro_siril.sensor_physics import FITSContext, analyze_fits_context
    from sc_astro_siril.processors import (
        BlurXParams,
        NoiseXParams,
        StarXParams,
        get_device_info,
        get_models_dir,
        run_blurx,
        run_noisex,
        run_starx,
    )
    _SC_IMPORT_ERROR: Optional[Exception] = None
except Exception as _exc:
    FITSContext = Any  # type: ignore
    BlurXParams = None  # type: ignore
    NoiseXParams = None  # type: ignore
    StarXParams = None  # type: ignore
    analyze_fits_context = None  # type: ignore
    get_device_info = None  # type: ignore
    get_models_dir = None  # type: ignore
    run_blurx = None  # type: ignore
    run_noisex = None  # type: ignore
    run_starx = None  # type: ignore
    _SC_IMPORT_ERROR = _exc

from sc_astro_siril.plugins import sc_blurx as mod_bxt
from sc_astro_siril.plugins import sc_noisex as mod_nxt
from sc_astro_siril.plugins import sc_starx as mod_sxt

VERSION = "1.0.0"

UNDO_BXT_SUITE = "SC Suite 1: BlurXTerminator NB"   # <= 70 bytes
UNDO_SXT_SUITE = "SC Suite 2: StarXTerminator NB"   # <= 70 bytes
UNDO_NXT_SUITE = "SC Suite 3: NoiseXTerminator NB"  # <= 70 bytes

# ---------------------------------------------------------------------------
# 1-Click Narrowband Pipeline Workflow Presets (ZWO ASI294MM Pro)
# ---------------------------------------------------------------------------
SUITE_WORKFLOW_PRESETS: Dict[str, Dict[str, Any]] = {
    "通用全场景均衡流水线 (Universal Balanced: BXT → NXT 保星)": {
        "aliases": ("universal", "default", "general", "balanced"),
        "run_bxt": True,
        "run_sxt": False,
        "run_nxt": True,
        "bxt_preset": "通用均衡默认 (Universal Balanced — 窄带/宽带通用)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "通用均衡默认降噪 (Universal Balanced Denoise)",
    },
    "通用全场景去星流水线 (Universal Starless: BXT → SXT → NXT)": {
        "aliases": ("universal_starless", "starless_full"),
        "run_bxt": True,
        "run_sxt": True,
        "run_nxt": True,
        "bxt_preset": "通用均衡默认 (Universal Balanced — 窄带/宽带通用)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "通用均衡默认降噪 (Universal Balanced Denoise)",
    },
    "ASI294MM 线性单通道黄金全流程 (Ha/SII: BXT → SXT → NXT)": {
        "aliases": ("ha", "linear_full", "gold"),
        "run_bxt": True,
        "run_sxt": True,
        "run_nxt": True,
        "bxt_preset": "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "ASI294MM Gain120 Ha 标准降噪",
    },
    "ASI294MM OIII 强光晕消光晕+去星+弱壳保护全流程 (OIII Full)": {
        "aliases": ("oiii", "oiii_full"),
        "run_bxt": True,
        "run_sxt": True,
        "run_nxt": True,
        "bxt_preset": "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)",
        "sxt_preset": "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)",
        "nxt_preset": "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)",
    },
    "ASI294MM SII 极弱信噪比保护全流程 (SII Low-SNR Full)": {
        "aliases": ("sii", "sii_full"),
        "run_bxt": True,
        "run_sxt": True,
        "run_nxt": True,
        "bxt_preset": "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)",
    },
    "SHO / HOO 线性合成图一键精修流水线 (Composite Full)": {
        "aliases": ("sho", "hoo", "composite"),
        "run_bxt": True,
        "run_sxt": True,
        "run_nxt": True,
        "bxt_preset": "默认窄带均衡 (Default Narrowband Balanced)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "SHO/HOO 合成图降噪",
    },
    "宽带 RGB / L明度 星系保星精修流水线 (Broadband Galaxy: BXT → NXT)": {
        "aliases": ("rgb", "lrgb", "galaxy", "l"),
        "run_bxt": True,
        "run_sxt": False,
        "run_nxt": True,
        "bxt_preset": "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)",
    },
    "宽带 RGB 反射/暗分子云全流程 (Broadband Nebula: BXT → SXT → NXT)": {
        "aliases": ("rgb_nebula", "reflection", "ifn"),
        "run_bxt": True,
        "run_sxt": True,
        "run_nxt": True,
        "bxt_preset": "宽带 RGB 合成图 — 反射/暗分子云 (RGB Reflection / IFN)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "宽带 RGB / OSC 深度消彩斑 (OSC / IFN Deep Chroma)",
    },
    "保留星点仅锐化+降噪 (Keep Stars: BXT → NXT)": {
        "aliases": ("keep_stars", "bxt_nxt"),
        "run_bxt": True,
        "run_sxt": False,
        "run_nxt": True,
        "bxt_preset": "默认窄带均衡 (Default Narrowband Balanced)",
        "sxt_preset": "线性窄带无损去星 (Linear Narrowband + Save Stars)",
        "nxt_preset": "ASI294MM Gain120 Ha 标准降噪",
    },
}


def _require_sc_backend() -> None:
    if _SC_IMPORT_ERROR is not None or run_blurx is None or run_starx is None or run_noisex is None:
        raise RuntimeError(
            f"无法加载 sc_astro_siril 核心包 (Failed to import sc_astro_siril): {_SC_IMPORT_ERROR}"
        )


def recommend_suite_workflow_for_context(ctx: Any) -> str:
    band = str(getattr(ctx, "channel_band", getattr(ctx, "filter_name", "Broadband"))).upper()
    flt = str(getattr(ctx, "filter_name", "Broadband")).upper()
    ch = int(getattr(ctx, "channels", 1))
    if flt in ("SHO", "HOO") or band in ("SHO", "HOO"):
        return "SHO / HOO 线性合成图一键精修流水线 (Composite Full)"
    if band in ("RGB", "L", "R", "G", "B") or (ch == 3 and flt == "BROADBAND"):
        return "宽带 RGB / L明度 星系保星精修流水线 (Broadband Galaxy: BXT → NXT)"
    if flt == "OIII" or band == "OIII":
        return "ASI294MM OIII 强光晕消光晕+去星+弱壳保护全流程 (OIII Full)"
    if flt == "SII" or band == "SII":
        return "ASI294MM SII 极弱信噪比保护全流程 (SII Low-SNR Full)"
    if flt == "HA" or band == "HA":
        return "ASI294MM 线性单通道黄金全流程 (Ha/SII: BXT → SXT → NXT)"
    return "通用全场景均衡流水线 (Universal Balanced: BXT → NXT 保星)"


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Headless Pipeline Execution
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="SC_Astro_Studio.py",
        description="SC Astro Narrowband Suite — 1-Click BXT -> SXT -> NXT Pipeline for Siril 1.4.6",
    )
    p.add_argument("--input", "-i", type=str, default=None, help="Standalone input FITS path")
    p.add_argument("--output", "-o", type=str, default=None, help="Standalone final output FITS path")
    p.add_argument(
        "--batch-dir",
        "--batch_dir",
        dest="batch_dir",
        type=str,
        default=None,
        help="Batch mode: input directory (or glob) of .fit/.fits/.fts files",
    )
    p.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default=None,
        help="Batch mode: output directory (defaults to <batch-dir>/sc_astro_out)",
    )
    p.add_argument(
        "--by-suffix",
        "--by_suffix",
        dest="by_suffix",
        action="store_true",
        default=True,
        help="Batch mode (default): auto-match channel strategy by trailing file suffix (*_Ha, *_OIII, *_L, *_R, *_G, *_B) with Universal fallback",
    )
    p.add_argument(
        "--uniform",
        dest="by_suffix",
        action="store_false",
        help="Batch mode: apply identical Universal/selected parameters to every file instead of suffix routing",
    )
    p.add_argument(
        "--suffix-map",
        "--suffix_map",
        dest="suffix_map",
        type=str,
        default=None,
        help="Batch mode optional custom suffix mapping, e.g. '_h=Ha,_o=OIII,_s=SII'",
    )
    p.add_argument(
        "--ext",
        type=str,
        default=".fit,.fits,.fts",
        help="Batch mode comma-separated FITS file extensions (default: .fit,.fits,.fts)",
    )
    p.add_argument(
        "--stars-output",
        "--stars_output",
        dest="stars_output",
        type=str,
        default=None,
        help="Output FITS path for extracted star layer (defaults to stars_<stem>.fit)",
    )
    p.add_argument("--apply", action="store_true", help="Run pipeline headlessly inside Siril")
    p.add_argument("--gui", action="store_true", help="Force interactive PyQt6 GUI")
    p.add_argument(
        "--lang",
        choices=("auto", "en", "zh"),
        default="auto",
        help="UI language: auto (OS/saved preference), en (English), or zh (Chinese)",
    )
    p.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Workflow preset alias (default, ha, oiii, sii, sho, keep_stars)",
    )
    p.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Comma-separated stages to execute, e.g. 'bxt,sxt,nxt' or 'bxt,nxt'",
    )
    p.add_argument("--skip-bxt", "--no-bxt", dest="skip_bxt", action="store_true")
    p.add_argument("--skip-sxt", "--no-sxt", dest="skip_sxt", action="store_true")
    p.add_argument("--skip-nxt", "--no-nxt", dest="skip_nxt", action="store_true")

    # Optional per-stage overrides
    p.add_argument("--sharpen-stars", "--sharpen_stars", dest="sharpen_stars", type=float, default=None)
    p.add_argument(
        "--sharpen-nonstellar", "--sharpen_nonstellar", dest="sharpen_nonstellar", type=float, default=None
    )
    p.add_argument("--adjust-halos", "--adjust_halos", dest="adjust_halos", type=float, default=None)
    p.add_argument("--generate-stars", "--generate_stars", dest="generate_stars", action="store_true", default=None)
    p.add_argument("--no-generate-stars", "--no-stars", dest="generate_stars", action="store_false")
    p.add_argument("--unscreen-stars", "--unscreen_stars", dest="unscreen_stars", action="store_true", default=None)
    p.add_argument("--protect-hii-knots", "--protect_hii_knots", dest="protect_hii_knots", type=float, default=None)
    p.add_argument("--halo-suppression", type=float, default=None)
    p.add_argument("--large-overlap", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--hot-pixel-rts-clean", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--narrowband-model", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--denoise", type=float, default=None)
    p.add_argument("--recombine", action="store_true", default=None)
    p.add_argument("--shrink-strength", type=float, default=None)
    p.add_argument("--detail", type=float, default=None)
    p.add_argument("--chroma-denoise", "--chroma_denoise", dest="chroma_denoise", type=float, default=None)
    p.add_argument("--filter-override", "--filter_override", dest="filter_override", type=str, default=None)
    p.add_argument("--tile-size", "--tile_size", dest="tile_size", type=int, default=None)
    p.add_argument("--use-gpu", "--use_gpu", dest="use_gpu", action="store_true", default=None)
    p.add_argument("--cpu", "--no-gpu", "--no_gpu", dest="use_gpu", action="store_false")
    return p


def build_pipeline_config_from_args(
    args: argparse.Namespace, ctx: Any = None
) -> Tuple[List[str], "BlurXParams", "StarXParams", "NoiseXParams"]:
    _require_sc_backend()
    bxt_p = BlurXParams()
    sxt_p = StarXParams(adaptive=True, recombine=bool(args.recombine))
    if args.shrink_strength is not None:
        if not 0 <= args.shrink_strength <= 1:
            raise ValueError("--shrink-strength must be in [0, 1]")
        sxt_p.shrink_strength = args.shrink_strength
    nxt_p = NoiseXParams(adaptive=True)

    run_b, run_s, run_n = True, True, True

    chosen_wf: Optional[Dict[str, Any]] = None
    if args.preset:
        key = args.preset.strip().lower()
        for title, wf in SUITE_WORKFLOW_PRESETS.items():
            if key == title.lower() or key in wf.get("aliases", ()):
                chosen_wf = wf
                break
        if chosen_wf is None:
            raise ValueError(f"未知流水线预设 (Unknown suite preset): {args.preset}")
    elif ctx is not None:
        rec_title = recommend_suite_workflow_for_context(ctx)
        chosen_wf = SUITE_WORKFLOW_PRESETS.get(rec_title)

    if chosen_wf:
        run_b = bool(chosen_wf["run_bxt"])
        run_s = bool(chosen_wf["run_sxt"])
        run_n = bool(chosen_wf["run_nxt"])
        for k, v in mod_bxt.BLURX_PRESETS[chosen_wf["bxt_preset"]].items():
            if k != "aliases" and hasattr(bxt_p, k):
                setattr(bxt_p, k, v)
        for k, v in mod_sxt.STARX_PRESETS[chosen_wf["sxt_preset"]].items():
            if k != "aliases" and hasattr(sxt_p, k):
                setattr(sxt_p, k, v)
        for k, v in mod_nxt.NOISEX_PRESETS[chosen_wf["nxt_preset"]].items():
            if k != "aliases" and hasattr(nxt_p, k):
                setattr(nxt_p, k, v)

    if args.steps:
        tokens = {t.strip().lower() for t in args.steps.split(",") if t.strip()}
        run_b = "bxt" in tokens or "blurx" in tokens
        run_s = "sxt" in tokens or "starx" in tokens
        run_n = "nxt" in tokens or "noisex" in tokens

    if args.skip_bxt:
        run_b = False
    if args.skip_sxt:
        run_s = False
    if args.skip_nxt:
        run_n = False

    if args.sharpen_stars is not None:
        bxt_p.sharpen_stars = float(np.clip(args.sharpen_stars, 0.0, 0.70))
    if args.sharpen_nonstellar is not None:
        bxt_p.sharpen_nonstellar = float(np.clip(args.sharpen_nonstellar, 0.0, 1.0))
    if args.adjust_halos is not None:
        bxt_p.adjust_halos = float(np.clip(args.adjust_halos, -0.50, 0.50))
    if args.generate_stars is not None:
        sxt_p.generate_stars = bool(args.generate_stars)
    if args.unscreen_stars is not None:
        sxt_p.unscreen_stars = bool(args.unscreen_stars)
    if args.protect_hii_knots is not None:
        sxt_p.protect_hii_knots = float(np.clip(args.protect_hii_knots, 0.0, 1.0))
    if args.halo_suppression is not None:
        sxt_p.halo_suppression = float(np.clip(args.halo_suppression, 0.0, 1.0))
    if args.large_overlap is not None:
        sxt_p.large_overlap = args.large_overlap
    if args.hot_pixel_rts_clean is not None:
        nxt_p.hot_pixel_rts_clean = args.hot_pixel_rts_clean
    if args.narrowband_model is not None:
        nxt_p.narrowband_model = args.narrowband_model
    if args.denoise is not None:
        nxt_p.denoise = float(np.clip(args.denoise, 0.0, 1.0))
    if args.detail is not None:
        nxt_p.detail = float(np.clip(args.detail, 0.0, 1.0))
    if getattr(args, "chroma_denoise", None) is not None:
        nxt_p.chroma_denoise = float(np.clip(args.chroma_denoise, 0.0, 1.0))
    if args.filter_override is not None:
        nxt_p.filter_override = mod_nxt.normalize_filter_override(args.filter_override)
        sxt_p.filter_override = nxt_p.filter_override
    if args.tile_size is not None:
        tsz = max(128, int(args.tile_size))
        bxt_p.tile_size = tsz
        sxt_p.tile_size = tsz
        nxt_p.tile_size = tsz
    if args.use_gpu is not None:
        ug = bool(args.use_gpu)
        bxt_p.use_gpu = ug
        sxt_p.use_gpu = ug
        nxt_p.use_gpu = ug

    stages: List[str] = []
    if run_b:
        stages.append("bxt")
    if run_s:
        stages.append("sxt")
    if run_n:
        stages.append("nxt")
    if not stages:
        raise ValueError("至少需要启用一个流水线阶段 (At least one stage of bxt,sxt,nxt must be enabled).")
    return stages, bxt_p, sxt_p, nxt_p


def has_cli_action_flags(args: argparse.Namespace) -> bool:
    if args.recombine or args.shrink_strength is not None:
        return True
    keys = (
        "input",
        "output",
        "batch_dir",
        "output_dir",
        "stars_output",
        "preset",
        "steps",
        "sharpen_stars",
        "sharpen_nonstellar",
        "adjust_halos",
        "generate_stars",
        "unscreen_stars",
        "protect_hii_knots",
        "halo_suppression",
        "large_overlap",
        "hot_pixel_rts_clean",
        "narrowband_model",
        "denoise",
        "detail",
        "chroma_denoise",
        "filter_override",
        "tile_size",
        "use_gpu",
    )
    return bool(
        args.apply
        or args.skip_bxt
        or args.skip_sxt
        or args.skip_nxt
        or any(getattr(args, k, None) is not None for k in keys)
    )


def run_batch_cli(args: argparse.Namespace) -> int:
    _require_sc_backend()
    from sc_astro_siril.batch_runner import (
        build_batch_plan,
        discover_batch_fits_files,
        execute_batch_jobs,
    )

    exts = [e.strip() for e in str(args.ext or ".fit,.fits,.fts").split(",") if e.strip()]
    src = args.batch_dir
    files = discover_batch_fits_files([src], extensions=exts)
    if not files:
        print(f"[SC Astro Batch] 未在 '{src}' 中找到匹配的 FITS 文件 ({exts}).", file=sys.stderr)
        return 1

    base_dir = Path(src) if Path(src).is_dir() else files[0].parent
    out_dir = Path(args.output_dir) if args.output_dir else (base_dir / "sc_astro_out")

    stages, u_bxt, u_sxt, u_nxt = build_pipeline_config_from_args(args, ctx=None)
    use_gpu = True if args.use_gpu is None else bool(args.use_gpu)

    jobs = build_batch_plan(
        files=files,
        output_dir=out_dir,
        stages=stages,
        route_by_suffix=bool(args.by_suffix),
        custom_suffix_spec=args.suffix_map,
        uniform_bxt=u_bxt,
        uniform_sxt=u_sxt,
        uniform_nxt=u_nxt,
        use_gpu=use_gpu,
    )

    mode_str = "按文件后缀匹配通道 + 通用均衡兜底" if args.by_suffix else "统一参数模式"
    print(f"[SC Astro Batch] 共扫描到 {len(jobs)} 个文件 | 模式: {mode_str} | 阶段: {' -> '.join(stages).upper()}")
    for idx, jb in enumerate(jobs, start=1):
        print(f"  [{idx:02d}] {jb.input_path.name:<32} 后缀={jb.matched_suffix:<10} -> 策略={jb.channel_key:<10} -> {jb.output_path.name}")

    t0 = time.perf_counter()
    results = execute_batch_jobs(
        jobs,
        progress_cb=lambda j_i, tot, msg, frac: print(f"  ({int(frac*100):3d}%) {msg}"),
    )
    print(f"[SC Astro Batch] 全部完成: {len(results)}/{len(jobs)} 个文件 ({time.perf_counter() - t0:.2f}s) -> {out_dir}")
    return 0


def run_standalone_cli(args: argparse.Namespace) -> int:
    _require_sc_backend()
    if getattr(args, "batch_dir", None):
        return run_batch_cli(args)
    if not args.input or not args.output:
        print(
            "Error: Standalone Pipeline CLI requires both --input <in.fit> and --output <out.fit>.",
            file=sys.stderr,
        )
        return 2

    t0 = time.perf_counter()
    pixels, header, meta = mod_bxt.load_fits_file(args.input)
    hdr_dict = dict(header)
    ctx = analyze_fits_context(pixels, header_dict=hdr_dict)
    stages, bxt_p, sxt_p, nxt_p = build_pipeline_config_from_args(args, ctx=ctx)

    print(
        f"[SC Astro Suite] Pipeline {' -> '.join(st.upper() for st in stages)} | "
        f"Input: {args.input} ({pixels.shape}) | Sensor: {ctx.camera} | Filter: {ctx.filter_name}"
    )

    cur = pixels
    stars_saved: Optional[str] = None
    from sc_astro_siril.processors import plan_field_stages, recompose_image
    requested = sxt_p
    stages, sxt_p = plan_field_stages(stages, requested)
    n_stages = len(stages)

    for idx, stage in enumerate(stages, start=1):
        def _mk_prog(st_idx: int, st_name: str):
            def _cb(msg: str, frac: float) -> None:
                overall = ((st_idx - 1) + float(np.clip(frac, 0.0, 1.0))) / n_stages
                pct = int(round(overall * 100))
                print(f"\r  [{pct:3d}%] [{st_idx}/{n_stages} {st_name}] {msg:<52}", end="", flush=True)
            return _cb

        if stage == "bxt":
            cur, _ = run_blurx(cur, params=bxt_p, fits_ctx=ctx, progress_cb=_mk_prog(idx, "BXT"))
            ctx = analyze_fits_context(cur, header_dict=hdr_dict)
        elif stage == "sxt":
            cur, stars_arr, _ = run_starx(cur, params=sxt_p, fits_ctx=ctx, progress_cb=_mk_prog(idx, "SXT"))
            if requested.generate_stars and stars_arr is not None:
                if args.stars_output:
                    stars_saved = args.stars_output
                else:
                    out_p = Path(args.output)
                    stars_saved = str(out_p.parent / f"stars_{Path(args.input).stem}{out_p.suffix or '.fit'}")
                out_stars = np.transpose(stars_arr, (1, 2, 0)) if meta.get("transposed_hwc") else stars_arr
                mod_bxt.save_fits_file(
                    stars_saved,
                    out_stars,
                    header=header,
                    history_note=f"SC Astro Narrowband Suite v{VERSION}: deconvolved star layer",
                )
            ctx = analyze_fits_context(cur, header_dict=hdr_dict)
        elif stage == "compose":
            cur, _ = recompose_image(cur, stars_arr, requested)
        elif stage == "nxt":
            cur, _ = run_noisex(cur, params=nxt_p, fits_ctx=ctx, progress_cb=_mk_prog(idx, "NXT"))
            ctx = analyze_fits_context(cur, header_dict=hdr_dict)

    print()
    out_arr = np.transpose(cur, (1, 2, 0)) if meta.get("transposed_hwc") else cur
    mod_bxt.save_fits_file(
        args.output,
        out_arr,
        header=header,
        history_note=(f"SC Astro pipeline={'->'.join(stages)} "
                      f"recompose={requested.recombine} shrink={sxt_p.shrink_strength}"),
    )
    dt = time.perf_counter() - t0
    print(f"[SC Astro Suite] Pipeline Complete -> {args.output} ({dt:.2f}s)")
    if stars_saved:
        print(f"[SC Astro Suite] Saved Stars Layer -> {stars_saved}")
    return 0


def run_siril_headless(siril: Any, args: argparse.Namespace) -> int:
    _require_sc_backend()
    if not siril.is_image_loaded():
        siril.log(
            "[SC Astro Suite] 未加载图像，请先在 Siril 中打开 FITS 图像 (No image loaded).",
            s.LogColor.RED,
        )
        return 1

    t0 = time.perf_counter()
    keywords = siril.get_image_keywords()
    try:
        header_str = siril.get_image_fits_header(return_as="str")
    except Exception:
        header_str = None
    try:
        filename = siril.get_image_filename()
    except Exception:
        filename = None

    cur = siril.get_image_pixeldata()
    ctx = analyze_fits_context(cur, keywords=keywords)
    stages, bxt_p, sxt_p, nxt_p = build_pipeline_config_from_args(args, ctx=ctx)

    siril.log(
        f"[SC Astro Suite] 启动窄带流水线 ({' -> '.join(st.upper() for st in stages)}) | "
        f"{ctx.camera} | {ctx.filter_name}",
        s.LogColor.BLUE,
    )

    from sc_astro_siril.processors import plan_field_stages, recompose_image
    requested = sxt_p
    stages, sxt_p = plan_field_stages(stages, requested)
    n_stages = len(stages)
    try:
        for idx, stage in enumerate(stages, start=1):
            def _mk_prog(st_idx: int, st_name: str):
                def _cb(msg: str, frac: float) -> None:
                    overall = ((st_idx - 1) + float(np.clip(frac, 0.0, 1.0))) / n_stages
                    try:
                        siril.update_progress(f"[{st_idx}/{n_stages} {st_name}] {msg}", float(overall))
                    except Exception:
                        pass
                return _cb

            if stage == "bxt":
                stars = None
                if bxt_p.auto_psf:
                    try:
                        stars = siril.get_image_stars()
                    except Exception:
                        stars = None
                cur, _ = run_blurx(
                    cur, params=bxt_p, fits_ctx=ctx, siril_stars=stars, progress_cb=_mk_prog(idx, "BXT")
                )
                with siril.image_lock():
                    siril.undo_save_state(UNDO_BXT_SUITE)
                    siril.set_image_pixeldata(cur)
                ctx = analyze_fits_context(cur, keywords=keywords)

            elif stage == "sxt":
                cur, stars_arr, _ = run_starx(
                    cur, params=sxt_p, fits_ctx=ctx, progress_cb=_mk_prog(idx, "SXT")
                )
                with siril.image_lock():
                    siril.undo_save_state(UNDO_SXT_SUITE)
                    siril.set_image_pixeldata(cur)
                if requested.generate_stars and stars_arr is not None:
                    stars_fp, _ = mod_sxt.compute_siril_stars_filepath(
                        siril, image_filename=filename, custom_path=args.stars_output
                    )
                    mod_sxt.save_siril_star_layer(
                        siril,
                        stars_arr,
                        header_str=header_str,
                        stars_filepath=stars_fp,
                        unscreen_stars=sxt_p.unscreen_stars,
                        recombined=requested.recombine,
                    )
                ctx = analyze_fits_context(cur, keywords=keywords)

            elif stage == "compose":
                cur, _ = recompose_image(cur, stars_arr, requested)
                with siril.image_lock():
                    siril.undo_save_state("SC Astro Recompose")
                    siril.set_image_pixeldata(cur)
            elif stage == "nxt":
                cur, _ = run_noisex(
                    cur, params=nxt_p, fits_ctx=ctx, progress_cb=_mk_prog(idx, "NXT")
                )
                with siril.image_lock():
                    siril.undo_save_state(UNDO_NXT_SUITE)
                    siril.set_image_pixeldata(cur)
                ctx = analyze_fits_context(cur, keywords=keywords)

        dt = time.perf_counter() - t0
        siril.log(
            f"[SC Astro Suite] 一键窄带流水线全部完成 ({dt:.2f}s)! 每个阶段均已建立独立撤销点。",
            s.LogColor.GREEN,
        )
        return 0
    finally:
        try:
            siril.reset_progress()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# PyQt6 Unified 4-Tab Flagship Workstation GUI
# ---------------------------------------------------------------------------
def launch_siril_gui(
    siril: Any,
    standalone_fits_path: Optional[str] = None,
    lang: Optional[str] = None,
) -> int:
    _require_sc_backend()
    from sc_astro_siril.studio_ui import launch_nebula_glass_studio

    return launch_nebula_glass_studio(
        siril_iface=siril,
        initial_tab=3,
        standalone_fits_path=standalone_fits_path,
        lang=None if lang in (None, "auto") else lang,
    )


def _legacy_launch_siril_gui(siril: Any) -> int:
    _require_sc_backend()
    bxt_qt = mod_bxt.get_qt_Exports()
    sxt_qt = mod_sxt.get_qt_Exports()
    nxt_qt = mod_nxt.get_qt_Exports()

    from PyQt6.QtCore import Qt, QThread, pyqtSignal
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFrame,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    TelemetryCardWidget = bxt_qt["TelemetryCardWidget"]
    BlurXConfigPanel = bxt_qt["BlurXConfigPanel"]
    StarXConfigPanel = sxt_qt["StarXConfigPanel"]
    NoiseXConfigPanel = nxt_qt["NoiseXConfigPanel"]

    class SuiteTaskWorker(QThread):
        """
        Executes a single tool OR a multi-stage ROI preview / sequential stage step
        on a background QThread so the Qt GUI and Cancel button stay 100% responsive.
        """

        progress = pyqtSignal(str, float)
        finished_ok = pyqtSignal(object, object, dict, float)
        cancelled = pyqtSignal()
        failed = pyqtSignal(str, str)

        def __init__(
            self,
            stages: List[str],
            image: np.ndarray,
            fits_ctx: Any,
            bxt_params: "BlurXParams",
            sxt_params: "StarXParams",
            nxt_params: "NoiseXParams",
            siril_stars: Optional[list] = None,
            is_roi: bool = False,
            stage_index_offset: int = 0,
            total_pipeline_stages: int = 1,
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            self._stages = stages
            self._image = image
            self._fits_ctx = fits_ctx
            self._bxt_params = bxt_params
            self._sxt_params = sxt_params
            self._nxt_params = nxt_params
            self._siril_stars = siril_stars
            self._is_roi = is_roi
            self._offset = stage_index_offset
            self._total = max(1, total_pipeline_stages)
            self._cancel_flag = False

        def request_cancel(self) -> None:
            self._cancel_flag = True

        def _is_cancelled(self) -> bool:
            return self._cancel_flag

        def run(self) -> None:
            t0 = time.perf_counter()
            try:
                cur = self._image
                stars_out = None
                merged_info: Dict[str, Any] = {}
                local_count = max(1, len(self._stages))

                for i, st in enumerate(self._stages):
                    if self._cancel_flag:
                        self.cancelled.emit()
                        return

                    st_num = self._offset + i + 1
                    denom = self._total if not self._is_roi else local_count
                    base_idx = (self._offset + i) if not self._is_roi else i

                    def _mk_cb(label_tag: str, b_idx: int, d_cnt: int):
                        def _cb(msg: str, frac: float) -> None:
                            f_clamped = float(np.clip(frac, 0.0, 1.0))
                            overall = (b_idx + f_clamped) / float(d_cnt)
                            prefix = f"[{b_idx + 1}/{d_cnt} {label_tag}] " if d_cnt > 1 else f"[{label_tag}] "
                            self.progress.emit(prefix + str(msg), overall)
                        return _cb

                    if st == "bxt":
                        cur, info = run_blurx(
                            cur,
                            params=self._bxt_params,
                            fits_ctx=self._fits_ctx,
                            siril_stars=None if self._is_roi else self._siril_stars,
                            progress_cb=_mk_cb("BXT", base_idx, denom),
                            cancel_cb=self._is_cancelled,
                        )
                        if isinstance(info, dict):
                            if info.get("cancelled"):
                                self.cancelled.emit()
                                return
                            merged_info.update(info)

                    elif st == "sxt":
                        s_params = (
                            replace(self._sxt_params, generate_stars=False)
                            if self._is_roi
                            else self._sxt_params
                        )
                        cur, stars_out, info = run_starx(
                            cur,
                            params=s_params,
                            fits_ctx=self._fits_ctx,
                            progress_cb=_mk_cb("SXT", base_idx, denom),
                            cancel_cb=self._is_cancelled,
                        )
                        if isinstance(info, dict):
                            if info.get("cancelled"):
                                self.cancelled.emit()
                                return
                            merged_info.update(info)

                    elif st == "nxt":
                        cur, info = run_noisex(
                            cur,
                            params=self._nxt_params,
                            fits_ctx=self._fits_ctx,
                            progress_cb=_mk_cb("NXT", base_idx, denom),
                            cancel_cb=self._is_cancelled,
                        )
                        if isinstance(info, dict):
                            if info.get("cancelled"):
                                self.cancelled.emit()
                                return
                            merged_info.update(info)

                if self._cancel_flag:
                    self.cancelled.emit()
                    return
                self.finished_ok.emit(cur, stars_out, merged_info, time.perf_counter() - t0)
            except Exception as exc:
                if self._cancel_flag or "cancel" in str(exc).lower():
                    self.cancelled.emit()
                else:
                    self.failed.emit(str(exc), traceback.format_exc())

    class SuiteMainWindow(QMainWindow):
        """Flagship 4-Tab Narrowband AI Processing Workstation for Siril 1.4.6."""

        def __init__(self, siril_iface: Any) -> None:
            super().__init__()
            self.siril = siril_iface
            self._dark_theme = mod_bxt.detect_siril_dark_theme(siril_iface)

            self.orig_pixels: Optional[np.ndarray] = None
            self.viewport_pixels: Optional[np.ndarray] = None
            self.keywords: Any = None
            self.header_str: Optional[str] = None
            self.filename: Optional[str] = None
            self.fits_ctx: Any = None
            self.cached_siril_stars: Optional[list] = None
            self.telemetry_extra: str = "BXT + SXT + NXT Ready"
            self.preview_active: bool = False

            self._worker: Optional[SuiteTaskWorker] = None
            self._exec_kind: str = "single_full"  # "roi" | "pipeline_step"
            self._pipeline_queue: List[str] = []
            self._pipeline_total: int = 0
            self._pipeline_step_idx: int = 0
            self._pipeline_t0: float = 0.0
            self._current_stage: str = ""
            self._roi_paste_box: Optional[Tuple[int, int, int, int]] = None
            self._roi_trim_box: Optional[Tuple[int, int, int, int]] = None
            self._last_pipe_prog_t: float = 0.0

            self.setWindowTitle(
                f"SC Astro Narrowband Suite v{VERSION} — 窄带全流程 AI 工作站 (ZWO ASI294MM Pro Flagship)"
            )
            self.setMinimumWidth(730)

            central = QWidget()
            central.setObjectName("RootWidget")
            self.setCentralWidget(central)
            root = QVBoxLayout(central)
            root.setContentsMargins(14, 12, 14, 12)
            root.setSpacing(10)

            # Top Title Banner
            hdr = QHBoxLayout()
            t_col = QVBoxLayout()
            t_col.setSpacing(2)
            t_lbl = QLabel("🚀 SC Astro Narrowband Suite — 窄带深空 AI 旗舰工作站")
            t_lbl.setObjectName("TitleBanner")
            sub_lbl = QLabel(
                "BlurXTerminator  •  StarXTerminator  •  NoiseXTerminator  •  1-Click Narrowband Pipeline (Siril 1.4.6)"
            )
            sub_lbl.setObjectName("SubtitleBanner")
            t_col.addWidget(t_lbl)
            t_col.addWidget(sub_lbl)
            hdr.addLayout(t_col, 1)

            self.theme_btn = QPushButton("🌙 暗黑" if self._dark_theme else "☀️ 明亮")
            self.theme_btn.setFixedWidth(84)
            self.theme_btn.clicked.connect(self._toggle_theme)
            hdr.addWidget(self.theme_btn)
            root.addLayout(hdr)

            # Shared Sensor Telemetry Card
            self.telemetry = TelemetryCardWidget()
            self.telemetry.reload_requested.connect(self._reload_from_siril)
            root.addWidget(self.telemetry)

            # 4-Tab Flagship Workspace
            self.tabs = QTabWidget()

            # Tab 1: BlurXTerminator
            self.tab_bxt = QWidget()
            t1_lay = QVBoxLayout(self.tab_bxt)
            t1_lay.setContentsMargins(10, 10, 10, 10)
            self.bxt_panel = BlurXConfigPanel()
            self.bxt_panel.auto_preset_btn.clicked.connect(
                lambda: self._auto_match_single(self.bxt_panel)
            )
            t1_lay.addWidget(self.bxt_panel)
            t1_lay.addStretch(1)
            self.tabs.addTab(self.tab_bxt, "✦ 1. BlurXTerminator (反卷积)")

            # Tab 2: StarXTerminator
            self.tab_sxt = QWidget()
            t2_lay = QVBoxLayout(self.tab_sxt)
            t2_lay.setContentsMargins(10, 10, 10, 10)
            self.sxt_panel = StarXConfigPanel()
            self.sxt_panel.auto_preset_btn.clicked.connect(
                lambda: self._auto_match_single(self.sxt_panel)
            )
            t2_lay.addWidget(self.sxt_panel)
            t2_lay.addStretch(1)
            self.tabs.addTab(self.tab_sxt, "★ 2. StarXTerminator (无损去星)")

            # Tab 3: NoiseXTerminator
            self.tab_nxt = QWidget()
            t3_lay = QVBoxLayout(self.tab_nxt)
            t3_lay.setContentsMargins(10, 10, 10, 10)
            self.nxt_panel = NoiseXConfigPanel()
            self.nxt_panel.auto_preset_btn.clicked.connect(
                lambda: self._auto_match_single(self.nxt_panel)
            )
            t3_lay.addWidget(self.nxt_panel)
            t3_lay.addStretch(1)
            self.tabs.addTab(self.tab_nxt, "◈ 3. NoiseXTerminator (窄带降噪)")

            # Tab 4: 1-Click Narrowband Pipeline (BXT -> SXT -> NXT)
            self.tab_pipe = QWidget()
            t4_lay = QVBoxLayout(self.tab_pipe)
            t4_lay.setContentsMargins(10, 10, 10, 10)
            t4_lay.setSpacing(10)

            wf_box = QGroupBox("🎯 一键窄带流水线方案 (1-Click Narrowband Workflow Templates)")
            wf_lay = QHBoxLayout(wf_box)
            wf_lay.addWidget(QLabel("流水线模板 / Workflow:"))
            self.wf_combo = QComboBox()
            for title in SUITE_WORKFLOW_PRESETS:
                self.wf_combo.addItem(title)
            self.wf_auto_btn = QPushButton("✨ 智能匹配当前 FITS (Auto Match)")
            wf_lay.addWidget(self.wf_combo, 1)
            wf_lay.addWidget(self.wf_auto_btn)
            t4_lay.addWidget(wf_box)

            stages_box = QGroupBox(
                "⛓️ 流水线阶段开关与实时参数总览 (BXT → SXT → NXT, 自动建立中间撤销点 & 保存反卷积星点层)"
            )
            st_lay = QVBoxLayout(stages_box)
            st_lay.setSpacing(8)

            # Stage 1 Card
            self.chk_pipe_bxt = QCheckBox(
                "Step 1: BlurXTerminator — 窄带全场 Moffat PSF 反卷积、边缘彗差圆化与 OIII/Ha 星晕收紧"
            )
            self.chk_pipe_bxt.setChecked(True)
            self.chk_pipe_bxt.setStyleSheet("font-weight: 700;")
            self.lbl_pipe_bxt_sum = QLabel("")
            self.lbl_pipe_bxt_sum.setObjectName("TelemetryVal")
            self.lbl_pipe_bxt_sum.setContentsMargins(24, 0, 0, 4)
            st_lay.addWidget(self.chk_pipe_bxt)
            st_lay.addWidget(self.lbl_pipe_bxt_sum)

            # Stage 2 Card
            self.chk_pipe_sxt = QCheckBox(
                "Step 2: StarXTerminator — 线性无损剥离已锐化的针尖星点，并导出独立星点层 (stars_<stem>.fit)"
            )
            self.chk_pipe_sxt.setChecked(True)
            self.chk_pipe_sxt.setStyleSheet("font-weight: 700;")
            self.lbl_pipe_sxt_sum = QLabel("")
            self.lbl_pipe_sxt_sum.setObjectName("TelemetryVal")
            self.lbl_pipe_sxt_sum.setContentsMargins(24, 0, 0, 4)
            st_lay.addWidget(self.chk_pipe_sxt)
            st_lay.addWidget(self.lbl_pipe_sxt_sum)

            # Stage 3 Card
            self.chk_pipe_nxt = QCheckBox(
                "Step 3: NoiseXTerminator — 对纯净无星星云执行 IMX492 传感器物理感知降噪与极弱外壳保护"
            )
            self.chk_pipe_nxt.setChecked(True)
            self.chk_pipe_nxt.setStyleSheet("font-weight: 700;")
            self.lbl_pipe_nxt_sum = QLabel("")
            self.lbl_pipe_nxt_sum.setObjectName("TelemetryVal")
            self.lbl_pipe_nxt_sum.setContentsMargins(24, 0, 0, 4)
            st_lay.addWidget(self.chk_pipe_nxt)
            st_lay.addWidget(self.lbl_pipe_nxt_sum)

            tip_frame = QFrame()
            tip_lay = QVBoxLayout(tip_frame)
            tip_lay.setContentsMargins(6, 4, 6, 4)
            tip_lbl = QLabel(
                "💡 天文物理最佳实践：先执行 BXT 将椭圆/光晕星点还原为针尖点源 -> 再用 SXT 剥离并保存高质量星点层 "
                "(stars_<stem>.fit) -> 最后在无星干扰下用 NXT 深度降噪，彻底杜绝降噪涂抹星点或去星残留黑洞！\n"
                "💡 每个阶段完成后均实时刷新 Siril 主视口并自动创建独立撤销点 (Ctrl+Z 可分步回退)。"
            )
            tip_lbl.setWordWrap(True)
            tip_lbl.setObjectName("SubtitleBanner")
            tip_lay.addWidget(tip_lbl)
            st_lay.addWidget(tip_frame)

            t4_lay.addWidget(stages_box)
            t4_lay.addStretch(1)
            self.tabs.addTab(self.tab_pipe, "🚀 4. 一键窄带流水线 (1-Click Pipeline)")

            root.addWidget(self.tabs, 1)

            # Default to Tab 4 or Tab 1? Tab 4 showcases the flagship 1-Click Pipeline immediately,
            # while Tabs 1, 2, 3 are 1 click away! Let's start on Tab 1 or Tab 4—let's check action bar:
            # Our bottom action bar dynamically adapts its Apply / Preview labels to the active tab!

            # Progress Bar
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("就绪 / Suite Ready")
            root.addWidget(self.progress_bar)

            # Unified Action Bar (Adapts dynamically to active Tab 1 / 2 / 3 / 4!)
            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)

            self.btn_preview = QPushButton("🔍 预览选区 (Preview ROI)")
            self.btn_preview.setObjectName("PreviewBtn")
            self.btn_reset_preview = QPushButton("↩ 恢复原图 (Reset Preview)")
            self.btn_reset_preview.setEnabled(False)
            self.btn_cancel = QPushButton("⏹ 取消 (Cancel)")
            self.btn_cancel.setObjectName("CancelBtn")
            self.btn_cancel.setEnabled(False)
            self.btn_apply = QPushButton("🚀 应用当前模块 (Apply)")
            self.btn_apply.setObjectName("ApplyBtn")
            self.btn_apply.setMinimumWidth(220)
            self.btn_close = QPushButton("关闭 (Close)")

            btn_row.addWidget(self.btn_preview)
            btn_row.addWidget(self.btn_reset_preview)
            btn_row.addStretch(1)
            btn_row.addWidget(self.btn_cancel)
            btn_row.addWidget(self.btn_apply)
            btn_row.addWidget(self.btn_close)
            root.addLayout(btn_row)

            # Wire signals
            self.bxt_panel.params_changed.connect(self._update_pipeline_summaries)
            self.sxt_panel.params_changed.connect(self._update_pipeline_summaries)
            self.nxt_panel.params_changed.connect(self._update_pipeline_summaries)
            self.bxt_panel.chk_use_gpu.toggled.connect(self._refresh_telemetry_labels)

            self.wf_combo.currentTextChanged.connect(self._on_workflow_preset_changed)
            self.wf_auto_btn.clicked.connect(self._apply_recommended_workflow)
            self.tabs.currentChanged.connect(self._sync_action_button_labels)

            self.btn_preview.clicked.connect(self._on_preview_clicked)
            self.btn_reset_preview.clicked.connect(self._restore_original_preview)
            self.btn_cancel.clicked.connect(self._cancel_worker)
            self.btn_apply.clicked.connect(self._on_apply_clicked)
            self.btn_close.clicked.connect(self.close)

            self._apply_theme()
            self._reload_from_siril(initial=True)
            self._update_pipeline_summaries()
            self._sync_action_button_labels()

        def _apply_theme(self) -> None:
            self.setStyleSheet(mod_bxt.build_siril_stylesheet(self._dark_theme))
            self.theme_btn.setText("🌙 暗黑" if self._dark_theme else "☀️ 明亮")

        def _toggle_theme(self) -> None:
            self._dark_theme = not self._dark_theme
            self._apply_theme()

        def _refresh_telemetry_labels(self) -> None:
            self.telemetry.update_telemetry(
                self.fits_ctx,
                use_gpu=self.bxt_panel.chk_use_gpu.isChecked(),
                extra_psf_text=self.telemetry_extra,
            )

        def _auto_match_single(self, panel: Any) -> None:
            if self.fits_ctx is not None:
                chosen = panel.apply_recommended_for_context(self.fits_ctx)
                self._update_pipeline_summaries()
                self.progress_bar.setFormat(f"已匹配预设: {chosen}")

        def _on_workflow_preset_changed(self, title: str) -> None:
            wf = SUITE_WORKFLOW_PRESETS.get(title)
            if not wf:
                return
            self.chk_pipe_bxt.setChecked(bool(wf["run_bxt"]))
            self.chk_pipe_sxt.setChecked(bool(wf["run_sxt"]))
            self.chk_pipe_nxt.setChecked(bool(wf["run_nxt"]))
            self.bxt_panel.preset_combo.setCurrentText(wf["bxt_preset"])
            self.sxt_panel.preset_combo.setCurrentText(wf["sxt_preset"])
            self.nxt_panel.preset_combo.setCurrentText(wf["nxt_preset"])
            self._update_pipeline_summaries()

        def _apply_recommended_workflow(self) -> None:
            if self.fits_ctx is not None:
                rec = recommend_suite_workflow_for_context(self.fits_ctx)
                self.wf_combo.setCurrentText(rec)
                self._on_workflow_preset_changed(rec)
                self.progress_bar.setFormat(f"已匹配窄带全流程模板: {rec}")

        def _update_pipeline_summaries(self) -> None:
            self.lbl_pipe_bxt_sum.setText(f"↳ 当前 BXT 参数: {self.bxt_panel.summary_text()}")
            self.lbl_pipe_sxt_sum.setText(f"↳ 当前 SXT 参数: {self.sxt_panel.summary_text()}")
            self.lbl_pipe_nxt_sum.setText(f"↳ 当前 NXT 参数: {self.nxt_panel.summary_text()}")

        def _active_stages_for_current_tab(self) -> List[str]:
            idx = self.tabs.currentIndex()
            if idx == 0:
                return ["bxt"]
            if idx == 1:
                return ["sxt"]
            if idx == 2:
                return ["nxt"]
            stages: List[str] = []
            if self.chk_pipe_bxt.isChecked():
                stages.append("bxt")
            if self.chk_pipe_sxt.isChecked():
                stages.append("sxt")
            if self.chk_pipe_nxt.isChecked():
                stages.append("nxt")
            return stages

        def _sync_action_button_labels(self) -> None:
            idx = self.tabs.currentIndex()
            if idx == 0:
                self.btn_preview.setText("🔍 预览 BXT 选区 (Preview ROI)")
                self.btn_apply.setText("✦ 应用 BlurXTerminator 到全图")
            elif idx == 1:
                self.btn_preview.setText("🔍 预览 SXT 去星选区 (Preview ROI)")
                self.btn_apply.setText("★ 应用 StarXTerminator 到全图")
            elif idx == 2:
                self.btn_preview.setText("🔍 预览 NXT 降噪选区 (Preview ROI)")
                self.btn_apply.setText("◈ 应用 NoiseXTerminator 到全图")
            else:
                self.btn_preview.setText("🔍 预览流水线选区 (Preview Pipeline ROI)")
                self.btn_apply.setText("🚀 一键执行窄带流水线 (Run Pipeline)")

        def _reload_from_siril(self, initial: bool = False) -> None:
            if self._worker is not None and self._worker.isRunning():
                return
            if not initial and self.preview_active:
                self._restore_original_preview(silent=True)

            if not self.siril.is_image_loaded():
                self.telemetry.update_telemetry(None)
                return

            self.keywords = self.siril.get_image_keywords()
            try:
                self.header_str = self.siril.get_image_fits_header(return_as="str")
            except Exception:
                self.header_str = None
            try:
                self.filename = self.siril.get_image_filename()
            except Exception:
                self.filename = None

            pixels = self.siril.get_image_pixeldata()
            self.orig_pixels = pixels.copy()
            self.viewport_pixels = pixels.copy()
            self.preview_active = False
            self.btn_reset_preview.setEnabled(False)
            self.cached_siril_stars = None

            self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
            default_stars_fp, _ = mod_sxt.compute_siril_stars_filepath(self.siril, self.filename)
            self.sxt_panel.set_default_stars_path_hint(default_stars_fp)
            self.telemetry_extra = f"Stars → {Path(default_stars_fp).name}"

            if initial:
                self._apply_recommended_workflow()
            self._refresh_telemetry_labels()
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("图像已就绪 / FITS Image Ready")

        def _fetch_siril_stars_if_needed(self, bxt_params: "BlurXParams") -> Optional[list]:
            if not bxt_params.auto_psf:
                return None
            if self.cached_siril_stars is None:
                try:
                    self.cached_siril_stars = self.siril.get_image_stars()
                except Exception:
                    self.cached_siril_stars = None
            return self.cached_siril_stars

        def _set_busy_ui(self, busy: bool) -> None:
            self.btn_apply.setEnabled(not busy)
            self.btn_preview.setEnabled(not busy)
            self.btn_reset_preview.setEnabled((not busy) and self.preview_active)
            self.btn_cancel.setEnabled(busy)
            self.telemetry.reload_btn.setEnabled(not busy)
            self.tabs.setEnabled(not busy)

        def _on_preview_clicked(self) -> None:
            if self.orig_pixels is None or not self.siril.is_image_loaded():
                QMessageBox.warning(self, "未加载图像", "请先在 Siril 中打开一幅 FITS 图像。")
                return

            stages = self._active_stages_for_current_tab()
            if not stages:
                QMessageBox.warning(self, "未勾选阶段", "请在流水线中至少勾选一个处理阶段 (BXT / SXT / NXT)。")
                return

            ref_view = self.viewport_pixels if self.viewport_pixels is not None else self.orig_pixels
            x0, y0, w, h, raw_sel = mod_bxt.resolve_siril_roi_coords(self.siril, ref_view)
            pad = 80 if "sxt" in stages else 64
            padded_crop, trim_box = mod_bxt.extract_padded_roi(self.orig_pixels, x0, y0, w, h, pad=pad)

            bxt_p = self.bxt_panel.get_params()
            if "bxt" in stages and bxt_p.auto_psf:
                stars = self._fetch_siril_stars_if_needed(bxt_p)
                if stars:
                    fwhms = [
                        0.5 * (float(st.fwhmx) + float(st.fwhmy))
                        for st in stars
                        if not getattr(st, "has_saturated", False) and getattr(st, "fwhmx", 0) > 0.5
                    ]
                    if fwhms:
                        bxt_p = replace(bxt_p, manual_psf_fwhm=float(np.clip(np.median(fwhms), 1.0, 10.0)))

            self._exec_kind = "roi"
            self._roi_paste_box = (x0, y0, w, h)
            self._roi_trim_box = trim_box
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            tag = " → ".join(st.upper() for st in stages)
            self.progress_bar.setFormat(f"正在预览选区 [{tag}] ({raw_sel[2]}×{raw_sel[3]})...")

            self._worker = SuiteTaskWorker(
                stages=stages,
                image=padded_crop,
                fits_ctx=self.fits_ctx,
                bxt_params=bxt_p,
                sxt_params=self.sxt_panel.get_params(),
                nxt_params=self.nxt_panel.get_params(),
                siril_stars=None,
                is_roi=True,
                parent=self,
            )
            self._worker.progress.connect(self._on_worker_progress)
            self._worker.finished_ok.connect(self._on_worker_finished)
            self._worker.cancelled.connect(self._on_worker_cancelled)
            self._worker.failed.connect(self._on_worker_failed)
            self._worker.start()

        def _restore_original_preview(self, silent: bool = False) -> None:
            if self.orig_pixels is None or not self.preview_active:
                return
            try:
                with self.siril.image_lock():
                    self.siril.set_image_pixeldata(self.orig_pixels)
                self.viewport_pixels = self.orig_pixels.copy()
                self.preview_active = False
                self.btn_reset_preview.setEnabled(False)
                if not silent:
                    self.progress_bar.setValue(0)
                    self.progress_bar.setFormat("已恢复原图 / Original Image Restored")
                    self.siril.log("[SC Astro Suite] 已恢复预览前原图。", s.LogColor.BLUE)
            except Exception as exc:
                if not silent:
                    QMessageBox.warning(self, "恢复原图失败", f"无法写回 Siril:\n{exc}")

        def _on_apply_clicked(self) -> None:
            if self.orig_pixels is None or not self.siril.is_image_loaded():
                QMessageBox.warning(self, "未加载图像", "请先在 Siril 中打开一幅 FITS 图像。")
                return

            stages = self._active_stages_for_current_tab()
            if not stages:
                QMessageBox.warning(self, "未勾选阶段", "请至少勾选一个流水线阶段 (BXT / SXT / NXT)。")
                return

            # Restore untouched original image before committing first Undo state!
            if self.preview_active:
                self._restore_original_preview(silent=True)

            self._exec_kind = "pipeline_step"
            self._pipeline_queue = list(stages)
            self._pipeline_total = len(stages)
            self._pipeline_step_idx = 0
            self._pipeline_t0 = time.perf_counter()
            self._set_busy_ui(True)
            self._launch_next_pipeline_stage()

        def _launch_next_pipeline_stage(self) -> None:
            if not self._pipeline_queue or self.orig_pixels is None:
                total_dt = time.perf_counter() - self._pipeline_t0
                self._set_busy_ui(False)
                self.progress_bar.setValue(100)
                self.progress_bar.setFormat(
                    f"✅ 窄带处理全部完成 ({total_dt:.2f}s) — 各阶段均支持 Ctrl+Z 撤销"
                )
                try:
                    self.siril.reset_progress()
                except Exception:
                    pass
                return

            st = self._pipeline_queue.pop(0)
            self._current_stage = st
            bxt_p = self.bxt_panel.get_params()
            stars = self._fetch_siril_stars_if_needed(bxt_p) if st == "bxt" else None

            self._worker = SuiteTaskWorker(
                stages=[st],
                image=self.orig_pixels.copy(),
                fits_ctx=self.fits_ctx,
                bxt_params=bxt_p,
                sxt_params=self.sxt_panel.get_params(),
                nxt_params=self.nxt_panel.get_params(),
                siril_stars=stars,
                is_roi=False,
                stage_index_offset=self._pipeline_step_idx,
                total_pipeline_stages=self._pipeline_total,
                parent=self,
            )
            self._worker.progress.connect(self._on_worker_progress)
            self._worker.finished_ok.connect(self._on_worker_finished)
            self._worker.cancelled.connect(self._on_worker_cancelled)
            self._worker.failed.connect(self._on_worker_failed)
            self._worker.start()

        def _cancel_worker(self) -> None:
            self._pipeline_queue.clear()
            if self._worker is not None and self._worker.isRunning():
                self._worker.request_cancel()
                self.btn_cancel.setEnabled(False)
                self.progress_bar.setFormat("正在安全中止... / Cancelling...")

        def _on_worker_progress(self, msg: str, frac: float) -> None:
            pct = int(round(np.clip(frac, 0.0, 1.0) * 100))
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"{pct}% — {msg}")
            now = time.perf_counter()
            if now - self._last_pipe_prog_t >= 0.04 or pct in (0, 100):
                self._last_pipe_prog_t = now
                try:
                    self.siril.update_progress(msg, float(np.clip(frac, 0.0, 1.0)))
                except Exception:
                    pass

        def _on_worker_finished(
            self, result: Any, stars_data: Any, info: dict, elapsed: float
        ) -> None:
            if self._exec_kind == "roi":
                try:
                    self.siril.reset_progress()
                except Exception:
                    pass
                try:
                    if self._roi_paste_box and self._roi_trim_box and self.orig_pixels is not None:
                        x0, y0, w, h = self._roi_paste_box
                        ix0, iy0, ix1, iy1 = self._roi_trim_box
                        roi_res = result[..., iy0:iy1, ix0:ix1]
                        preview_buf = self.orig_pixels.copy()
                        preview_buf[..., y0 : y0 + h, x0 : x0 + w] = roi_res
                        with self.siril.image_lock():
                            self.siril.set_image_pixeldata(preview_buf)
                        self.viewport_pixels = preview_buf
                        self.preview_active = True
                        self.progress_bar.setValue(100)
                        self.progress_bar.setFormat(
                            f"选区预览已更新 ({w}×{h}, {elapsed:.2f}s) — 点击 [恢复原图] 闪烁对比"
                        )
                except Exception as exc:
                    QMessageBox.critical(self, "选区预览写入失败", str(exc))
                finally:
                    self._set_busy_ui(False)
                return

            # Full-image stage commit (with intermediate Siril Undo state!)
            st = self._current_stage
            undo_map = {
                "bxt": UNDO_BXT_SUITE if self._pipeline_total > 1 else mod_bxt.UNDO_LABEL,
                "sxt": UNDO_SXT_SUITE if self._pipeline_total > 1 else mod_sxt.UNDO_LABEL,
                "nxt": UNDO_NXT_SUITE if self._pipeline_total > 1 else mod_nxt.UNDO_LABEL,
            }
            undo_title = undo_map.get(st, "SC Astro Suite NB")

            try:
                with self.siril.image_lock():
                    self.siril.undo_save_state(undo_title)
                    self.siril.set_image_pixeldata(result)

                if st == "sxt":
                    sxt_p = self.sxt_panel.get_params()
                    if sxt_p.generate_stars and stars_data is not None:
                        stars_fp, _ = mod_sxt.compute_siril_stars_filepath(
                            self.siril,
                            image_filename=self.filename,
                            custom_path=self.sxt_panel.custom_stars_path(),
                        )
                        saved_fp = mod_sxt.save_siril_star_layer(
                            self.siril,
                            stars_data,
                            header_str=self.header_str,
                            stars_filepath=stars_fp,
                            unscreen_stars=sxt_p.unscreen_stars,
                        )
                        self.telemetry_extra = f"Stars Saved: {Path(saved_fp).name}"

                self.orig_pixels = result.copy()
                self.viewport_pixels = result.copy()
                self.preview_active = False
                self.cached_siril_stars = None
                self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
                if st == "bxt" and "median_fwhm" in info:
                    self.telemetry_extra = f"BXT FWHM {float(info['median_fwhm']):.2f}px"
                self._refresh_telemetry_labels()

                self.siril.log(
                    f"[SC Astro Suite] 阶段 [{st.upper()}] 已完成 ({elapsed:.2f}s) | Undo: {undo_title}",
                    s.LogColor.GREEN,
                )
            except Exception as exc:
                self._pipeline_queue.clear()
                self._set_busy_ui(False)
                try:
                    self.siril.reset_progress()
                except Exception:
                    pass
                QMessageBox.critical(self, "写入 Siril 失败", f"阶段 [{st.upper()}] 写回失败:\n{exc}")
                return

            self._pipeline_step_idx += 1
            self._launch_next_pipeline_stage()

        def _on_worker_cancelled(self) -> None:
            self._pipeline_queue.clear()
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            self._set_busy_ui(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("⏹ 已取消处理 / Cancelled")
            self.siril.log("[SC Astro Suite] 用户已取消流水线。", s.LogColor.SALMON)

        def _on_worker_failed(self, err_msg: str, tb_str: str) -> None:
            self._pipeline_queue.clear()
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            self._set_busy_ui(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("❌ 处理出错 / Error")
            self.siril.log(f"[SC Astro Suite] Error: {err_msg}", s.LogColor.RED)
            QMessageBox.critical(
                self,
                "SC Astro Narrowband Suite 错误",
                f"阶段执行出错:\n{err_msg}\n\n详细信息:\n{tb_str[-800:]}",
            )

        def closeEvent(self, event: Any) -> None:  # noqa: N802
            self._pipeline_queue.clear()
            if self._worker is not None and self._worker.isRunning():
                self._worker.request_cancel()
                self._worker.wait(3000)
            if self.preview_active and self.orig_pixels is not None:
                self._restore_original_preview(silent=True)
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            super().closeEvent(event)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("SC Astro Narrowband Suite")

    if not siril.is_image_loaded():
        siril.log(
            "[SC Astro Suite] 请先在 Siril 中打开一幅 FITS 图像后再启动工作站 (No image loaded).",
            s.LogColor.SALMON,
        )
        msg = QMessageBox()
        msg.setStyleSheet(mod_bxt.build_siril_stylesheet(mod_bxt.detect_siril_dark_theme(siril)))
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle("未加载图像 / No Image Loaded")
        msg.setText(
            "当前 Siril 中未加载任何图像。\n"
            "请先在 Siril 中打开一幅单帧 FITS 图像（如 ASI294MM Pro 窄带线性堆栈 .fit），然后再启动 SC Astro 窄带工作站。\n\n"
            "Please open a FITS image in Siril before launching SC Astro Narrowband Suite."
        )
        msg.exec()
        return 0

    win = SuiteMainWindow(siril)
    win.show()
    return int(app.exec())


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    has_pipe = bool(os.getenv("MY_PIPE") or os.getenv("MY_SOCKET"))

    if args.gui and not has_pipe:
        return launch_siril_gui(None, standalone_fits_path=args.input, lang=args.lang)

    if (args.input or args.output or args.batch_dir) or not has_pipe:
        if not args.input and not args.output and not args.batch_dir:
            parser.print_help()
            print(
                "\n[提示 / Tip] 在 Siril 1.4 菜单 [脚本 -> SC_Astro_Studio] 中点击即可启动 SC Astro Studio 旗舰界面；\n"
                "桌面独立启动 GUI: python SC_Astro_Studio.py --gui [--input <in.fit>]\n"
                "单文件命令行处理: python SC_Astro_Studio.py --input <in.fit> --output <out.fit>\n"
                "按文件后缀批量处理: python SC_Astro_Studio.py --batch-dir <dir> [--output-dir <out_dir>] [--by-suffix | --uniform]"
            )
            return 0
        return run_standalone_cli(args)

    if s is None:
        print("Error: sirilpy module is unavailable.", file=sys.stderr)
        return 1

    siril = s.SirilInterface()
    try:
        siril.connect()
    except Exception as exc:
        print(f"Error connecting to Siril pipe: {exc}", file=sys.stderr)
        return 1

    try:
        _is_headless_fn = getattr(siril, "is_headless", None)
        _is_cli_fn = getattr(siril, "is_cli", None)
        is_headless_run = (
            (bool(_is_headless_fn()) if callable(_is_headless_fn) else False)
            or ((bool(_is_cli_fn()) if callable(_is_cli_fn) else False) and not args.gui)
            or (has_cli_action_flags(args) and not args.gui)
        )
        if is_headless_run:
            return run_siril_headless(siril, args)
        return launch_siril_gui(siril, lang=args.lang)
    finally:
        try:
            siril.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
