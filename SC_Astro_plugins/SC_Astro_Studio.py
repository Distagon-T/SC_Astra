#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
SC Astro Studio — Unified Deep-Sky AI Workstation for Siril 1.4
===============================================================
Single consolidated Siril 1.4 entry point combining all SC Astro tools:
  - BlurX   : Spatially-varying elliptical Moffat PSF deconvolution & RGB star alignment
  - StarX   : Linear FieldNet star separation & live star-reduction recomposition
  - NoiseX  : Dedicated NarrowbandNet (Ha/OIII/SII) & RGB luma-chroma denoising
  - Pipeline: 1-Click linear workflow (BlurX -> StarX -> NoiseX -> Star Recomposition)
  - Batch   : Trailing-suffix (*_Ha/*_OIII/*_SII/*_L/*_R/*_G/*_B) multi-file processor

Supports Windows (NVIDIA CUDA / DirectML / CPU) and macOS Apple Silicon
(M1 / M2 / M3 / M4 Metal MPS & CoreML Neural Engine), with live EN / 中文 UI switching.

Usage:
  1. Siril 1.4 GUI: Scripts -> SC_Astro_Studio
  2. Siril 1.4 pyscript CLI:
       pyscript SC_Astro_Studio.py --apply --steps sxt,nxt --recombine --shrink-strength 0.75
       pyscript SC_Astro_Studio.py --tool noisex --apply --denoise 0.90 --detail 0.23
  3. Standalone Desktop GUI / Batch CLI:
       python SC_Astro_Studio.py --gui [--input image.fit] [--lang en|zh]
       python SC_Astro_Studio.py --batch-dir <folder> --steps sxt,nxt
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Prevent writing __pycache__ clutter inside Siril plugin directories
sys.dont_write_bytecode = True

# Enable graceful CPU fallback for any unsupported PyTorch MPS op on macOS Apple Silicon
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_THIS_FILE = Path(__file__).resolve()
_PLUGINS_DIR = _THIS_FILE.parent
_REPO_ROOT = _PLUGINS_DIR.parent
_ADDON_ROOT = (
    Path(r"E:\myAstraAddon")
    if (sys.platform == "win32" and Path(r"E:\myAstraAddon").exists())
    else _REPO_ROOT
)
_PACKAGES_DIR = _ADDON_ROOT / ".py312_packages"

# Keep Windows temporary & astropy cache files inside the workspace temp folder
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

for _p in (_PACKAGES_DIR, _ADDON_ROOT, _REPO_ROOT):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.insert(0, _ps)

# Cross-platform Siril `.python_module` discovery (Windows / macOS Apple Silicon / Linux)
for _siril_pymod in (
    Path(os.environ.get("LOCALAPPDATA", "")) / "siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "org.siril.Siril" / "siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "org.free-astro.Siril" / "siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "org.siril.Siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "siril" / ".python_module",
    Path.home() / ".local" / "share" / "siril" / ".python_module",
):
    if _siril_pymod.is_dir() and str(_siril_pymod) not in sys.path:
        sys.path.append(str(_siril_pymod))


def _ensure_runtime_dependencies() -> None:
    """Auto-install missing runtime packages inside Siril 1.4's managed Python venv."""
    required: List[Tuple[str, str]] = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("astropy", "astropy"),
        ("PyQt6", "PyQt6"),
    ]
    missing_core: List[str] = [
        pip_name for mod_name, pip_name in required if importlib.util.find_spec(mod_name) is None
    ]

    has_torch = importlib.util.find_spec("torch") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    missing_ai: List[str] = []
    if not has_torch and not has_ort:
        if sys.platform == "darwin":
            # Native macOS PyPI wheels provide Apple Silicon Metal MPS (torch) & CoreML (onnxruntime)
            missing_ai = ["torch", "onnxruntime"]
        else:
            missing_ai = ["onnxruntime"]

    if not missing_core and not missing_ai:
        return

    try:
        import sirilpy as _sirilpy  # type: ignore
    except Exception:
        _sirilpy = None

    if _sirilpy is not None and hasattr(_sirilpy, "ensure_installed"):
        if missing_core:
            print(
                f"[SC Astro] 首次运行：正在为 Siril Python 环境自动安装核心依赖 "
                f"(Auto-installing core packages): {', '.join(missing_core)} ...",
                flush=True,
            )
            _sirilpy.ensure_installed(missing_core)

        if missing_ai:
            installed_any_ai = False
            for ai_pkg in missing_ai:
                try:
                    print(
                        f"[SC Astro] 正在自动安装 AI 加速引擎 (Auto-installing AI backend): {ai_pkg} ...",
                        flush=True,
                    )
                    _sirilpy.ensure_installed([ai_pkg])
                    installed_any_ai = True
                except Exception as exc:
                    print(
                        f"[SC Astro] [WARN] Optional AI backend '{ai_pkg}' install skipped: {exc}",
                        flush=True,
                    )
            if not installed_any_ai:
                print(
                    "[SC Astro] [WARN] Neither torch nor onnxruntime could be installed automatically; "
                    "falling back to analytical mode until one is installed.",
                    flush=True,
                )

        importlib.invalidate_caches()
        return

    all_missing = missing_core + missing_ai
    pkg_str = " ".join(all_missing)
    raise ModuleNotFoundError(
        f"SC Astro is missing required Python package(s): {', '.join(all_missing)}.\n"
        f"Install them into this Python interpreter with:\n"
        f"  \"{sys.executable}\" -m pip install {pkg_str}"
    )


def _preload_torch_before_pyqt() -> None:
    """IMPORTANT (Windows DLL Load Order): Import torch BEFORE PyQt6."""
    try:
        import torch  # noqa: F401
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_runtime_dependencies()
    _preload_torch_before_pyqt()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # Optional `--tool blurx|starx|noisex|suite` dispatcher for single-tool CLI scripts
    tool = "suite"
    forwarded: List[str] = []
    i = 0
    while i < len(raw_args):
        tok = raw_args[i]
        if tok == "--tool" and i + 1 < len(raw_args):
            tool = raw_args[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--tool="):
            tool = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        forwarded.append(tok)
        i += 1

    if tool in ("bxt", "blurx", "blurxterminator"):
        from sc_astro_siril.plugins import sc_blurx as target_mod
    elif tool in ("sxt", "starx", "starxterminator"):
        from sc_astro_siril.plugins import sc_starx as target_mod
    elif tool in ("nxt", "noisex", "noisexterminator"):
        from sc_astro_siril.plugins import sc_noisex as target_mod
    else:
        from sc_astro_siril.plugins import sc_suite as target_mod

    return int(target_mod.main(forwarded))


if __name__ == "__main__":
    raise SystemExit(main())
