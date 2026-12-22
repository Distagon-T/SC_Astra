#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""
SC_Astra Studio (English Edition) — Deep-Sky Narrowband & Broadband LRGB AI Workstation for Siril 1.4
=====================================================================================================
One-click English-language entry point for Siril 1.4 (Scripts -> SC_Astra_Studio_EN) and standalone CLI:
  - BlurXTerminator (Spatially-varying elliptical Moffat PSF deconvolution & RGB chromatic star align)
  - StarXTerminator (ESA Gaia-supervised non-negative star & OIII halo separation)
  - NoiseXTerminator (Sony IMX492 sensor-physics & Drizzle correlated noise suppression)
  - 1-Click Pipeline & Suffix-Routed Multi-File Batch Processor
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

sys.dont_write_bytecode = True

_THIS_FILE = Path(__file__).resolve()
_PLUGINS_DIR = _THIS_FILE.parent
_REPO_ROOT = _PLUGINS_DIR.parent
_ADDON_ROOT = (
    Path(r"E:\myAstraAddon")
    if (sys.platform == "win32" and Path(r"E:\myAstraAddon").exists())
    else _REPO_ROOT
)
_PACKAGES_DIR = _ADDON_ROOT / ".py312_packages"

for _p in (_PLUGINS_DIR, _PACKAGES_DIR, _ADDON_ROOT, _REPO_ROOT):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.insert(0, _ps)

os.environ["SC_ASTRA_LANG"] = "en"

import RC_Astro_Narrowband_Suite as _suite


def main(argv: Optional[List[str]] = None) -> int:
    os.environ["SC_ASTRA_LANG"] = "en"
    args_list = list(sys.argv[1:] if argv is None else argv)
    if "--lang" not in args_list:
        args_list = ["--lang", "en"] + args_list
    return _suite.main(args_list)


if __name__ == "__main__":
    raise SystemExit(main())
