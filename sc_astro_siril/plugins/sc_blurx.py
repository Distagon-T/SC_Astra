#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
SC BlurXTerminator — Narrowband PSF-Aware AI Deconvolution for Siril 1.4.6
==========================================================================
Optimized for ZWO ASI294MM Pro (Sony IMX492) & Narrowband (Ha / OIII / SII / SHO / HOO).

Execution Modes:
  1. Siril 1.4.6 Interactive PyQt6 GUI (Scripts Menu -> SC_Astro_Studio)
  2. Siril 1.4.6 Headless / pyscript CLI:
       pyscript SC_Astro_Studio.py --tool blurx --apply --sharpen-stars 0.32 --sharpen-nonstellar 0.85
  3. Standalone FITS Batch CLI (when MY_PIPE is not set or --input/--output given):
       python SC_Astro_Studio.py --tool blurx --input in.fit --output out.fit --preset ha
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

# Redirect temporary/cache directories off C: onto E:\myAstraAddon\.tmp on Windows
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

# Cross-platform Siril `.python_module` discovery (Windows / macOS Apple Silicon / Linux)
for _siril_pymod in (
    Path(os.environ.get("LOCALAPPDATA", "")) / "siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "org.siril.Siril" / ".python_module",
    Path.home() / "Library" / "Application Support" / "siril" / ".python_module",
    Path.home() / ".local" / "share" / "siril" / ".python_module",
):
    if _siril_pymod.is_dir() and str(_siril_pymod) not in sys.path:
        sys.path.append(str(_siril_pymod))

# IMPORTANT (Windows DLL Load Order): Import torch BEFORE PyQt6 to avoid
# Qt6 / CUDA / OpenMP DLL initialization conflicts on Windows.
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
        get_device_info,
        get_models_dir,
        run_blurx,
    )
    _SC_IMPORT_ERROR: Optional[Exception] = None
except Exception as _exc:
    FITSContext = Any  # type: ignore
    BlurXParams = None  # type: ignore
    analyze_fits_context = None  # type: ignore
    get_device_info = None  # type: ignore
    get_models_dir = None  # type: ignore
    run_blurx = None  # type: ignore
    _SC_IMPORT_ERROR = _exc

VERSION = "1.0.0"
UNDO_LABEL = "SC BlurXTerminator NB"  # <= 70 bytes required by sirilpy

# ---------------------------------------------------------------------------
# Narrowband (Ha/OIII/SII) & Broadband (L/R/G/B/RGB) Presets for ZWO ASI294MM Pro
# ---------------------------------------------------------------------------
BLURX_PRESETS: Dict[str, Dict[str, Any]] = {
    "通用均衡默认 (Universal Balanced — 窄带/宽带通用)": {
        "aliases": ("universal", "default", "balanced", "general"),
        "correct_only": False,
        "sharpen_stars": 0.22,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 3.1,
        "sharpen_nonstellar": 0.65,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)": {
        "aliases": ("ha", "ha_crisp", "pillars"),
        "correct_only": False,
        "sharpen_stars": 0.32,
        "adjust_halos": -0.05,
        "auto_psf": True,
        "manual_psf_fwhm": 3.0,
        "sharpen_nonstellar": 0.90,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)": {
        "aliases": ("oiii", "oiii_halo", "halo"),
        "correct_only": False,
        "sharpen_stars": 0.45,
        "adjust_halos": -0.35,
        "auto_psf": True,
        "manual_psf_fwhm": 3.4,
        "sharpen_nonstellar": 0.65,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)": {
        "aliases": ("sii", "sii_safe", "low_snr"),
        "correct_only": False,
        "sharpen_stars": 0.20,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 3.3,
        "sharpen_nonstellar": 0.55,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "宽带 L 明度主力精修 (Luminance High-Detail)": {
        "aliases": ("l", "lum", "luminance"),
        "correct_only": False,
        "sharpen_stars": 0.25,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 2.9,
        "sharpen_nonstellar": 0.75,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "宽带 R 红通道单帧堆栈 (Red 650nm Balanced)": {
        "aliases": ("r", "red"),
        "correct_only": False,
        "sharpen_stars": 0.20,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 3.0,
        "sharpen_nonstellar": 0.65,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "宽带 G 绿通道星径基准 (Green 530nm Reference)": {
        "aliases": ("g", "green"),
        "correct_only": False,
        "sharpen_stars": 0.20,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 2.8,
        "sharpen_nonstellar": 0.60,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "宽带 B 蓝通道缩星消蓝边 (Blue 450nm Fringe Control)": {
        "aliases": ("b", "blue"),
        "correct_only": False,
        "sharpen_stars": 0.28,
        "adjust_halos": -0.10,
        "auto_psf": True,
        "manual_psf_fwhm": 3.4,
        "sharpen_nonstellar": 0.45,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)": {
        "aliases": ("rgb", "rgb_galaxy", "galaxy"),
        "correct_only": False,
        "sharpen_stars": 0.20,
        "adjust_halos": -0.05,
        "auto_psf": True,
        "manual_psf_fwhm": 3.0,
        "sharpen_nonstellar": 0.68,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "宽带 RGB 合成图 — 反射/暗分子云 (RGB Reflection / IFN)": {
        "aliases": ("reflection", "ifn", "rgb_nebula"),
        "correct_only": False,
        "sharpen_stars": 0.18,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 3.1,
        "sharpen_nonstellar": 0.48,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "仅修正像差/彗差/LRGB彩通消色边 (Correct Only)": {
        "aliases": ("correct_only", "correct", "coma", "lrgb_color"),
        "correct_only": True,
        "sharpen_stars": 0.00,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 3.2,
        "sharpen_nonstellar": 0.00,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
    "默认窄带均衡 (Default Narrowband Balanced)": {
        "aliases": ("nb_balanced", "sho", "hoo"),
        "correct_only": False,
        "sharpen_stars": 0.25,
        "adjust_halos": 0.00,
        "auto_psf": True,
        "manual_psf_fwhm": 3.2,
        "sharpen_nonstellar": 0.75,
        "dark_ringing_guard": True,
        "rgb_align_psf": True,
    },
}

# Reference parameter matrix displayed directly inside the operating UI
CHANNEL_REFERENCE_GUIDE = [
    ("Universal", "通用均衡默认", "0.22", " 0.00", "0.65", "单图通用安全基线 (窄/宽带皆宜)", "通用均衡默认 (Universal Balanced — 窄带/宽带通用)"),
    ("Ha", "Ha (656nm)", "0.32", "-0.05", "0.90", "高信噪强拉尘埃柱+暗环保护", "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)"),
    ("OIII", "OIII (501nm)", "0.45", "-0.35", "0.65", "强缩肥星+压干涉滤镜反射晕", "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)"),
    ("SII", "SII (672nm)", "0.20", " 0.00", "0.55", "低QE弱信噪保护防底噪蠕虫", "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)"),
    ("L", "L 明度宽带", "0.25", " 0.00", "0.75", "LRGB 空间分辨率主力细节层", "宽带 L 明度主力精修 (Luminance High-Detail)"),
    ("R", "R 红 (640nm)", "0.20", " 0.00", "0.65", "视宁度稳，拉出星系暗红尘埃", "宽带 R 红通道单帧堆栈 (Red 650nm Balanced)"),
    ("G", "G 绿 (532nm)", "0.20", " 0.00", "0.60", "望远镜消色差星径基准通道", "宽带 G 绿通道星径基准 (Green 530nm Reference)"),
    ("B", "B 蓝 (450nm)", "0.28", "-0.10", "0.45", "多收星径消蓝边+压光害底噪", "宽带 B 蓝通道缩星消蓝边 (Blue 450nm Fringe Control)"),
    ("RGB", "RGB 合成星系", "0.20", "-0.05", "0.68", "三通道星径对齐消色边+保星色", "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)"),
    ("RGB", "RGB 反射/暗云", "0.18", " 0.00", "0.48", "平滑散射尘埃防颗粒感+护星色", "宽带 RGB 合成图 — 反射/暗分子云 (RGB Reflection / IFN)"),
    ("RGB", "LRGB 彩通修圆", "仅修圆", " 0.00", "0.00", "Correct Only 消色边且零色噪", "仅修正像差/彗差/LRGB彩通消色边 (Correct Only)"),
]

CUSTOM_PRESET_LABEL = "自定义参数 (Custom Parameters)"


def _require_sc_backend() -> None:
    if _SC_IMPORT_ERROR is not None or BlurXParams is None or run_blurx is None:
        raise RuntimeError(
            f"无法加载 sc_astro_siril 核心包 (Failed to import sc_astro_siril): {_SC_IMPORT_ERROR}"
        )


def resolve_blurx_preset(name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    key = name.strip().lower()
    for title, cfg in BLURX_PRESETS.items():
        if key == title.lower() or key in cfg.get("aliases", ()):
            return title, cfg
    return None


def recommend_blurx_preset_for_context(ctx: Any) -> str:
    band = str(getattr(ctx, "channel_band", getattr(ctx, "filter_name", "Broadband"))).upper()
    flt = str(getattr(ctx, "filter_name", "Broadband")).upper()
    key = band if band != "BROADBAND" else flt
    if key == "HA":
        return "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)"
    if key == "OIII":
        return "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)"
    if key == "SII":
        return "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)"
    if key == "L":
        return "宽带 L 明度主力精修 (Luminance High-Detail)"
    if key == "R":
        return "宽带 R 红通道单帧堆栈 (Red 650nm Balanced)"
    if key == "G":
        return "宽带 G 绿通道星径基准 (Green 530nm Reference)"
    if key == "B":
        return "宽带 B 蓝通道缩星消蓝边 (Blue 450nm Fringe Control)"
    if key == "RGB":
        return "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)"
    return "通用均衡默认 (Universal Balanced — 窄带/宽带通用)"


# ---------------------------------------------------------------------------
# Shared Astro Stylesheet & Formatting Utilities (Dark #1b1e24 & Light Themes)
# ---------------------------------------------------------------------------
def build_siril_stylesheet(dark: bool = True) -> str:
    if dark:
        return """
        QMainWindow, QDialog, QWidget#RootWidget {
            background-color: #1b1e24;
            color: #e2e8f0;
            font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
            font-size: 12px;
        }
        QWidget {
            color: #e2e8f0;
            font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
            font-size: 12px;
        }
        QFrame#TelemetryCard {
            background-color: #222730;
            border: 1px solid #334155;
            border-left: 3px solid #38bdf8;
            border-radius: 8px;
        }
        QGroupBox {
            background-color: #22262f;
            border: 1px solid #303744;
            border-radius: 8px;
            margin-top: 10px;
            padding: 12px 10px 10px 10px;
            font-weight: 600;
            color: #7dd3fc;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 6px;
            color: #38bdf8;
        }
        QLabel#TitleBanner {
            font-size: 15px;
            font-weight: 700;
            color: #f8fafc;
        }
        QLabel#SubtitleBanner {
            font-size: 11px;
            color: #94a3b8;
        }
        QLabel#TelemetryKey {
            font-size: 11px;
            color: #94a3b8;
        }
        QLabel#TelemetryVal {
            font-family: "Consolas", "JetBrains Mono", monospace;
            font-size: 12px;
            font-weight: 600;
            color: #f1f5f9;
        }
        QLabel#FilterBadge {
            background-color: #0c4a6e;
            color: #7dd3fc;
            border: 1px solid #0284c7;
            border-radius: 5px;
            padding: 2px 8px;
            font-weight: 700;
            font-family: "Consolas", monospace;
        }
        QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
            background-color: #15181e;
            color: #f1f5f9;
            border: 1px solid #3b4454;
            border-radius: 5px;
            padding: 4px 8px;
            min-height: 22px;
        }
        QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {
            border-color: #38bdf8;
        }
        QComboBox::drop-down {
            border: none;
            width: 22px;
        }
        QComboBox QAbstractItemView {
            background-color: #1e232b;
            color: #f1f5f9;
            selection-background-color: #0369a1;
            border: 1px solid #38bdf8;
        }
        QSlider::groove:horizontal {
            border: 1px solid #2d3544;
            height: 6px;
            background: #14171c;
            border-radius: 3px;
        }
        QSlider::sub-page:horizontal {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                        stop:0 #0284c7, stop:1 #38bdf8);
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #f8fafc;
            border: 2px solid #38bdf8;
            width: 14px;
            margin: -5px 0;
            border-radius: 8px;
        }
        QSlider::handle:horizontal:hover {
            background: #38bdf8;
        }
        QSlider::handle:horizontal:disabled {
            background: #475569;
            border-color: #64748b;
        }
        QCheckBox {
            spacing: 7px;
            color: #e2e8f0;
        }
        QCheckBox::indicator {
            width: 16px;
            height: 16px;
            border-radius: 4px;
            border: 1px solid #475569;
            background-color: #15181e;
        }
        QCheckBox::indicator:checked {
            background-color: #0284c7;
            border-color: #38bdf8;
        }
        QPushButton {
            background-color: #28303d;
            color: #e2e8f0;
            border: 1px solid #3d485c;
            border-radius: 6px;
            padding: 6px 14px;
            font-weight: 600;
        }
        QPushButton:hover {
            background-color: #323c4c;
            border-color: #38bdf8;
        }
        QPushButton:disabled {
            background-color: #1e222a;
            color: #64748b;
            border-color: #2a303c;
        }
        QPushButton#PreviewBtn {
            background-color: #422c0a;
            color: #fcd34d;
            border: 1px solid #d97706;
        }
        QPushButton#PreviewBtn:hover {
            background-color: #5c3d0e;
            border-color: #fbbf24;
        }
        QPushButton#PreviewBtn:disabled {
            background-color: #24201a;
            color: #6b6356;
            border-color: #3b3326;
        }
        QPushButton#ApplyBtn {
            background-color: #0369a1;
            color: #ffffff;
            border: 1px solid #38bdf8;
            font-weight: 700;
        }
        QPushButton#ApplyBtn:hover {
            background-color: #0284c7;
            border-color: #7dd3fc;
        }
        QPushButton#ApplyBtn:disabled {
            background-color: #1e293b;
            color: #64748b;
            border-color: #334155;
        }
        QPushButton#CancelBtn {
            background-color: #4c1d24;
            color: #fca5a5;
            border: 1px solid #dc2626;
        }
        QPushButton#CancelBtn:hover {
            background-color: #69232d;
            border-color: #f87171;
        }
        QPushButton#CancelBtn:disabled {
            background-color: #221d20;
            color: #64585b;
            border-color: #33292c;
        }
        QProgressBar {
            background-color: #14171d;
            border: 1px solid #303744;
            border-radius: 6px;
            text-align: center;
            color: #f8fafc;
            font-weight: 600;
            min-height: 18px;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                        stop:0 #0284c7, stop:0.6 #06b6d4, stop:1 #f59e0b);
            border-radius: 5px;
        }
        QTabWidget::pane {
            border: 1px solid #303744;
            border-radius: 8px;
            background-color: #1b1e24;
            top: -1px;
        }
        QTabBar::tab {
            background-color: #22262f;
            color: #94a3b8;
            border: 1px solid #303744;
            border-bottom: none;
            border-top-left-radius: 7px;
            border-top-right-radius: 7px;
            padding: 8px 14px;
            margin-right: 3px;
            font-weight: 600;
        }
        QTabBar::tab:selected {
            background-color: #1b1e24;
            color: #38bdf8;
            border-top: 2px solid #38bdf8;
        }
        QTabBar::tab:hover:!selected {
            background-color: #2a303c;
            color: #e2e8f0;
        }
        """
    else:
        return """
        QMainWindow, QDialog, QWidget#RootWidget {
            background-color: #f4f6f9;
            color: #1e293b;
            font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
            font-size: 12px;
        }
        QWidget {
            color: #1e293b;
            font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
            font-size: 12px;
        }
        QFrame#TelemetryCard {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-left: 3px solid #0284c7;
            border-radius: 8px;
        }
        QGroupBox {
            background-color: #ffffff;
            border: 1px solid #d5dce6;
            border-radius: 8px;
            margin-top: 10px;
            padding: 12px 10px 10px 10px;
            font-weight: 600;
            color: #0369a1;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 6px;
            color: #0284c7;
        }
        QLabel#TitleBanner {
            font-size: 15px;
            font-weight: 700;
            color: #0f172a;
        }
        QLabel#SubtitleBanner {
            font-size: 11px;
            color: #475569;
        }
        QLabel#TelemetryKey {
            font-size: 11px;
            color: #64748b;
        }
        QLabel#TelemetryVal {
            font-family: "Consolas", "JetBrains Mono", monospace;
            font-size: 12px;
            font-weight: 600;
            color: #0f172a;
        }
        QLabel#FilterBadge {
            background-color: #e0f2fe;
            color: #0369a1;
            border: 1px solid #38bdf8;
            border-radius: 5px;
            padding: 2px 8px;
            font-weight: 700;
            font-family: "Consolas", monospace;
        }
        QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
            background-color: #ffffff;
            color: #0f172a;
            border: 1px solid #cbd5e1;
            border-radius: 5px;
            padding: 4px 8px;
            min-height: 22px;
        }
        QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {
            border-color: #0284c7;
        }
        QSlider::groove:horizontal {
            border: 1px solid #cbd5e1;
            height: 6px;
            background: #e2e8f0;
            border-radius: 3px;
        }
        QSlider::sub-page:horizontal {
            background: #0284c7;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #ffffff;
            border: 2px solid #0284c7;
            width: 14px;
            margin: -5px 0;
            border-radius: 8px;
        }
        QPushButton {
            background-color: #ffffff;
            color: #1e293b;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            padding: 6px 14px;
            font-weight: 600;
        }
        QPushButton:hover {
            background-color: #f1f5f9;
            border-color: #0284c7;
        }
        QPushButton#PreviewBtn {
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #f59e0b;
        }
        QPushButton#PreviewBtn:hover {
            background-color: #fde68a;
        }
        QPushButton#ApplyBtn {
            background-color: #0284c7;
            color: #ffffff;
            border: 1px solid #0369a1;
            font-weight: 700;
        }
        QPushButton#ApplyBtn:hover {
            background-color: #0369a1;
        }
        QPushButton#CancelBtn {
            background-color: #fee2e2;
            color: #b91c1c;
            border: 1px solid #ef4444;
        }
        QProgressBar {
            background-color: #e2e8f0;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            text-align: center;
            color: #0f172a;
            font-weight: 600;
            min-height: 18px;
        }
        QProgressBar::chunk {
            background-color: #0284c7;
            border-radius: 5px;
        }
        QTabWidget::pane {
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            background-color: #f4f6f9;
        }
        QTabBar::tab {
            background-color: #e2e8f0;
            color: #475569;
            border: 1px solid #cbd5e1;
            border-bottom: none;
            border-top-left-radius: 7px;
            border-top-right-radius: 7px;
            padding: 8px 14px;
            margin-right: 3px;
            font-weight: 600;
        }
        QTabBar::tab:selected {
            background-color: #f4f6f9;
            color: #0284c7;
            border-top: 2px solid #0284c7;
        }
        """


def detect_siril_dark_theme(siril: Any) -> bool:
    if siril is None:
        return True
    try:
        theme_val = siril.get_siril_config("gui", "theme")
        return theme_val != 1
    except Exception:
        return True


def format_telemetry_fields(ctx: Any, use_gpu: bool = True) -> Dict[str, str]:
    """Formats FITSContext + GPU status into human-friendly bilingual strings."""
    if ctx is None:
        dev_str = "GPU Ready"
        if get_device_info is not None:
            try:
                di = get_device_info(use_gpu=use_gpu)
                fp = "FP16 CUDA" if di.get("fp16") else str(di.get("backend", "CPU")).upper()
                dev_str = f"{di.get('name', di.get('device', 'CPU'))} [{fp}]"
            except Exception:
                pass
        return {
            "camera": "未加载图像 / No FITS Loaded",
            "filter": "—",
            "bin_gain": "—",
            "state": "—",
            "bg_noise": "—",
            "gpu": dev_str,
        }

    cam = str(getattr(ctx, "camera", "Unknown Mono"))
    qe = float(getattr(ctx, "qe", 0.785))
    wl = float(getattr(ctx, "wavelength_nm", 656.28))
    flt = str(getattr(ctx, "filter_name", "Broadband"))

    if flt == "Ha":
        flt_text = "Ha 656.3nm"
    elif flt == "OIII":
        flt_text = "OIII 500.7nm"
    elif flt == "SII":
        flt_text = "SII 672.4nm"
    elif flt in ("SHO", "HOO"):
        flt_text = f"{flt} Narrowband (3ch)"
    else:
        flt_text = f"Broadband ({wl:.0f}nm)"

    binning = int(getattr(ctx, "binning", 2))
    pix_um = float(getattr(ctx, "pixel_size_um", 4.63))
    gain = int(getattr(ctx, "gain", 120))
    hcg = bool(getattr(ctx, "hcg_active", gain >= 120))
    rn = float(getattr(ctx, "read_noise_e", 1.8))
    hcg_tag = "HCG ON" if hcg else "LCG"

    is_lin = bool(getattr(ctx, "is_linear", True))
    w = int(getattr(ctx, "width", 0))
    h = int(getattr(ctx, "height", 0))
    ch = int(getattr(ctx, "channels", 1))
    if is_lin:
        state_str = f"Linear 线性数据 (MTF Auto-Stretch) | {w}×{h}×{ch}"
    else:
        state_str = f"Non-Linear 非线性已拉伸 | {w}×{h}×{ch}"

    bg_med = float(getattr(ctx, "bg_median", 0.0))
    bg_sig = float(getattr(ctx, "bg_sigma", 0.0))

    dev_str = "CPU"
    if get_device_info is not None:
        try:
            di = get_device_info(use_gpu=use_gpu)
            dev_low = str(di.get("device", "")).lower()
            if "cuda" in dev_low:
                prec = "FP16 CUDA" if di.get("fp16", True) else "FP32 CUDA"
            elif dev_low == "mps":
                prec = "FP16 Apple Metal MPS" if di.get("fp16", False) else "FP32 Apple Metal MPS"
            elif dev_low == "coreml":
                prec = "Apple CoreML GPU+ANE"
            elif di.get("backend") == "onnx":
                prec = "ONNX Runtime"
            else:
                prec = "CPU FP32"
            dev_str = f"{di.get('name', 'CPU')} [{prec}]"
        except Exception:
            pass

    return {
        "camera": f"{cam}  (QE {qe * 100:.1f}% @ {wl:.1f}nm)",
        "filter": flt_text,
        "bin_gain": f"Bin{binning} {pix_um:.2f}µm | Gain {gain} {hcg_tag} (~{rn:.1f}e⁻)",
        "state": state_str,
        "bg_noise": f"Med {bg_med:.5f} | σ_bg {bg_sig:.6f}",
        "gpu": dev_str,
    }


# ---------------------------------------------------------------------------
# Exact ROI Coordinate Matcher for Siril 1.4.6 Bottom-Up Pixel Arrays
# ---------------------------------------------------------------------------
def resolve_siril_roi_coords(
    siril: Any,
    current_viewport_pixels: np.ndarray,
    selection: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, int, int, int, Tuple[int, int, int, int]]:
    """
    Returns pixel-exact `(x0, y0, w, h, raw_sel)` into `get_image_pixeldata()` numpy array!
    Automatically creates a centered 384x384 selection in Siril if none exists,
    and cross-verifies vertical orientation against `siril.get_image_pixeldata(shape=...)`.
    """
    if current_viewport_pixels.ndim == 2:
        H, W = current_viewport_pixels.shape
    else:
        _, H, W = current_viewport_pixels.shape

    sel = selection
    if sel is None and siril is not None:
        sel = siril.get_siril_selection()

    if not sel or sel[2] < 16 or sel[3] < 16:
        rw = min(384, W)
        rh = min(384, H)
        rx = max(0, (W - rw) // 2)
        ry = max(0, (H - rh) // 2)
        sel = (rx, ry, rw, rh)
        if siril is not None:
            try:
                siril.set_siril_selection(rx, ry, rw, rh)
                siril.log(
                    f"[SC Preview] 未检测到选区，已自动创建中心预览框 ({rx}, {ry}, {rw}×{rh})",
                    s.LogColor.BLUE,
                )
            except Exception:
                pass

    sx, sy, sw, sh = (int(sel[0]), int(sel[1]), int(sel[2]), int(sel[3]))
    sx = max(0, min(sx, W - 1))
    sy = max(0, min(sy, H - 1))
    sw = max(1, min(sw, W - sx))
    sh = max(1, min(sh, H - sy))

    # Siril display selection `y` is top-down while get_image_pixeldata() is bottom-up:
    y_flip = max(0, min(H - sy - sh, H - sh))
    y_direct = sy
    y0 = y_flip

    # Cross-check against Siril's own C region extraction for 100% pixel-exactness:
    if siril is not None and y_flip != y_direct:
        try:
            roi_native = siril.get_image_pixeldata(shape=[sx, sy, sw, sh], preview=False)
            if roi_native is not None:
                cand_flip = current_viewport_pixels[..., y_flip : y_flip + sh, sx : sx + sw]
                cand_dir = current_viewport_pixels[..., y_direct : y_direct + sh, sx : sx + sw]
                if roi_native.shape == cand_flip.shape:
                    rf = roi_native.astype(np.float32)
                    ef = min(
                        float(np.mean(np.abs(cand_flip.astype(np.float32) - rf))),
                        float(np.mean(np.abs(cand_flip[..., ::-1, :].astype(np.float32) - rf))),
                    )
                    ed = min(
                        float(np.mean(np.abs(cand_dir.astype(np.float32) - rf))),
                        float(np.mean(np.abs(cand_dir[..., ::-1, :].astype(np.float32) - rf))),
                    )
                    y0 = y_flip if ef <= ed else y_direct
        except Exception:
            y0 = y_flip

    return sx, y0, sw, sh, (sx, sy, sw, sh)


def extract_padded_roi(
    orig_pixels: np.ndarray, x0: int, y0: int, w: int, h: int, pad: int = 64
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Extracts halo-padded crop around `(x0, y0, w, h)` and inner trim bounds."""
    if orig_pixels.ndim == 2:
        H, W = orig_pixels.shape
    else:
        _, H, W = orig_pixels.shape
    px0 = max(0, x0 - pad)
    py0 = max(0, y0 - pad)
    px1 = min(W, x0 + w + pad)
    py1 = min(H, y0 + h + pad)
    crop = np.ascontiguousarray(orig_pixels[..., py0:py1, px0:px1])
    ix0 = x0 - px0
    iy0 = y0 - py0
    return crop, (ix0, iy0, ix0 + w, iy0 + h)


def paste_roi_into_image(
    orig_pixels: np.ndarray, roi_pixels: np.ndarray, x0: int, y0: int, w: int, h: int
) -> np.ndarray:
    """Safely paste a processed ROI `(h, w)` or `(C, h, w)` into a copy of `orig_pixels`."""
    out = orig_pixels.copy()
    out[..., y0 : y0 + h, x0 : x0 + w] = roi_pixels
    return out


# ---------------------------------------------------------------------------
# Standalone FITS I/O (Astropy) & Headless CLI Runners
# ---------------------------------------------------------------------------
def load_fits_file(filepath: str) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    from astropy.io import fits

    with fits.open(filepath, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None), hdul[0])
        raw = hdu.data
        header = hdu.header.copy()

    if raw is None:
        raise ValueError(f"FITS 文件不包含图像数据 (No image data in FITS): {filepath}")

    transposed_hwc = False
    if raw.ndim == 3 and raw.shape[0] not in (1, 3) and raw.shape[-1] == 3:
        raw = np.transpose(raw, (2, 0, 1))
        transposed_hwc = True
    elif raw.ndim == 3 and raw.shape[0] == 1:
        raw = raw[0]

    # Convert big-endian FITS buffers to native little-endian contiguous float32 / uint16
    if raw.dtype.kind == "u" and raw.dtype.itemsize == 2:
        pixels = np.ascontiguousarray(raw, dtype=np.uint16)
    else:
        pixels = np.ascontiguousarray(raw, dtype=np.float32)

    return pixels, header, {"transposed_hwc": transposed_hwc}


def save_fits_file(
    filepath: str, pixels: np.ndarray, header: Any = None, history_note: str = ""
) -> None:
    from astropy.io import fits

    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header.copy() if header is not None else fits.Header()
    if history_note:
        try:
            hdr.add_history(history_note)
        except Exception:
            pass
    fits.writeto(str(out_path), np.ascontiguousarray(pixels), header=hdr, overwrite=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="SC_Astro_Studio.py --tool blurx",
        description="SC BlurXTerminator — Narrowband PSF-Aware AI Deconvolution for Siril 1.4.6",
    )
    p.add_argument("--input", "-i", type=str, default=None, help="Standalone input FITS path")
    p.add_argument("--output", "-o", type=str, default=None, help="Standalone output FITS path")
    p.add_argument("--apply", action="store_true", help="Run headlessly inside Siril on loaded image")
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
        help="Preset alias (ha, oiii, sii, correct_only, default) or full preset title",
    )
    p.add_argument("--correct-only", "--correct_only", dest="correct_only", action="store_true", default=None)
    p.add_argument("--sharpen-stars", "--sharpen_stars", dest="sharpen_stars", type=float, default=None)
    p.add_argument("--adjust-halos", "--adjust_halos", dest="adjust_halos", type=float, default=None)
    p.add_argument("--auto-psf", "--auto_psf", dest="auto_psf", action="store_true", default=None)
    p.add_argument("--no-auto-psf", "--no_auto_psf", dest="auto_psf", action="store_false")
    p.add_argument(
        "--manual-psf-fwhm",
        "--manual_psf_fwhm",
        "--psf-fwhm",
        dest="manual_psf_fwhm",
        type=float,
        default=None,
    )
    p.add_argument(
        "--sharpen-nonstellar",
        "--sharpen_nonstellar",
        dest="sharpen_nonstellar",
        type=float,
        default=None,
    )
    p.add_argument(
        "--dark-ringing-guard",
        "--dark_ringing_guard",
        dest="dark_ringing_guard",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--no-dark-ringing-guard",
        "--no_dark_ringing_guard",
        dest="dark_ringing_guard",
        action="store_false",
    )
    p.add_argument(
        "--rgb-align-psf",
        "--rgb_align_psf",
        dest="rgb_align_psf",
        action="store_true",
        default=None,
        help="Align 3-channel RGB target star FWHM to sharpest channel to eliminate blue/purple fringes",
    )
    p.add_argument(
        "--no-rgb-align-psf",
        "--no_rgb_align_psf",
        dest="rgb_align_psf",
        action="store_false",
    )
    p.add_argument("--tile-size", "--tile_size", dest="tile_size", type=int, default=None)
    p.add_argument("--overlap", type=int, default=None)
    p.add_argument("--use-gpu", "--use_gpu", dest="use_gpu", action="store_true", default=None)
    p.add_argument("--cpu", "--no-gpu", "--no_gpu", dest="use_gpu", action="store_false")
    return p


def params_from_cli_args(args: argparse.Namespace) -> "BlurXParams":
    _require_sc_backend()
    params = BlurXParams()
    if args.preset:
        matched = resolve_blurx_preset(args.preset)
        if matched is None:
            valid = ", ".join(BLURX_PRESETS.keys())
            raise ValueError(f"未知预设 (Unknown preset) '{args.preset}'. 可选: {valid}")
        _, cfg = matched
        for k, v in cfg.items():
            if k != "aliases" and hasattr(params, k):
                setattr(params, k, v)

    if args.correct_only is not None:
        params.correct_only = bool(args.correct_only)
    if args.sharpen_stars is not None:
        params.sharpen_stars = float(np.clip(args.sharpen_stars, 0.0, 0.70))
    if args.adjust_halos is not None:
        params.adjust_halos = float(np.clip(args.adjust_halos, -0.50, 0.50))
    if args.manual_psf_fwhm is not None:
        params.manual_psf_fwhm = float(np.clip(args.manual_psf_fwhm, 1.0, 10.0))
        if args.auto_psf is None:
            params.auto_psf = False
    if args.auto_psf is not None:
        params.auto_psf = bool(args.auto_psf)
    if args.sharpen_nonstellar is not None:
        params.sharpen_nonstellar = float(np.clip(args.sharpen_nonstellar, 0.0, 1.0))
    if args.dark_ringing_guard is not None:
        params.dark_ringing_guard = bool(args.dark_ringing_guard)
    if args.rgb_align_psf is not None:
        params.rgb_align_psf = bool(args.rgb_align_psf)
    if args.tile_size is not None:
        params.tile_size = max(128, int(args.tile_size))
    if args.overlap is not None:
        params.overlap = max(16, int(args.overlap))
    if args.use_gpu is not None:
        params.use_gpu = bool(args.use_gpu)
    return params


def has_cli_action_flags(args: argparse.Namespace) -> bool:
    keys = (
        "input",
        "output",
        "preset",
        "correct_only",
        "sharpen_stars",
        "adjust_halos",
        "auto_psf",
        "manual_psf_fwhm",
        "sharpen_nonstellar",
        "dark_ringing_guard",
        "tile_size",
        "overlap",
        "use_gpu",
    )
    return bool(args.apply or any(getattr(args, k, None) is not None for k in keys))


def run_standalone_cli(args: argparse.Namespace) -> int:
    _require_sc_backend()
    if not args.input or not args.output:
        print(
            "Error: Standalone FITS CLI requires both --input <in.fit> and --output <out.fit>.",
            file=sys.stderr,
        )
        return 2

    t0 = time.perf_counter()
    pixels, header, meta = load_fits_file(args.input)
    ctx = analyze_fits_context(pixels, header_dict=dict(header))
    params = params_from_cli_args(args)

    print(
        f"[SC BlurXTerminator] Input: {args.input} ({pixels.shape}, {pixels.dtype}) | "
        f"Sensor: {ctx.camera} | Filter: {ctx.filter_name} | Linear: {ctx.is_linear}"
    )

    def _prog(msg: str, frac: float) -> None:
        pct = int(round(np.clip(frac, 0.0, 1.0) * 100))
        print(f"\r  [{pct:3d}%] {msg:<60}", end="", flush=True)

    result, info = run_blurx(
        pixels, params=params, fits_ctx=ctx, siril_stars=None, progress_cb=_prog
    )
    print()

    out_arr = np.transpose(result, (1, 2, 0)) if meta.get("transposed_hwc") else result
    note = (
        f"SC BlurXTerminator NB v{VERSION}: stars={params.sharpen_stars:.2f}, "
        f"nonstellar={params.sharpen_nonstellar:.2f}, halos={params.adjust_halos:+.2f}"
    )
    save_fits_file(args.output, out_arr, header=header, history_note=note)
    dt = time.perf_counter() - t0
    fwhm_info = info.get("median_fwhm", params.manual_psf_fwhm) if isinstance(info, dict) else params.manual_psf_fwhm
    print(f"[SC BlurXTerminator] Saved -> {args.output} ({dt:.2f}s, PSF FWHM ~ {fwhm_info:.2f}px)")
    return 0


def run_siril_headless(siril: Any, args: argparse.Namespace) -> int:
    _require_sc_backend()
    if not siril.is_image_loaded():
        siril.log(
            "[SC BlurXTerminator] 未加载图像，请先在 Siril 中打开 FITS 图像 (No image loaded).",
            s.LogColor.RED,
        )
        return 1

    t0 = time.perf_counter()
    keywords = siril.get_image_keywords()
    pixels = siril.get_image_pixeldata()
    ctx = analyze_fits_context(pixels, keywords=keywords)
    params = params_from_cli_args(args)

    siril_stars = None
    if params.auto_psf:
        try:
            siril_stars = siril.get_image_stars()
        except Exception:
            siril_stars = None

    siril.log(
        f"[SC BlurXTerminator] 开始处理 | {ctx.camera} | {ctx.filter_name} | "
        f"stars={params.sharpen_stars:.2f}, nonstellar={params.sharpen_nonstellar:.2f}",
        s.LogColor.BLUE,
    )

    def _prog(msg: str, frac: float) -> None:
        try:
            siril.update_progress(msg, float(np.clip(frac, 0.0, 1.0)))
        except Exception:
            pass

    try:
        result, info = run_blurx(
            pixels,
            params=params,
            fits_ctx=ctx,
            siril_stars=siril_stars,
            progress_cb=_prog,
        )
        with siril.image_lock():
            siril.undo_save_state(UNDO_LABEL)
            siril.set_image_pixeldata(result)
        dt = time.perf_counter() - t0
        fwhm_val = info.get("median_fwhm", 0.0) if isinstance(info, dict) else 0.0
        extra = f" | PSF FWHM {fwhm_val:.2f}px" if fwhm_val else ""
        siril.log(
            f"[SC BlurXTerminator] 反卷积完成 ({dt:.2f}s{extra})! 支持 Ctrl+Z 撤销。",
            s.LogColor.GREEN,
        )
        return 0
    finally:
        try:
            siril.reset_progress()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# PyQt6 Interactive GUI Components (Loaded Lazily After Torch!)
# ---------------------------------------------------------------------------
def get_qt_Exports() -> Dict[str, Any]:
    """Lazily builds and returns reusable PyQt6 classes for BlurXTerminator & Suite."""
    from PyQt6.QtCore import QSignalBlocker, Qt, QThread, pyqtSignal
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QSlider,
        QVBoxLayout,
        QWidget,
    )

    class TelemetryCardWidget(QFrame):
        """Top FITS + ASI294MM Pro Narrowband Sensor Telemetry Card."""

        reload_requested = pyqtSignal()

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self.setObjectName("TelemetryCard")
            outer = QVBoxLayout(self)
            outer.setContentsMargins(12, 10, 12, 10)
            outer.setSpacing(6)

            top_row = QHBoxLayout()
            title_lbl = QLabel("📡 传感器与窄带遥测 (FITS & ASI294MM Sensor Telemetry)")
            title_lbl.setStyleSheet("font-weight: 700; color: #38bdf8; font-size: 12px;")
            top_row.addWidget(title_lbl)
            top_row.addStretch(1)

            self.filter_badge = QLabel("—")
            self.filter_badge.setObjectName("FilterBadge")
            top_row.addWidget(self.filter_badge)

            self.reload_btn = QPushButton("🔄 刷新图像 (Reload)")
            self.reload_btn.setToolTip("重新从 Siril 读取当前激活图像与 FITS 头信息")
            self.reload_btn.setFixedHeight(24)
            self.reload_btn.clicked.connect(self.reload_requested.emit)
            top_row.addWidget(self.reload_btn)
            outer.addLayout(top_row)

            grid = QGridLayout()
            grid.setHorizontalSpacing(16)
            grid.setVerticalSpacing(4)

            self._vals: Dict[str, QLabel] = {}
            specs = [
                (0, 0, "camera", "相机与量子效率 / Camera & QE:"),
                (0, 2, "bin_gain", "合并与增益 / Binning & Gain:"),
                (1, 0, "state", "数据状态 / Data State:"),
                (1, 2, "bg_noise", "背景与噪声 / Sky Med & σ_bg:"),
                (2, 0, "gpu", "推理引擎 / Compute Engine:"),
                (2, 2, "extra", "光学 PSF / Measured PSF:"),
            ]
            for r, c, key, label_txt in specs:
                k_lbl = QLabel(label_txt)
                k_lbl.setObjectName("TelemetryKey")
                v_lbl = QLabel("—")
                v_lbl.setObjectName("TelemetryVal")
                grid.addWidget(k_lbl, r, c)
                grid.addWidget(v_lbl, r, c + 1)
                self._vals[key] = v_lbl

            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(3, 1)
            outer.addLayout(grid)

        def update_telemetry(
            self, ctx: Any, use_gpu: bool = True, extra_psf_text: str = "Auto Spatial Moffat Field"
        ) -> None:
            fields = format_telemetry_fields(ctx, use_gpu=use_gpu)
            self.filter_badge.setText(fields["filter"])
            self._vals["camera"].setText(fields["camera"])
            self._vals["bin_gain"].setText(fields["bin_gain"])
            self._vals["state"].setText(fields["state"])
            self._vals["bg_noise"].setText(fields["bg_noise"])
            self._vals["gpu"].setText(fields["gpu"])
            self._vals["extra"].setText(extra_psf_text)

    class FloatSliderRow(QWidget):
        """Synchronized bilingual Label + QSlider + QDoubleSpinBox."""

        value_changed = pyqtSignal(float)

        def __init__(
            self,
            label_text: str,
            min_val: float,
            max_val: float,
            default_val: float,
            step: float = 0.01,
            decimals: int = 2,
            tooltip: str = "",
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            self._scale = round(1.0 / step)
            lay = QHBoxLayout(self)
            lay.setContentsMargins(0, 2, 0, 2)
            lay.setSpacing(10)

            self.label = QLabel(label_text)
            self.label.setMinimumWidth(205)
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(int(round(min_val * self._scale)), int(round(max_val * self._scale)))
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(decimals)
            self.spin.setRange(min_val, max_val)
            self.spin.setSingleStep(step)
            self.spin.setFixedWidth(78)

            if tooltip:
                self.label.setToolTip(tooltip)
                self.slider.setToolTip(tooltip)
                self.spin.setToolTip(tooltip)

            lay.addWidget(self.label)
            lay.addWidget(self.slider, 1)
            lay.addWidget(self.spin)

            self.set_value(default_val)
            self.slider.valueChanged.connect(self._on_slider)
            self.spin.valueChanged.connect(self._on_spin)

        def _on_slider(self, raw: int) -> None:
            val = raw / float(self._scale)
            with QSignalBlocker(self.spin):
                self.spin.setValue(val)
            self.value_changed.emit(val)

        def _on_spin(self, val: float) -> None:
            with QSignalBlocker(self.slider):
                self.slider.setValue(int(round(val * self._scale)))
            self.value_changed.emit(float(val))

        def value(self) -> float:
            return float(self.spin.value())

        def set_value(self, val: float) -> None:
            with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
                self.spin.setValue(float(val))
                self.slider.setValue(int(round(float(val) * self._scale)))

        def set_controls_enabled(self, enabled: bool) -> None:
            self.label.setEnabled(enabled)
            self.slider.setEnabled(enabled)
            self.spin.setEnabled(enabled)

    class BlurXConfigPanel(QWidget):
        """Embeddable BlurXTerminator Parameter & Preset Panel (used standalone & in Suite Tab 1)."""

        params_changed = pyqtSignal()

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self._applying_preset = False
            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(8)

            # 1. Presets Group
            preset_box = QGroupBox("🎯 ASI294MM Pro 窄带预设 (Narrowband Deconvolution Presets)")
            p_lay = QHBoxLayout(preset_box)
            p_lbl = QLabel("快速预设 / Preset:")
            self.preset_combo = QComboBox()
            for title in BLURX_PRESETS:
                self.preset_combo.addItem(title)
            self.preset_combo.addItem(CUSTOM_PRESET_LABEL)
            self.preset_combo.setCurrentText("通用均衡默认 (Universal Balanced — 窄带/宽带通用)")

            self.auto_preset_btn = QPushButton("✨ 按滤镜推荐 (Auto Match)")
            self.auto_preset_btn.setToolTip("根据当前 FITS 窄带滤镜通道 (Ha / OIII / SII) 自动载入最佳反卷积参数")

            p_lay.addWidget(p_lbl)
            p_lay.addWidget(self.preset_combo, 1)
            p_lay.addWidget(self.auto_preset_btn)
            root.addWidget(preset_box)

            # 2. Stellar PSF & Halo Controls
            star_box = QGroupBox("✦ 恒星 PSF 与窄带光晕控制 (Stellar PSF & OIII/Ha Halo Control)")
            s_lay = QVBoxLayout(star_box)
            self.chk_correct_only = QCheckBox(
                "仅修正像差/彗差/导星拉线，不额外缩星 (Correct Only — Coma & Guiding Elongation)"
            )
            self.chk_correct_only.setToolTip(
                "开启后仅将边缘彗差与椭圆导星拉线还原为圆润 Moffat 点扩散函数，不改变星点原始流量直径"
            )
            s_lay.addWidget(self.chk_correct_only)

            self.row_sharpen_stars = FloatSliderRow(
                "星点锐化收紧 / Sharpen Stars:",
                0.00,
                0.70,
                0.22,
                step=0.01,
                tooltip="控制恒星半高全宽 (FWHM) 收紧程度 (0.00=不缩星, 0.22=通用均衡, 0.45+=强力窄带缩星)",
            )
            s_lay.addWidget(self.row_sharpen_stars)

            self.row_adjust_halos = FloatSliderRow(
                "窄带星晕调节 / Adjust Star Halos:",
                -0.50,
                0.50,
                0.00,
                step=0.01,
                tooltip="负值 (-0.35) 强力抑制 OIII 500.7nm 亮星滤镜反射光晕；正值保留柔和星周光晕",
            )
            s_lay.addWidget(self.row_adjust_halos)
            root.addWidget(star_box)

            # 3. Spatial PSF Modeling & Nonstellar Nebula Sharpening
            neb_box = QGroupBox("🌌 全场空间 PSF 建模与星云细节反卷积 (PSF Field & Nonstellar Detail)")
            n_lay = QVBoxLayout(neb_box)

            psf_row = QHBoxLayout()
            self.chk_auto_psf = QCheckBox("自动全场网格 PSF 探测 (Auto Spatial 3×3 Moffat PSF)")
            self.chk_auto_psf.setChecked(True)
            self.chk_auto_psf.setToolTip("结合 Siril C 星点检测器与二阶矩 Moffat 拟合全场像差分布")
            self.chk_dark_ringing = QCheckBox("熊猫眼暗环抑制保护 (Dark Ringing Guard)")
            self.chk_dark_ringing.setChecked(True)
            self.chk_dark_ringing.setToolTip("防止亮星周围在窄带高对比星云背景上产生黑圈伪影")
            psf_row.addWidget(self.chk_auto_psf)
            psf_row.addWidget(self.chk_dark_ringing)
            n_lay.addLayout(psf_row)

            self.chk_rgb_align = QCheckBox(
                "宽带 RGB 三通道星径自动对齐消色边 (以最锐通道 FWHM 统一收紧消除蓝紫星边)"
            )
            self.chk_rgb_align.setChecked(True)
            self.chk_rgb_align.setToolTip(
                "处理 3 通道宽带 RGB 图像时，逐通道独立测量椭圆 PSF，并统一收敛到最锐通道（通常为 G）的目标星径，自动消除 B/R 色散紫边且完好保留恒星黑体色彩"
            )
            n_lay.addWidget(self.chk_rgb_align)

            self.row_manual_fwhm = FloatSliderRow(
                "手动 PSF 直径 / Manual FWHM (px):",
                1.00,
                10.00,
                3.20,
                step=0.05,
                tooltip="当关闭 Auto PSF 或画面完全无星时使用的目标点扩散函数 FWHM (像素)",
            )
            self.row_manual_fwhm.set_controls_enabled(False)
            n_lay.addWidget(self.row_manual_fwhm)

            self.row_sharpen_nonstellar = FloatSliderRow(
                "星云结构锐化 / Sharpen Nonstellar:",
                0.00,
                1.00,
                0.65,
                step=0.01,
                tooltip="恢复深空星云/星系结构细节 (0.65=通用均衡, 0.90=Ha强对比尘埃柱, 0.45=弱光/反射云保护)",
            )
            n_lay.addWidget(self.row_sharpen_nonstellar)
            root.addWidget(neb_box)

            # 4. Tiling & GPU Engine Row
            eng_box = QGroupBox("⚡ 分块无缝融合与硬件加速 (Hann Tiling & GPU Engine)")
            e_lay = QHBoxLayout(eng_box)
            self.chk_use_gpu = QCheckBox("启用 CUDA GPU FP16 加速 (Use RTX GPU)")
            self.chk_use_gpu.setChecked(True)
            e_lay.addWidget(self.chk_use_gpu)
            e_lay.addStretch(1)

            e_lay.addWidget(QLabel("Tile:"))
            self.tile_combo = QComboBox()
            for t_sz in ("256", "384", "512", "768"):
                self.tile_combo.addItem(t_sz)
            self.tile_combo.setCurrentText("512")
            e_lay.addWidget(self.tile_combo)

            e_lay.addWidget(QLabel("Overlap:"))
            self.overlap_combo = QComboBox()
            for ov in ("64", "96", "128"):
                self.overlap_combo.addItem(ov)
            self.overlap_combo.setCurrentText("96")
            e_lay.addWidget(self.overlap_combo)
            root.addWidget(eng_box)

            # Wire signals
            self.preset_combo.currentTextChanged.connect(self._on_preset_selected)
            self.chk_correct_only.toggled.connect(self._on_correct_only_toggled)
            self.chk_auto_psf.toggled.connect(self._on_auto_psf_toggled)

            for sig in (
                self.row_sharpen_stars.value_changed,
                self.row_adjust_halos.value_changed,
                self.row_manual_fwhm.value_changed,
                self.row_sharpen_nonstellar.value_changed,
                self.chk_dark_ringing.toggled,
                self.chk_rgb_align.toggled,
                self.chk_use_gpu.toggled,
                self.tile_combo.currentTextChanged,
                self.overlap_combo.currentTextChanged,
            ):
                sig.connect(self._mark_custom_and_emit)

        def _on_preset_selected(self, text: str) -> None:
            from sc_astro_siril.i18n import canonical_preset_key

            canon = canonical_preset_key(text)
            if self._applying_preset or canon == CUSTOM_PRESET_LABEL:
                return
            cfg = BLURX_PRESETS.get(canon)
            if not cfg:
                return
            self._applying_preset = True
            try:
                self.chk_correct_only.setChecked(bool(cfg["correct_only"]))
                self.row_sharpen_stars.set_value(float(cfg["sharpen_stars"]))
                self.row_adjust_halos.set_value(float(cfg["adjust_halos"]))
                self.chk_auto_psf.setChecked(bool(cfg["auto_psf"]))
                self.row_manual_fwhm.set_value(float(cfg["manual_psf_fwhm"]))
                self.row_sharpen_nonstellar.set_value(float(cfg["sharpen_nonstellar"]))
                self.chk_dark_ringing.setChecked(bool(cfg["dark_ringing_guard"]))
                self.chk_rgb_align.setChecked(bool(cfg.get("rgb_align_psf", True)))
                self._sync_enabled_states()
            finally:
                self._applying_preset = False
            self.params_changed.emit()

        def _sync_enabled_states(self) -> None:
            corr = self.chk_correct_only.isChecked()
            self.row_sharpen_stars.set_controls_enabled(not corr)
            self.row_sharpen_nonstellar.set_controls_enabled(not corr)
            self.row_manual_fwhm.set_controls_enabled(not self.chk_auto_psf.isChecked())

        def _on_correct_only_toggled(self, _: bool) -> None:
            self._sync_enabled_states()
            self._mark_custom_and_emit()

        def _on_auto_psf_toggled(self, _: bool) -> None:
            self._sync_enabled_states()
            self._mark_custom_and_emit()

        def _mark_custom_and_emit(self, *_: Any) -> None:
            if not self._applying_preset:
                from sc_astro_siril.i18n import localized_preset_label

                with QSignalBlocker(self.preset_combo):
                    en_lbl = localized_preset_label(CUSTOM_PRESET_LABEL, "en")
                    target = en_lbl if self.preset_combo.findText(CUSTOM_PRESET_LABEL) < 0 else CUSTOM_PRESET_LABEL
                    self.preset_combo.setCurrentText(target)
                self.params_changed.emit()

        def apply_recommended_for_context(self, ctx: Any) -> str:
            from sc_astro_siril.i18n import localized_preset_label

            title = recommend_blurx_preset_for_context(ctx)
            disp = title if self.preset_combo.findText(title) >= 0 else localized_preset_label(title, "en")
            self.preset_combo.setCurrentText(disp)
            return disp

        def get_params(self) -> "BlurXParams":
            _require_sc_backend()
            return BlurXParams(
                correct_only=self.chk_correct_only.isChecked(),
                sharpen_stars=self.row_sharpen_stars.value(),
                adjust_halos=self.row_adjust_halos.value(),
                auto_psf=self.chk_auto_psf.isChecked(),
                manual_psf_fwhm=self.row_manual_fwhm.value(),
                sharpen_nonstellar=self.row_sharpen_nonstellar.value(),
                dark_ringing_guard=self.chk_dark_ringing.isChecked(),
                rgb_align_psf=self.chk_rgb_align.isChecked(),
                tile_size=int(self.tile_combo.currentText()),
                overlap=int(self.overlap_combo.currentText()),
                use_gpu=self.chk_use_gpu.isChecked(),
            )

        def summary_text(self) -> str:
            p = self.get_params()
            if p.correct_only:
                is_en = self.preset_combo.count() > 0 and self.preset_combo.itemText(0).isascii()
                return "Correct Only (PSF Aberration Align)" if is_en else "Correct Only (像差圆化修正)"
            psf_mode = "AutoPSF" if p.auto_psf else f"FWHM {p.manual_psf_fwhm:.1f}px"
            return (
                f"Stars {p.sharpen_stars:.2f} | Nonstellar {p.sharpen_nonstellar:.2f} | "
                f"Halos {p.adjust_halos:+.2f} | {psf_mode}"
            )

    class BlurXWorker(QThread):
        """Background QThread worker with live progress & cooperative cancellation."""

        progress = pyqtSignal(str, float)
        finished_ok = pyqtSignal(object, dict, float)
        cancelled = pyqtSignal()
        failed = pyqtSignal(str, str)

        def __init__(
            self,
            image: np.ndarray,
            params: "BlurXParams",
            fits_ctx: Any,
            siril_stars: Optional[list] = None,
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            self._image = image
            self._params = params
            self._fits_ctx = fits_ctx
            self._siril_stars = siril_stars
            self._cancel_flag = False

        def request_cancel(self) -> None:
            self._cancel_flag = True

        def _is_cancelled(self) -> bool:
            return self._cancel_flag

        def _on_prog(self, msg: str, frac: float) -> None:
            self.progress.emit(str(msg), float(np.clip(frac, 0.0, 1.0)))

        def run(self) -> None:
            t0 = time.perf_counter()
            try:
                res, info = run_blurx(
                    self._image,
                    params=self._params,
                    fits_ctx=self._fits_ctx,
                    siril_stars=self._siril_stars,
                    progress_cb=self._on_prog,
                    cancel_cb=self._is_cancelled,
                )
                if self._cancel_flag or (isinstance(info, dict) and info.get("cancelled")):
                    self.cancelled.emit()
                    return
                self.finished_ok.emit(res, info if isinstance(info, dict) else {}, time.perf_counter() - t0)
            except Exception as exc:
                if self._cancel_flag or "cancel" in str(exc).lower():
                    self.cancelled.emit()
                else:
                    self.failed.emit(str(exc), traceback.format_exc())

    class BlurXMainWindow(QMainWindow):
        """Standalone Siril 1.4.6 PyQt6 Window for SC BlurXTerminator."""

        def __init__(self, siril: Any) -> None:
            super().__init__()
            self.siril = siril
            self._dark_theme = detect_siril_dark_theme(siril)
            self.orig_pixels: Optional[np.ndarray] = None
            self.viewport_pixels: Optional[np.ndarray] = None
            self.keywords: Any = None
            self.header_str: Optional[str] = None
            self.filename: Optional[str] = None
            self.fits_ctx: Any = None
            self.cached_siril_stars: Optional[list] = None
            self.cached_fwhm_text: str = "Auto Spatial Moffat Field"
            self.preview_active: bool = False
            self._worker: Optional[BlurXWorker] = None
            self._worker_mode: str = "full"
            self._roi_paste_box: Optional[Tuple[int, int, int, int]] = None
            self._roi_trim_box: Optional[Tuple[int, int, int, int]] = None
            self._last_pipe_prog_t: float = 0.0

            self.setWindowTitle(
                f"SC BlurXTerminator v{VERSION} — 窄带星点与细节反卷积 (ASI294MM Pro Optimized)"
            )
            self.setMinimumWidth(680)

            central = QWidget()
            central.setObjectName("RootWidget")
            self.setCentralWidget(central)
            layout = QVBoxLayout(central)
            layout.setContentsMargins(14, 12, 14, 12)
            layout.setSpacing(10)

            # Header Row
            hdr = QHBoxLayout()
            title_col = QVBoxLayout()
            title_col.setSpacing(2)
            t_lbl = QLabel("✦ SC BlurXTerminator — 窄带星点与细节反卷积")
            t_lbl.setObjectName("TitleBanner")
            sub_lbl = QLabel(
                "Spatially-Variant Moffat PSF Deconvolution & OIII/Ha Halo Control  |  ZWO ASI294MM Pro Edition"
            )
            sub_lbl.setObjectName("SubtitleBanner")
            title_col.addWidget(t_lbl)
            title_col.addWidget(sub_lbl)
            hdr.addLayout(title_col, 1)

            self.theme_btn = QPushButton("🌙 暗黑" if self._dark_theme else "☀️ 明亮")
            self.theme_btn.setToolTip("切换深色天文主题 / 浅色主题 (Switch Dark / Light Theme)")
            self.theme_btn.setFixedWidth(84)
            self.theme_btn.clicked.connect(self._toggle_theme)
            hdr.addWidget(self.theme_btn)
            layout.addLayout(hdr)

            # Telemetry Card
            self.telemetry = TelemetryCardWidget()
            self.telemetry.reload_requested.connect(self._reload_from_siril)
            layout.addWidget(self.telemetry)

            # Config Panel
            self.panel = BlurXConfigPanel()
            self.panel.auto_preset_btn.clicked.connect(self._apply_auto_preset)
            self.panel.chk_use_gpu.toggled.connect(self._refresh_telemetry_labels)
            layout.addWidget(self.panel)

            # Progress & Status Bar
            prog_row = QHBoxLayout()
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("就绪 / Ready")
            prog_row.addWidget(self.progress_bar, 1)
            layout.addLayout(prog_row)

            # Action Buttons
            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)
            self.btn_preview = QPushButton("🔍 预览选区 (Preview ROI)")
            self.btn_preview.setObjectName("PreviewBtn")
            self.btn_preview.setToolTip(
                "仅对 Siril 当前矩形选区进行 <0.3s 极速 GPU 反卷积并实时叠加到主视口（不写入撤销栈）"
            )

            self.btn_reset_preview = QPushButton("↩ 恢复原图 (Reset Preview)")
            self.btn_reset_preview.setEnabled(False)
            self.btn_reset_preview.setToolTip("立即将 Siril 视口恢复为预览前的原始像素")

            self.btn_cancel = QPushButton("⏹ 取消 (Cancel)")
            self.btn_cancel.setObjectName("CancelBtn")
            self.btn_cancel.setEnabled(False)

            self.btn_apply = QPushButton("🚀 应用全图 (Apply to Siril)")
            self.btn_apply.setObjectName("ApplyBtn")
            self.btn_apply.setMinimumWidth(175)

            self.btn_close = QPushButton("关闭 (Close)")

            btn_row.addWidget(self.btn_preview)
            btn_row.addWidget(self.btn_reset_preview)
            btn_row.addStretch(1)
            btn_row.addWidget(self.btn_cancel)
            btn_row.addWidget(self.btn_apply)
            btn_row.addWidget(self.btn_close)
            layout.addLayout(btn_row)

            self.btn_preview.clicked.connect(self._start_roi_preview)
            self.btn_reset_preview.clicked.connect(self._restore_original_preview)
            self.btn_cancel.clicked.connect(self._cancel_worker)
            self.btn_apply.clicked.connect(self._start_full_apply)
            self.btn_close.clicked.connect(self.close)

            self._apply_theme()
            self._reload_from_siril(initial=True)

        def _apply_theme(self) -> None:
            self.setStyleSheet(build_siril_stylesheet(self._dark_theme))
            self.theme_btn.setText("🌙 暗黑" if self._dark_theme else "☀️ 明亮")

        def _toggle_theme(self) -> None:
            self._dark_theme = not self._dark_theme
            self._apply_theme()

        def _refresh_telemetry_labels(self) -> None:
            self.telemetry.update_telemetry(
                self.fits_ctx,
                use_gpu=self.panel.chk_use_gpu.isChecked(),
                extra_psf_text=self.cached_fwhm_text,
            )

        def _apply_auto_preset(self) -> None:
            if self.fits_ctx is not None:
                chosen = self.panel.apply_recommended_for_context(self.fits_ctx)
                self.progress_bar.setFormat(f"已匹配预设: {chosen}")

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
            self.cached_fwhm_text = "Auto Spatial 3×3 Moffat PSF"
            if initial:
                self.panel.apply_recommended_for_context(self.fits_ctx)
            self._refresh_telemetry_labels()
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("图像已就绪 / FITS Image Ready")

        def _fetch_siril_stars_if_needed(self, params: "BlurXParams") -> Optional[list]:
            if not params.auto_psf:
                return None
            if self.cached_siril_stars is None:
                try:
                    self.cached_siril_stars = self.siril.get_image_stars()
                    if self.cached_siril_stars:
                        fwhms = [
                            0.5 * (float(st.fwhmx) + float(st.fwhmy))
                            for st in self.cached_siril_stars
                            if not getattr(st, "has_saturated", False)
                            and getattr(st, "fwhmx", 0) > 0.5
                        ]
                        if fwhms:
                            med = float(np.median(fwhms))
                            self.cached_fwhm_text = (
                                f"FWHM {med:.2f}px ({len(fwhms)} Siril Stars)"
                            )
                            self._refresh_telemetry_labels()
                except Exception:
                    self.cached_siril_stars = None
            return self.cached_siril_stars

        def _set_busy_ui(self, busy: bool) -> None:
            self.btn_apply.setEnabled(not busy)
            self.btn_preview.setEnabled(not busy)
            self.btn_reset_preview.setEnabled((not busy) and self.preview_active)
            self.btn_cancel.setEnabled(busy)
            self.telemetry.reload_btn.setEnabled(not busy)
            self.panel.setEnabled(not busy)

        def _start_roi_preview(self) -> None:
            if self.orig_pixels is None or not self.siril.is_image_loaded():
                QMessageBox.warning(self, "未加载图像", "请先在 Siril 中打开一幅 FITS 图像。")
                return

            ref_view = self.viewport_pixels if self.viewport_pixels is not None else self.orig_pixels
            x0, y0, w, h, raw_sel = resolve_siril_roi_coords(self.siril, ref_view)
            padded_crop, trim_box = extract_padded_roi(self.orig_pixels, x0, y0, w, h, pad=64)

            params = self.panel.get_params()
            stars = self._fetch_siril_stars_if_needed(params)
            if params.auto_psf and stars:
                fwhms = [
                    0.5 * (float(st.fwhmx) + float(st.fwhmy))
                    for st in stars
                    if not getattr(st, "has_saturated", False) and getattr(st, "fwhmx", 0) > 0.5
                ]
                if fwhms:
                    params = replace(params, manual_psf_fwhm=float(np.clip(np.median(fwhms), 1.0, 10.0)))

            self._worker_mode = "roi"
            self._roi_paste_box = (x0, y0, w, h)
            self._roi_trim_box = trim_box
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(
                f"正在预览选区 ({raw_sel[2]}×{raw_sel[3]})... / Previewing ROI..."
            )

            # Pass siril_stars=None for cropped coordinates so psf_estimator detects local crop stars
            self._worker = BlurXWorker(
                padded_crop, params, self.fits_ctx, siril_stars=None, parent=self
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
                    self.siril.log("[SC BlurXTerminator] 已恢复预览前原图。", s.LogColor.BLUE)
            except Exception as exc:
                if not silent:
                    QMessageBox.warning(self, "恢复原图失败", f"无法写回 Siril 图像缓冲区:\n{exc}")

        def _start_full_apply(self) -> None:
            if self.orig_pixels is None or not self.siril.is_image_loaded():
                QMessageBox.warning(self, "未加载图像", "请先在 Siril 中打开一幅 FITS 图像。")
                return

            params = self.panel.get_params()
            stars = self._fetch_siril_stars_if_needed(params)

            self._worker_mode = "full"
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("正在执行全图 PSF 反卷积... / Running Full Image BlurX...")

            self._worker = BlurXWorker(
                self.orig_pixels.copy(), params, self.fits_ctx, siril_stars=stars, parent=self
            )
            self._worker.progress.connect(self._on_worker_progress)
            self._worker.finished_ok.connect(self._on_worker_finished)
            self._worker.cancelled.connect(self._on_worker_cancelled)
            self._worker.failed.connect(self._on_worker_failed)
            self._worker.start()

        def _cancel_worker(self) -> None:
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

        def _on_worker_finished(self, result: Any, info: dict, elapsed: float) -> None:
            try:
                self.siril.reset_progress()
            except Exception:
                pass

            try:
                if self._worker_mode == "roi" and self._roi_paste_box and self._roi_trim_box:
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
                        f"选区预览已更新 ({w}×{h}, {elapsed:.2f}s) — 点击 [恢复原图] 对比前后效果"
                    )
                    self.siril.log(
                        f"[SC BlurXTerminator] 选区 ROI 预览已叠加 ({w}×{h}, {elapsed:.2f}s)",
                        s.LogColor.BLUE,
                    )
                else:
                    with self.siril.image_lock():
                        # Ensure Undo history captures untouched original pixels, not ROI preview!
                        if self.preview_active and self.orig_pixels is not None:
                            self.siril.set_image_pixeldata(self.orig_pixels)
                        self.siril.undo_save_state(UNDO_LABEL)
                        self.siril.set_image_pixeldata(result)

                    self.orig_pixels = result.copy()
                    self.viewport_pixels = result.copy()
                    self.preview_active = False
                    self.cached_siril_stars = None
                    self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
                    if "median_fwhm" in info:
                        self.cached_fwhm_text = (
                            f"PSF FWHM {float(info['median_fwhm']):.2f}px "
                            f"(e={float(info.get('median_ellipticity', 0.0)):.2f})"
                        )
                    self._refresh_telemetry_labels()
                    self.progress_bar.setValue(100)
                    self.progress_bar.setFormat(
                        f"✅ 全图反卷积完成 ({elapsed:.2f}s) — 已保存 Siril 撤销点 (Ctrl+Z)"
                    )
                    self.siril.log(
                        f"[SC BlurXTerminator] 全图反卷积完成 ({elapsed:.2f}s)! 可按 Ctrl+Z 撤销。",
                        s.LogColor.GREEN,
                    )
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "写入 Siril 失败 / Siril Write Error",
                    f"无法将处理结果写入 Siril（请检查是否有其他 Siril 处理窗口处于打开状态）:\n{exc}",
                )
            finally:
                self._set_busy_ui(False)

        def _on_worker_cancelled(self) -> None:
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            self._set_busy_ui(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("⏹ 已取消处理 / Cancelled")
            self.siril.log("[SC BlurXTerminator] 用户已取消处理。", s.LogColor.SALMON)

        def _on_worker_failed(self, err_msg: str, tb_str: str) -> None:
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            self._set_busy_ui(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("❌ 处理出错 / Error")
            self.siril.log(f"[SC BlurXTerminator] Error: {err_msg}", s.LogColor.RED)
            QMessageBox.critical(
                self,
                "SC BlurXTerminator 错误",
                f"推理过程中发生错误:\n{err_msg}\n\n详细信息:\n{tb_str[-800:]}",
            )

        def closeEvent(self, event: Any) -> None:  # noqa: N802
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

    return {
        "QApplication": QApplication,
        "QMessageBox": QMessageBox,
        "TelemetryCardWidget": TelemetryCardWidget,
        "FloatSliderRow": FloatSliderRow,
        "BlurXConfigPanel": BlurXConfigPanel,
        "BlurXWorker": BlurXWorker,
        "BlurXMainWindow": BlurXMainWindow,
    }


def launch_siril_gui(
    siril: Any,
    standalone_fits_path: Optional[str] = None,
    lang: Optional[str] = None,
) -> int:
    _require_sc_backend()
    from sc_astro_siril.studio_ui import launch_nebula_glass_studio

    return launch_nebula_glass_studio(
        siril_iface=siril,
        initial_tab=0,
        standalone_fits_path=standalone_fits_path,
        lang=None if lang in (None, "auto") else lang,
    )


# ---------------------------------------------------------------------------
# Entry Point (Standalone FITS CLI / Siril Headless CLI / Siril PyQt6 GUI)
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    has_pipe = bool(os.getenv("MY_PIPE") or os.getenv("MY_SOCKET"))

    if args.gui and not has_pipe:
        return launch_siril_gui(None, standalone_fits_path=args.input, lang=args.lang)

    # Mode 1: Standalone FITS File CLI
    if (args.input or args.output) or not has_pipe:
        if not args.input and not args.output:
            parser.print_help()
            print(
                "\n[提示 / Tip] 在 Siril 1.4 菜单 [脚本 -> SC_Astro_Studio] 中点击即可启动 NebulaGlass AI Studio 图形界面；\n"
                "桌面独立启动 GUI: python SC_Astro_Studio.py --tool blurx --gui [--input <in.fit>]\n"
                "独立命令行批处理: python SC_Astro_Studio.py --tool blurx --input <in.fit> --output <out.fit>"
            )
            return 0
        return run_standalone_cli(args)

    # Connect to running Siril 1.4.6 instance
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
        # Mode 2: Siril Headless / pyscript CLI (guard is_headless for sirilpy < 1.0.26)
        _is_headless_fn = getattr(siril, "is_headless", None)
        _is_cli_fn = getattr(siril, "is_cli", None)
        is_headless_run = (
            (bool(_is_headless_fn()) if callable(_is_headless_fn) else False)
            or ((bool(_is_cli_fn()) if callable(_is_cli_fn) else False) and not args.gui)
            or (has_cli_action_flags(args) and not args.gui)
        )
        if is_headless_run:
            return run_siril_headless(siril, args)

        # Mode 3: Siril Interactive PyQt6 GUI
        return launch_siril_gui(siril, lang=args.lang)
    finally:
        try:
            siril.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
