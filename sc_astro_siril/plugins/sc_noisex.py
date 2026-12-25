#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
SC NoiseXTerminator — Sensor-Physics Narrowband AI Denoiser for Siril 1.4.6
===========================================================================
Models ZWO ASI294MM Pro (Sony IMX492) QE, Gain 120 HCG read noise, RTS warm-pixel
telegraph speckles, and faint Ha / OIII / SII / SHO / HOO nebular shell preservation.

Execution Modes:
  1. Siril 1.4.6 Interactive PyQt6 GUI (Scripts Menu -> SC_Astro_Studio)
  2. Siril 1.4.6 Headless / pyscript CLI:
       pyscript SC_Astro_Studio.py --tool noisex --apply --denoise 0.90 --detail 0.22
  3. Standalone FITS Batch CLI (when MY_PIPE is not set or --input/--output given):
       python SC_Astro_Studio.py --tool noisex --input in.fit --output out.fit --denoise 0.90
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import traceback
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
        NoiseXParams,
        get_device_info,
        get_models_dir,
        run_noisex,
    )
    _SC_IMPORT_ERROR: Optional[Exception] = None
except Exception as _exc:
    FITSContext = Any  # type: ignore
    NoiseXParams = None  # type: ignore
    analyze_fits_context = None  # type: ignore
    get_device_info = None  # type: ignore
    get_models_dir = None  # type: ignore
    run_noisex = None  # type: ignore
    _SC_IMPORT_ERROR = _exc

VERSION = "1.0.0"
UNDO_LABEL = "SC NoiseXTerminator NB"  # <= 70 bytes required by sirilpy

FILTER_CHOICES = (
    "Auto",
    "Universal",
    "Narrowband",
    "Ha",
    "OIII",
    "SII",
    "L",
    "R",
    "G",
    "B",
    "RGB",
    "SHO",
    "HOO",
    "Broadband",
)

# ---------------------------------------------------------------------------
# Universal, Narrowband & Broadband L/R/G/B/RGB Presets
# ---------------------------------------------------------------------------
NOISEX_PRESETS: Dict[str, Dict[str, Any]] = {
    "通用均衡默认降噪 (Universal Balanced Denoise)": {
        "aliases": ("universal", "balanced", "auto"),
        "denoise": 0.82,
        "detail": 0.24,
        "chroma_denoise": 0.68,
        "filter_override": "Auto",
        "hot_pixel_rts_clean": True,
    },
    "ASI294MM Gain120 Ha 标准降噪": {
        "aliases": ("ha", "gain120_ha", "default"),
        "denoise": 0.88,
        "detail": 0.22,
        "chroma_denoise": 0.00,
        "filter_override": "Ha",
        "hot_pixel_rts_clean": True,
    },
    "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)": {
        "aliases": ("oiii", "sii", "faint", "shell"),
        "denoise": 0.92,
        "detail": 0.28,
        "chroma_denoise": 0.00,
        "filter_override": "Narrowband",
        "hot_pixel_rts_clean": True,
    },
    "宽带 L 明度高保真降噪 (Luminance Sharp Detail)": {
        "aliases": ("l", "lum", "luminance"),
        "denoise": 0.76,
        "detail": 0.32,
        "chroma_denoise": 0.00,
        "filter_override": "L",
        "hot_pixel_rts_clean": True,
    },
    "宽带 R / G 单通道均衡降噪 (Mono Red / Green)": {
        "aliases": ("r", "g", "red", "green"),
        "denoise": 0.84,
        "detail": 0.24,
        "chroma_denoise": 0.00,
        "filter_override": "Auto",
        "hot_pixel_rts_clean": True,
    },
    "宽带 B 蓝通道天光净底 (Mono Blue Skyglow Clean)": {
        "aliases": ("b", "blue"),
        "denoise": 0.90,
        "detail": 0.20,
        "chroma_denoise": 0.00,
        "filter_override": "B",
        "hot_pixel_rts_clean": True,
    },
    "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)": {
        "aliases": ("rgb", "lrgb", "color", "galaxy_rgb"),
        "denoise": 0.80,
        "detail": 0.28,
        "chroma_denoise": 0.85,
        "filter_override": "RGB",
        "hot_pixel_rts_clean": True,
    },
    "宽带 RGB / OSC 深度消彩斑 (OSC / IFN Deep Chroma)": {
        "aliases": ("osc", "ifn", "dslr", "deep_chroma"),
        "denoise": 0.86,
        "detail": 0.26,
        "chroma_denoise": 0.92,
        "filter_override": "RGB",
        "hot_pixel_rts_clean": True,
    },
    "宽带 RGB 仅除彩噪保明度颗粒 (RGB Chroma-Only)": {
        "aliases": ("chroma_only", "chroma"),
        "denoise": 0.00,
        "detail": 0.35,
        "chroma_denoise": 0.90,
        "filter_override": "RGB",
        "hot_pixel_rts_clean": True,
    },
    "SHO/HOO 合成图降噪": {
        "aliases": ("sho", "hoo", "composite"),
        "denoise": 0.85,
        "detail": 0.20,
        "chroma_denoise": 0.35,
        "filter_override": "SHO",
        "hot_pixel_rts_clean": True,
    },
    "轻柔细节优先 (Gentle Detail First)": {
        "aliases": ("gentle", "detail"),
        "denoise": 0.68,
        "detail": 0.35,
        "chroma_denoise": 0.55,
        "filter_override": "Auto",
        "hot_pixel_rts_clean": True,
    },
}

# 10-Row Per-Channel Denoising Reference Guide:
# (band_key, ch_label, v_denoise, v_detail, v_chroma, note_txt, preset_title)
NOISEX_CHANNEL_REFERENCE_GUIDE: List[Tuple[str, str, str, str, str, str, str]] = [
    ("Universal", "通用默认", "0.82", "0.24", "0.68", "任意单色/彩色 FITS 稳妥降噪默认", "通用均衡默认降噪 (Universal Balanced Denoise)"),
    ("Ha", "Ha (656nm)", "0.88", "0.22", "0.00", "压制暗底散粒噪，保亮尘埃柱锐边", "ASI294MM Gain120 Ha 标准降噪"),
    ("OIII", "OIII / SII", "0.92", "0.28", "0.00", "强净底 + 高 SNR 门控护极弱外壳", "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)"),
    ("L", "L 明度宽带", "0.76", "0.32", "0.00", "LRGB 空间锐度主力，高细节保留", "宽带 L 明度高保真降噪 (Luminance Sharp Detail)"),
    ("G", "R / G 单通道", "0.84", "0.24", "0.00", "高量子效率红绿宽带单帧均衡净底", "宽带 R / G 单通道均衡降噪 (Mono Red / Green)"),
    ("B", "B 蓝通道", "0.90", "0.20", "0.00", "强力压制短波天光瑞利散射底噪", "宽带 B 蓝通道天光净底 (Mono Blue Skyglow Clean)"),
    ("RGB", "RGB 星系/合成", "0.80", "0.28", "0.85", "Y/Cb/Cr 解耦：保明度尘埃+强除彩斑", "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)"),
    ("RGB", "OSC / 暗分子云", "0.86", "0.26", "0.92", "专克彩色相机拜耳解马赛克红绿杂斑", "宽带 RGB / OSC 深度消彩斑 (OSC / IFN Deep Chroma)"),
    ("RGB", "RGB 仅除彩噪", "0.00", "0.35", "0.90", "100% 保留明度颗粒，仅抹除背景彩斑", "宽带 RGB 仅除彩噪保明度颗粒 (RGB Chroma-Only)"),
    ("SHO", "SHO / HOO", "0.85", "0.20", "0.35", "窄带三通道合成图净底 + 柔顺色斑", "SHO/HOO 合成图降噪"),
]

CUSTOM_PRESET_LABEL = "自定义参数 (Custom Parameters)"


def _require_sc_backend() -> None:
    if _SC_IMPORT_ERROR is not None or NoiseXParams is None or run_noisex is None:
        raise RuntimeError(
            f"无法加载 sc_astro_siril 核心包 (Failed to import sc_astro_siril): {_SC_IMPORT_ERROR}"
        )


def normalize_filter_override(val: str) -> str:
    lut = {c.lower(): c for c in FILTER_CHOICES}
    key = val.strip().lower()
    if key not in lut:
        raise ValueError(f"无效滤镜模式 '{val}'，可选: {', '.join(FILTER_CHOICES)}")
    return lut[key]


def resolve_noisex_preset(name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    key = name.strip().lower()
    for title, cfg in NOISEX_PRESETS.items():
        if key == title.lower() or key in cfg.get("aliases", ()):
            return title, cfg
    return None


def recommend_noisex_preset_for_context(ctx: Any) -> str:
    flt = str(getattr(ctx, "filter_name", "Broadband")).upper()
    band = str(getattr(ctx, "channel_band", flt)).upper()
    ch = int(getattr(ctx, "channels", 1))
    if flt in ("SHO", "HOO") or band in ("SHO", "HOO"):
        return "SHO/HOO 合成图降噪"
    if ch == 3 or band == "RGB":
        return "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)"
    if band == "L":
        return "宽带 L 明度高保真降噪 (Luminance Sharp Detail)"
    if band in ("R", "G"):
        return "宽带 R / G 单通道均衡降噪 (Mono Red / Green)"
    if band == "B":
        return "宽带 B 蓝通道天光净底 (Mono Blue Skyglow Clean)"
    if flt in ("OIII", "SII") or band in ("OIII", "SII"):
        return "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)"
    if flt == "HA" or band == "HA":
        return "ASI294MM Gain120 Ha 标准降噪"
    return "通用均衡默认降噪 (Universal Balanced Denoise)"


# ---------------------------------------------------------------------------
# Self-Contained Theme, Telemetry & Exact ROI Utilities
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
        QLabel#TitleBanner { font-size: 15px; font-weight: 700; color: #f8fafc; }
        QLabel#SubtitleBanner { font-size: 11px; color: #94a3b8; }
        QLabel#TelemetryKey { font-size: 11px; color: #94a3b8; }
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
        QComboBox::drop-down { border: none; width: 22px; }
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
        QSlider::handle:horizontal:hover { background: #38bdf8; }
        QCheckBox { spacing: 7px; color: #e2e8f0; }
        QCheckBox::indicator {
            width: 16px; height: 16px; border-radius: 4px;
            border: 1px solid #475569; background-color: #15181e;
        }
        QCheckBox::indicator:checked {
            background-color: #0284c7; border-color: #38bdf8;
        }
        QPushButton {
            background-color: #28303d; color: #e2e8f0;
            border: 1px solid #3d485c; border-radius: 6px;
            padding: 6px 14px; font-weight: 600;
        }
        QPushButton:hover { background-color: #323c4c; border-color: #38bdf8; }
        QPushButton:disabled {
            background-color: #1e222a; color: #64748b; border-color: #2a303c;
        }
        QPushButton#PreviewBtn {
            background-color: #422c0a; color: #fcd34d; border: 1px solid #d97706;
        }
        QPushButton#PreviewBtn:hover {
            background-color: #5c3d0e; border-color: #fbbf24;
        }
        QPushButton#ApplyBtn {
            background-color: #0369a1; color: #ffffff;
            border: 1px solid #38bdf8; font-weight: 700;
        }
        QPushButton#ApplyBtn:hover {
            background-color: #0284c7; border-color: #7dd3fc;
        }
        QPushButton#CancelBtn {
            background-color: #4c1d24; color: #fca5a5; border: 1px solid #dc2626;
        }
        QPushButton#CancelBtn:hover {
            background-color: #69232d; border-color: #f87171;
        }
        QProgressBar {
            background-color: #14171d; border: 1px solid #303744;
            border-radius: 6px; text-align: center;
            color: #f8fafc; font-weight: 600; min-height: 18px;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                        stop:0 #0284c7, stop:0.6 #06b6d4, stop:1 #f59e0b);
            border-radius: 5px;
        }
        """
    else:
        return """
        QMainWindow, QDialog, QWidget#RootWidget {
            background-color: #f4f6f9; color: #1e293b;
            font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 12px;
        }
        QWidget {
            color: #1e293b; font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 12px;
        }
        QFrame#TelemetryCard {
            background-color: #ffffff; border: 1px solid #cbd5e1;
            border-left: 3px solid #0284c7; border-radius: 8px;
        }
        QGroupBox {
            background-color: #ffffff; border: 1px solid #d5dce6;
            border-radius: 8px; margin-top: 10px;
            padding: 12px 10px 10px 10px; font-weight: 600; color: #0369a1;
        }
        QGroupBox::title {
            subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #0284c7;
        }
        QLabel#TitleBanner { font-size: 15px; font-weight: 700; color: #0f172a; }
        QLabel#SubtitleBanner { font-size: 11px; color: #475569; }
        QLabel#TelemetryKey { font-size: 11px; color: #64748b; }
        QLabel#TelemetryVal {
            font-family: "Consolas", monospace; font-size: 12px;
            font-weight: 600; color: #0f172a;
        }
        QLabel#FilterBadge {
            background-color: #e0f2fe; color: #0369a1; border: 1px solid #38bdf8;
            border-radius: 5px; padding: 2px 8px; font-weight: 700;
        }
        QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
            background-color: #ffffff; color: #0f172a; border: 1px solid #cbd5e1;
            border-radius: 5px; padding: 4px 8px; min-height: 22px;
        }
        QSlider::groove:horizontal {
            border: 1px solid #cbd5e1; height: 6px; background: #e2e8f0; border-radius: 3px;
        }
        QSlider::sub-page:horizontal { background: #0284c7; border-radius: 3px; }
        QSlider::handle:horizontal {
            background: #ffffff; border: 2px solid #0284c7;
            width: 14px; margin: -5px 0; border-radius: 8px;
        }
        QPushButton {
            background-color: #ffffff; color: #1e293b; border: 1px solid #cbd5e1;
            border-radius: 6px; padding: 6px 14px; font-weight: 600;
        }
        QPushButton#PreviewBtn {
            background-color: #fef3c7; color: #92400e; border: 1px solid #f59e0b;
        }
        QPushButton#ApplyBtn {
            background-color: #0284c7; color: #ffffff; border: 1px solid #0369a1; font-weight: 700;
        }
        QPushButton#CancelBtn {
            background-color: #fee2e2; color: #b91c1c; border: 1px solid #ef4444;
        }
        QProgressBar {
            background-color: #e2e8f0; border: 1px solid #cbd5e1; border-radius: 6px;
            text-align: center; color: #0f172a; font-weight: 600; min-height: 18px;
        }
        QProgressBar::chunk { background-color: #0284c7; border-radius: 5px; }
        """


def detect_siril_dark_theme(siril: Any) -> bool:
    if siril is None:
        return True
    try:
        return siril.get_siril_config("gui", "theme") != 1
    except Exception:
        return True


def format_telemetry_fields(ctx: Any, use_gpu: bool = True) -> Dict[str, str]:
    if ctx is None:
        return {
            "camera": "未加载图像 / No FITS Loaded",
            "filter": "—",
            "bin_gain": "—",
            "state": "—",
            "bg_noise": "—",
            "gpu": "GPU Ready",
        }
    cam = str(getattr(ctx, "camera", "Unknown Mono"))
    qe = float(getattr(ctx, "qe", 0.785))
    wl = float(getattr(ctx, "wavelength_nm", 656.28))
    flt = str(getattr(ctx, "filter_name", "Broadband"))
    flt_map = {"Ha": "Ha 656.3nm", "OIII": "OIII 500.7nm", "SII": "SII 672.4nm"}
    flt_text = flt_map.get(flt, f"{flt} Narrowband" if flt in ("SHO", "HOO") else f"Broadband ({wl:.0f}nm)")

    binning = int(getattr(ctx, "binning", 2))
    pix_um = float(getattr(ctx, "pixel_size_um", 4.63))
    gain = int(getattr(ctx, "gain", 120))
    hcg = "HCG ON" if bool(getattr(ctx, "hcg_active", gain >= 120)) else "LCG"
    rn = float(getattr(ctx, "read_noise_e", 1.8))

    is_lin = bool(getattr(ctx, "is_linear", True))
    w = int(getattr(ctx, "width", 0))
    h = int(getattr(ctx, "height", 0))
    ch = int(getattr(ctx, "channels", 1))
    state_str = (
        f"Linear 线性数据 (MTF Auto-Stretch) | {w}×{h}×{ch}"
        if is_lin
        else f"Non-Linear 非线性已拉伸 | {w}×{h}×{ch}"
    )

    bg_med = float(getattr(ctx, "bg_median", 0.0))
    bg_sig = float(getattr(ctx, "bg_sigma", 0.0))

    dev_str = "CPU"
    if get_device_info is not None:
        try:
            di = get_device_info(use_gpu=use_gpu)
            prec = "FP16 CUDA" if ("cuda" in str(di.get("device", "")).lower() and di.get("fp16", True)) else str(di.get("backend", "CPU")).upper()
            dev_str = f"{di.get('name', 'CPU')} [{prec}]"
        except Exception:
            pass

    return {
        "camera": f"{cam}  (QE {qe * 100:.1f}% @ {wl:.1f}nm)",
        "filter": flt_text,
        "bin_gain": f"Bin{binning} {pix_um:.2f}µm | Gain {gain} {hcg} (~{rn:.1f}e⁻)",
        "state": state_str,
        "bg_noise": f"Med {bg_med:.5f} | σ_bg {bg_sig:.6f}",
        "gpu": dev_str,
    }


def resolve_siril_roi_coords(
    siril: Any,
    current_viewport_pixels: np.ndarray,
    selection: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, int, int, int, Tuple[int, int, int, int]]:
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

    y_flip = max(0, min(H - sy - sh, H - sh))
    y_direct = sy
    y0 = y_flip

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


# ---------------------------------------------------------------------------
# Standalone FITS I/O & CLI Handling
# ---------------------------------------------------------------------------
def load_fits_file(filepath: str) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    from astropy.io import fits

    with fits.open(filepath, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None), hdul[0])
        raw = hdu.data
        header = hdu.header.copy()

    if raw is None:
        raise ValueError(f"FITS 文件不包含图像数据: {filepath}")

    transposed_hwc = False
    if raw.ndim == 3 and raw.shape[0] not in (1, 3) and raw.shape[-1] == 3:
        raw = np.transpose(raw, (2, 0, 1))
        transposed_hwc = True
    elif raw.ndim == 3 and raw.shape[0] == 1:
        raw = raw[0]

    if raw.dtype.kind == "u" and raw.dtype.itemsize == 2:
        pixels = np.ascontiguousarray(raw, dtype=np.uint16)
    else:
        pixels = np.ascontiguousarray(raw, dtype=np.float32)

    return pixels, header, {"transposed_hwc": transposed_hwc}


def save_fits_file(filepath: str, pixels: np.ndarray, header: Any = None, history_note: str = "") -> None:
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
        prog="SC_Astro_Studio.py --tool noisex",
        description="SC NoiseXTerminator — ASI294MM Pro Narrowband AI Denoiser for Siril 1.4.6",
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
    p.add_argument("--preset", type=str, default=None, help="Preset alias (universal, ha, oiii, l, r, g, b, rgb, osc, chroma_only, sho, gentle)")
    p.add_argument("--denoise", type=float, default=None, help="Denoise strength (0.00 .. 1.00)")
    p.add_argument("--detail", type=float, default=None, help="Detail preservation (0.00 .. 1.00)")
    p.add_argument(
        "--chroma-denoise",
        "--chroma_denoise",
        "--chroma",
        dest="chroma_denoise",
        type=float,
        default=None,
        help="3-ch RGB luminance-invariant chrominance mottle suppression (0.00 .. 1.00)",
    )
    p.add_argument(
        "--filter-override",
        "--filter_override",
        "--filter",
        dest="filter_override",
        type=str,
        default=None,
        help=", ".join(FILTER_CHOICES),
    )
    p.add_argument("--narrowband-model", action=argparse.BooleanOptionalAction, default=None,
                   help="Use the dedicated NoiseX model for mono narrowband data")
    p.add_argument(
        "--hot-pixel-rts-clean",
        "--hot_pixel_rts_clean",
        dest="hot_pixel_rts_clean",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--no-hot-pixel-rts-clean",
        "--no_hot_pixel_rts_clean",
        dest="hot_pixel_rts_clean",
        action="store_false",
    )
    p.add_argument("--tile-size", "--tile_size", dest="tile_size", type=int, default=None)
    p.add_argument("--overlap", type=int, default=None)
    p.add_argument("--use-gpu", "--use_gpu", dest="use_gpu", action="store_true", default=None)
    p.add_argument("--cpu", "--no-gpu", "--no_gpu", dest="use_gpu", action="store_false")
    return p


def params_from_cli_args(args: argparse.Namespace) -> "NoiseXParams":
    _require_sc_backend()
    params = NoiseXParams(adaptive=True)
    if args.preset:
        matched = resolve_noisex_preset(args.preset)
        if matched is None:
            valid = ", ".join(NOISEX_PRESETS.keys())
            raise ValueError(f"未知预设 (Unknown preset) '{args.preset}'. 可选: {valid}")
        _, cfg = matched
        for k, v in cfg.items():
            if k != "aliases" and hasattr(params, k):
                setattr(params, k, v)

    if args.denoise is not None:
        params.denoise = float(np.clip(args.denoise, 0.0, 1.0))
    if args.detail is not None:
        params.detail = float(np.clip(args.detail, 0.0, 1.0))
    if getattr(args, "chroma_denoise", None) is not None:
        params.chroma_denoise = float(np.clip(args.chroma_denoise, 0.0, 1.0))
    if args.filter_override is not None:
        params.filter_override = normalize_filter_override(args.filter_override)
    if args.narrowband_model is not None:
        params.narrowband_model = args.narrowband_model
    if args.hot_pixel_rts_clean is not None:
        params.hot_pixel_rts_clean = bool(args.hot_pixel_rts_clean)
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
        "denoise",
        "detail",
        "chroma_denoise",
        "filter_override",
        "narrowband_model",
        "hot_pixel_rts_clean",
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
        f"[SC NoiseXTerminator] Input: {args.input} ({pixels.shape}, {pixels.dtype}) | "
        f"Sensor: {ctx.camera} | Filter: {ctx.filter_name} | σ_bg={ctx.bg_sigma:.6f}"
    )

    def _prog(msg: str, frac: float) -> None:
        pct = int(round(np.clip(frac, 0.0, 1.0) * 100))
        print(f"\r  [{pct:3d}%] {msg:<60}", end="", flush=True)

    result, info = run_noisex(pixels, params=params, fits_ctx=ctx, progress_cb=_prog)
    print()

    out_arr = np.transpose(result, (1, 2, 0)) if meta.get("transposed_hwc") else result
    ctx_after = analyze_fits_context(result, header_dict=dict(header))
    note = (
        f"SC NoiseXTerminator NB v{VERSION}: denoise={params.denoise:.2f}, "
        f"detail={params.detail:.2f}, rts_clean={params.hot_pixel_rts_clean}"
    )
    save_fits_file(args.output, out_arr, header=header, history_note=note)
    dt = time.perf_counter() - t0
    print(
        f"[SC NoiseXTerminator] Saved -> {args.output} ({dt:.2f}s | "
        f"σ_bg: {ctx.bg_sigma:.6f} -> {ctx_after.bg_sigma:.6f})"
    )
    return 0


def run_siril_headless(siril: Any, args: argparse.Namespace) -> int:
    _require_sc_backend()
    if not siril.is_image_loaded():
        siril.log(
            "[SC NoiseXTerminator] 未加载图像，请先在 Siril 中打开 FITS 图像 (No image loaded).",
            s.LogColor.RED,
        )
        return 1

    t0 = time.perf_counter()
    keywords = siril.get_image_keywords()
    pixels = siril.get_image_pixeldata()
    ctx = analyze_fits_context(pixels, keywords=keywords)
    params = params_from_cli_args(args)

    siril.log(
        f"[SC NoiseXTerminator] 开始窄带降噪 | {ctx.camera} | {ctx.filter_name} | "
        f"denoise={params.denoise:.2f}, detail={params.detail:.2f}, σ_bg={ctx.bg_sigma:.6f}",
        s.LogColor.BLUE,
    )

    def _prog(msg: str, frac: float) -> None:
        try:
            siril.update_progress(msg, float(np.clip(frac, 0.0, 1.0)))
        except Exception:
            pass

    try:
        result, _ = run_noisex(pixels, params=params, fits_ctx=ctx, progress_cb=_prog)
        with siril.image_lock():
            siril.undo_save_state(UNDO_LABEL)
            siril.set_image_pixeldata(result)
        ctx_after = analyze_fits_context(result, keywords=keywords)
        dt = time.perf_counter() - t0
        siril.log(
            f"[SC NoiseXTerminator] 降噪完成 ({dt:.2f}s | σ_bg {ctx.bg_sigma:.6f} -> "
            f"{ctx_after.bg_sigma:.6f})! 支持 Ctrl+Z 撤销。",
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
        reload_requested = pyqtSignal()

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self.setObjectName("TelemetryCard")
            outer = QVBoxLayout(self)
            outer.setContentsMargins(12, 10, 12, 10)
            outer.setSpacing(6)

            top_row = QHBoxLayout()
            title_lbl = QLabel("📡 传感器与窄带噪声遥测 (IMX492 Sensor & Sky Noise Telemetry)")
            title_lbl.setStyleSheet("font-weight: 700; color: #38bdf8; font-size: 12px;")
            top_row.addWidget(title_lbl)
            top_row.addStretch(1)

            self.filter_badge = QLabel("—")
            self.filter_badge.setObjectName("FilterBadge")
            top_row.addWidget(self.filter_badge)

            self.reload_btn = QPushButton("🔄 刷新图像 (Reload)")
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
                (2, 2, "extra", "噪声抑制比 / Noise Reduction:"),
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
            self, ctx: Any, use_gpu: bool = True, extra_text: str = "IMX492 Shot + HCG Read + RTS Model"
        ) -> None:
            fields = format_telemetry_fields(ctx, use_gpu=use_gpu)
            self.filter_badge.setText(fields["filter"])
            self._vals["camera"].setText(fields["camera"])
            self._vals["bin_gain"].setText(fields["bin_gain"])
            self._vals["state"].setText(fields["state"])
            self._vals["bg_noise"].setText(fields["bg_noise"])
            self._vals["gpu"].setText(fields["gpu"])
            self._vals["extra"].setText(extra_text)

    class FloatSliderRow(QWidget):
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

    class NoiseXConfigPanel(QWidget):
        """Embeddable NoiseXTerminator Parameter & Preset Panel (used standalone & in Suite Tab 3)."""

        params_changed = pyqtSignal()

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self._applying_preset = False
            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(8)

            # 1. Presets
            preset_box = QGroupBox("🎯 ASI294MM Pro 窄带降噪预设 (Narrowband Denoise Presets)")
            p_lay = QHBoxLayout(preset_box)
            p_lay.addWidget(QLabel("快速预设 / Preset:"))
            self.preset_combo = QComboBox()
            for title in NOISEX_PRESETS:
                self.preset_combo.addItem(title)
            self.preset_combo.addItem(CUSTOM_PRESET_LABEL)
            self.preset_combo.setCurrentText("通用均衡默认降噪 (Universal Balanced Denoise)")

            self.auto_preset_btn = QPushButton("✨ 按滤镜推荐 (Auto Match)")
            self.auto_preset_btn.setToolTip("根据当前图像通道与窄带滤镜自动推荐最佳降噪与暗部保护参数")

            p_lay.addWidget(self.preset_combo, 1)
            p_lay.addWidget(self.auto_preset_btn)
            root.addWidget(preset_box)

            # 2. Core Denoise & Faint Shell Detail Controls
            dn_box = QGroupBox("◈ 传感器噪声抑制与极弱暗部纹理保护 (Denoise & Faint Nebula Detail)")
            d_lay = QVBoxLayout(dn_box)
            self.row_denoise = FloatSliderRow(
                "明度/单通道降噪 / Luma Denoise:",
                0.00,
                1.00,
                0.82,
                step=0.01,
                tooltip="控制背景散粒噪声与对齐空间相关颗粒的抹除比例 (0.00=不改明度仅除彩噪，0.80~0.92=深度净底)",
            )
            d_lay.addWidget(self.row_denoise)

            self.row_detail = FloatSliderRow(
                "暗部微结构保护 / Detail Guard:",
                0.00,
                1.00,
                0.24,
                step=0.01,
                tooltip="基于局部信噪比门控 (SNR Gate) 保护星系尘埃带、极弱 OIII 外壳与 SII 激波细丝不被涂抹",
            )
            d_lay.addWidget(self.row_detail)

            self.row_chroma_denoise = FloatSliderRow(
                "RGB 彩噪专项抑制 / Chroma Denoise:",
                0.00,
                1.00,
                0.68,
                step=0.01,
                tooltip="针对 3 通道 RGB / OSC 图像在联动 MTF 的 Rec.709 Y/Cb/Cr 空间强力消除红绿蓝背景彩斑，100% 保持明度锐度与恒星 B-V 色彩 (单通道图自动跳过)",
            )
            d_lay.addWidget(self.row_chroma_denoise)
            root.addWidget(dn_box)

            # 3. IMX492 Sensor Physics Conditioning
            phy_box = QGroupBox("🔬 IMX492 窄带物理先验与热噪点清理 (Sensor Physics & RTS Clean)")
            f_lay = QVBoxLayout(phy_box)

            flt_row = QHBoxLayout()
            flt_row.addWidget(QLabel("滤镜量子效率模型 / Filter Profile:"))
            self.filter_combo = QComboBox()
            for fc in FILTER_CHOICES:
                self.filter_combo.addItem(fc)
            self.filter_combo.setCurrentText("Auto")
            self.filter_combo.setToolTip(
                "Auto 将自动读取 FITS 头 FILTER 关键字并匹配 Sony IMX492 在 500.7nm / 656.3nm / 672.4nm 的量子效率噪声先验"
            )
            flt_row.addWidget(self.filter_combo, 1)
            f_lay.addLayout(flt_row)

            self.chk_nb_model = QCheckBox("窄带弱信号降噪 NarrowbandNet（Ha、OIII、SII）")
            self.chk_nb_model.setChecked(True)
            self.chk_nb_model.setToolTip(
                "无 FILTER 头时请选择对应窄带或 Narrowband。取消勾选可使用旧版 FieldNet 对比。"
            )
            f_lay.addWidget(self.chk_nb_model)
            self.chk_rts_clean = QCheckBox(
                "启用 ASI294MM Pro (IMX492) RTS 随机电报暖噪点预清理 (RTS Warm-Pixel Pre-Filter)"
            )
            self.chk_rts_clean.setChecked(True)
            self.chk_rts_clean.setToolTip(
                "专门消除 IMX492 传感器在长曝光窄带堆栈后残余的孤立 RTS 闪烁暖像素斑点，同时无损绕过真实针尖微星"
            )
            f_lay.addWidget(self.chk_rts_clean)
            root.addWidget(phy_box)

            # 4. Tiling & GPU Engine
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

            self.preset_combo.currentTextChanged.connect(self._on_preset_selected)
            for sig in (
                self.row_denoise.value_changed,
                self.row_detail.value_changed,
                self.row_chroma_denoise.value_changed,
                self.filter_combo.currentTextChanged,
                self.chk_nb_model.toggled,
                self.chk_rts_clean.toggled,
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
            cfg = NOISEX_PRESETS.get(canon)
            if not cfg:
                return
            self._applying_preset = True
            try:
                self.row_denoise.set_value(float(cfg["denoise"]))
                self.row_detail.set_value(float(cfg["detail"]))
                self.row_chroma_denoise.set_value(float(cfg.get("chroma_denoise", 0.65)))
                self.filter_combo.setCurrentText(str(cfg["filter_override"]))
                self.chk_rts_clean.setChecked(bool(cfg["hot_pixel_rts_clean"]))
            finally:
                self._applying_preset = False
            self.params_changed.emit()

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

            title = recommend_noisex_preset_for_context(ctx)
            disp = title if self.preset_combo.findText(title) >= 0 else localized_preset_label(title, "en")
            self.preset_combo.setCurrentText(disp)
            return disp

        def get_params(self) -> "NoiseXParams":
            _require_sc_backend()
            return NoiseXParams(
                adaptive=True,
                denoise=self.row_denoise.value(),
                detail=self.row_detail.value(),
                chroma_denoise=self.row_chroma_denoise.value(),
                filter_override=self.filter_combo.currentText(),
                narrowband_model=self.chk_nb_model.isChecked(),
                hot_pixel_rts_clean=self.chk_rts_clean.isChecked(),
                tile_size=int(self.tile_combo.currentText()),
                overlap=int(self.overlap_combo.currentText()),
                use_gpu=self.chk_use_gpu.isChecked(),
            )

        def summary_text(self) -> str:
            p = self.get_params()
            return (
                f"Denoise {p.denoise:.2f} | Detail {p.detail:.2f} | "
                f"Chroma {p.chroma_denoise:.2f} | Filter={p.filter_override}"
            )

    class NoiseXWorker(QThread):
        progress = pyqtSignal(str, float)
        finished_ok = pyqtSignal(object, dict, float)
        cancelled = pyqtSignal()
        failed = pyqtSignal(str, str)

        def __init__(
            self,
            image: np.ndarray,
            params: "NoiseXParams",
            fits_ctx: Any,
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            self._image = image
            self._params = params
            self._fits_ctx = fits_ctx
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
                res, info = run_noisex(
                    self._image,
                    params=self._params,
                    fits_ctx=self._fits_ctx,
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

    class NoiseXMainWindow(QMainWindow):
        def __init__(self, siril: Any) -> None:
            super().__init__()
            self.siril = siril
            self._dark_theme = detect_siril_dark_theme(siril)
            self.orig_pixels: Optional[np.ndarray] = None
            self.viewport_pixels: Optional[np.ndarray] = None
            self.keywords: Any = None
            self.fits_ctx: Any = None
            self.noise_stat_text: str = "IMX492 Shot + HCG Read + RTS Model"
            self.preview_active: bool = False
            self._worker: Optional[NoiseXWorker] = None
            self._worker_mode: str = "full"
            self._roi_paste_box: Optional[Tuple[int, int, int, int]] = None
            self._roi_trim_box: Optional[Tuple[int, int, int, int]] = None
            self._last_pipe_prog_t: float = 0.0

            self.setWindowTitle(
                f"SC NoiseXTerminator v{VERSION} — 窄带传感器物理感知 AI 降噪 (ASI294MM Pro Optimized)"
            )
            self.setMinimumWidth(680)

            central = QWidget()
            central.setObjectName("RootWidget")
            self.setCentralWidget(central)
            layout = QVBoxLayout(central)
            layout.setContentsMargins(14, 12, 14, 12)
            layout.setSpacing(10)

            hdr = QHBoxLayout()
            title_col = QVBoxLayout()
            title_col.setSpacing(2)
            t_lbl = QLabel("◈ SC NoiseXTerminator — 窄带传感器物理感知 AI 降噪")
            t_lbl.setObjectName("TitleBanner")
            sub_lbl = QLabel(
                "Sony IMX492 QE & Gain-120 HCG Noise Model + Faint OIII/SII Shell Preservation"
            )
            sub_lbl.setObjectName("SubtitleBanner")
            title_col.addWidget(t_lbl)
            title_col.addWidget(sub_lbl)
            hdr.addLayout(title_col, 1)

            self.theme_btn = QPushButton("🌙 暗黑" if self._dark_theme else "☀️ 明亮")
            self.theme_btn.setFixedWidth(84)
            self.theme_btn.clicked.connect(self._toggle_theme)
            hdr.addWidget(self.theme_btn)
            layout.addLayout(hdr)

            self.telemetry = TelemetryCardWidget()
            self.telemetry.reload_requested.connect(self._reload_from_siril)
            layout.addWidget(self.telemetry)

            self.panel = NoiseXConfigPanel()
            self.panel.auto_preset_btn.clicked.connect(self._apply_auto_preset)
            self.panel.chk_use_gpu.toggled.connect(self._refresh_telemetry_labels)
            layout.addWidget(self.panel)

            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("就绪 / Ready")
            layout.addWidget(self.progress_bar)

            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)
            self.btn_preview = QPushButton("🔍 预览选区 (Preview ROI)")
            self.btn_preview.setObjectName("PreviewBtn")
            self.btn_reset_preview = QPushButton("↩ 恢复原图 (Reset Preview)")
            self.btn_reset_preview.setEnabled(False)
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
                extra_text=self.noise_stat_text,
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
            pixels = self.siril.get_image_pixeldata()
            self.orig_pixels = pixels.copy()
            self.viewport_pixels = pixels.copy()
            self.preview_active = False
            self.btn_reset_preview.setEnabled(False)

            self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
            self.noise_stat_text = "IMX492 Shot + HCG Read + RTS Model"
            if initial:
                self.panel.apply_recommended_for_context(self.fits_ctx)
            self._refresh_telemetry_labels()
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("图像已就绪 / FITS Image Ready")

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

            self._worker_mode = "roi"
            self._roi_paste_box = (x0, y0, w, h)
            self._roi_trim_box = trim_box
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(
                f"正在预览选区降噪 ({raw_sel[2]}×{raw_sel[3]})... / Previewing ROI..."
            )

            self._worker = NoiseXWorker(padded_crop, self.panel.get_params(), self.fits_ctx, parent=self)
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
                    self.siril.log("[SC NoiseXTerminator] 已恢复预览前原图。", s.LogColor.BLUE)
            except Exception as exc:
                if not silent:
                    QMessageBox.warning(self, "恢复原图失败", f"无法写回 Siril 图像缓冲区:\n{exc}")

        def _start_full_apply(self) -> None:
            if self.orig_pixels is None or not self.siril.is_image_loaded():
                QMessageBox.warning(self, "未加载图像", "请先在 Siril 中打开一幅 FITS 图像。")
                return

            self._worker_mode = "full"
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("正在执行全图深空降噪... / Running Full Image NoiseX...")

            self._worker = NoiseXWorker(
                self.orig_pixels.copy(), self.panel.get_params(), self.fits_ctx, parent=self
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
                        f"选区降噪预览已更新 ({w}×{h}, {elapsed:.2f}s) — 点击 [恢复原图] 闪烁对比"
                    )
                    self.siril.log(
                        f"[SC NoiseXTerminator] 选区 ROI 降噪预览已叠加 ({w}×{h}, {elapsed:.2f}s)",
                        s.LogColor.BLUE,
                    )
                else:
                    old_sig = float(getattr(self.fits_ctx, "bg_sigma", 0.0))
                    with self.siril.image_lock():
                        if self.preview_active and self.orig_pixels is not None:
                            self.siril.set_image_pixeldata(self.orig_pixels)
                        self.siril.undo_save_state(UNDO_LABEL)
                        self.siril.set_image_pixeldata(result)

                    self.orig_pixels = result.copy()
                    self.viewport_pixels = result.copy()
                    self.preview_active = False
                    self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
                    new_sig = float(getattr(self.fits_ctx, "bg_sigma", 0.0))
                    if old_sig > 1e-9:
                        pct_red = max(0.0, (1.0 - new_sig / old_sig) * 100.0)
                        self.noise_stat_text = f"σ_bg -{pct_red:.1f}% ({old_sig:.5f} → {new_sig:.5f})"
                    self._refresh_telemetry_labels()
                    self.progress_bar.setValue(100)
                    self.progress_bar.setFormat(
                        f"✅ 全图降噪完成 ({elapsed:.2f}s) — 已保存 Siril 撤销点 (Ctrl+Z)"
                    )
                    self.siril.log(
                        f"[SC NoiseXTerminator] 全图降噪完成 ({elapsed:.2f}s | σ_bg {old_sig:.6f} -> {new_sig:.6f})!",
                        s.LogColor.GREEN,
                    )
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "写入 Siril 失败",
                    f"无法将处理结果写入 Siril:\n{exc}",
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
            self.siril.log("[SC NoiseXTerminator] 用户已取消处理。", s.LogColor.SALMON)

        def _on_worker_failed(self, err_msg: str, tb_str: str) -> None:
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            self._set_busy_ui(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("❌ 处理出错 / Error")
            self.siril.log(f"[SC NoiseXTerminator] Error: {err_msg}", s.LogColor.RED)
            QMessageBox.critical(
                self,
                "SC NoiseXTerminator 错误",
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
        "NoiseXConfigPanel": NoiseXConfigPanel,
        "NoiseXWorker": NoiseXWorker,
        "NoiseXMainWindow": NoiseXMainWindow,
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
        initial_tab=2,
        standalone_fits_path=standalone_fits_path,
        lang=None if lang in (None, "auto") else lang,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    has_pipe = bool(os.getenv("MY_PIPE") or os.getenv("MY_SOCKET"))

    if args.gui and not has_pipe:
        return launch_siril_gui(None, standalone_fits_path=args.input, lang=args.lang)

    if (args.input or args.output) or not has_pipe:
        if not args.input and not args.output:
            parser.print_help()
            print(
                "\n[提示 / Tip] 在 Siril 1.4 菜单 [脚本 -> SC_Astro_Studio] 中点击即可启动 NebulaGlass AI Studio 图形界面；\n"
                "桌面独立启动 GUI: python SC_Astro_Studio.py --tool noisex --gui [--input <in.fit>]\n"
                "独立命令行批处理: python SC_Astro_Studio.py --tool noisex --input <in.fit> --output <out.fit>"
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
