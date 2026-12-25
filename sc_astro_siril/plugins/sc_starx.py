#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""
SC StarXTerminator — Narrowband Non-Negative AI Star Removal for Siril 1.4.6
============================================================================
Flux-conserving stellar separation for linear & stretched Ha / OIII / SII / SHO / HOO
narrowband images, with HII knot & compact nebula core protection, large OIII halo
context, and automatic star-layer FITS export (`stars_<stem>.fit`).

Execution Modes:
  1. Siril 1.4.6 Interactive PyQt6 GUI (Scripts Menu -> SC_Astro_Studio)
  2. Siril 1.4.6 Headless / pyscript CLI:
       pyscript SC_Astro_Studio.py --tool starx --apply --generate-stars --protect-hii-knots 0.60
  3. Standalone FITS Batch CLI (when MY_PIPE is not set or --input/--output given):
       python SC_Astro_Studio.py --tool starx --input in.fit --output starless.fit --stars-output stars.fit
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
        StarXParams,
        get_device_info,
        get_models_dir,
        run_starx,
    )
    _SC_IMPORT_ERROR: Optional[Exception] = None
except Exception as _exc:
    FITSContext = Any  # type: ignore
    StarXParams = None  # type: ignore
    analyze_fits_context = None  # type: ignore
    get_device_info = None  # type: ignore
    get_models_dir = None  # type: ignore
    run_starx = None  # type: ignore
    _SC_IMPORT_ERROR = _exc

VERSION = "1.0.0"
UNDO_LABEL = "SC StarXTerminator NB"  # <= 70 bytes required by sirilpy

# ---------------------------------------------------------------------------
# Narrowband Presets Tailored for ZWO ASI294MM Pro
# ---------------------------------------------------------------------------
STARX_PRESETS: Dict[str, Dict[str, Any]] = {
    "线性窄带无损去星 (Linear Narrowband + Save Stars)": {
        "aliases": ("linear", "default", "universal", "sho", "hoo"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.85,
        "protect_hii_knots": 0.22,
        "filter_override": "Auto",
    },
    "Ha 656nm 亮星云脊净星+消偏心鬼影 (Ha Bright Curtain & Ghost)": {
        "aliases": ("ha", "ha_curtain", "horsehead", "pdr"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.90,
        "protect_hii_knots": 0.12,
        "filter_override": "Ha",
    },
    "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)": {
        "aliases": ("oiii", "halo", "large_halo"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 1.00,
        "protect_hii_knots": 0.28,
        "filter_override": "OIII",
    },
    "SII 672nm 弱信噪底噪基座保护 (SII Tight-Pedestal Safe)": {
        "aliases": ("sii", "sii_safe", "low_snr"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.82,
        "protect_hii_knots": 0.20,
        "filter_override": "SII",
    },
    "宽带 R 红通道去红巨星晕+护星系核 (Broadband R Red 640nm)": {
        "aliases": ("r", "red"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.80,
        "protect_hii_knots": 0.34,
        "filter_override": "R",
    },
    "宽带 G 绿通道高密银河星场剥离 (Broadband G Green 532nm)": {
        "aliases": ("g", "green"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.74,
        "protect_hii_knots": 0.22,
        "filter_override": "G",
    },
    "宽带 B 蓝通道肥星色散晕强剥离 (Broadband B Blue 450nm)": {
        "aliases": ("b", "blue"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.95,
        "protect_hii_knots": 0.24,
        "filter_override": "B",
    },
    "宽带 RGB / L 合成图三通道协同去星 (RGB / L Coherent)": {
        "aliases": ("rgb", "l", "lum", "luminance"),
        "generate_stars": True,
        "unscreen_stars": False,
        "large_overlap": True,
        "halo_suppression": 0.88,
        "protect_hii_knots": 0.30,
        "filter_override": "RGB",
    },
    "已拉伸图像反滤色去星 (Stretched Unscreen Stars)": {
        "aliases": ("stretched", "unscreen", "nonlinear"),
        "generate_stars": True,
        "unscreen_stars": True,
        "large_overlap": True,
        "halo_suppression": 0.85,
        "protect_hii_knots": 0.25,
        "filter_override": "Auto",
    },
}

# 9-Row StarX Per-Channel Reference Matrix displayed inside Studio UI:
# (band_key, ch_label, v_halo, v_guard, mode_str, note_txt, preset_title)
STARX_CHANNEL_REFERENCE_GUIDE = [
    ("Universal", "通用均衡默认", "0.85", "0.22", "Linear", "单图通用全感受野无痕去星基线", "线性窄带无损去星 (Linear Narrowband + Save Stars)"),
    ("Ha", "Ha (656nm)", "0.90", "0.12", "Linear", "扫净亮星云幕压缩星+消偏心反射盘", "Ha 656nm 亮星云脊净星+消偏心鬼影 (Ha Bright Curtain & Ghost)"),
    ("OIII", "OIII (501nm)", "1.00", "0.28", "Linear", "强剥双层干涉滤镜大光晕+护行星状壳", "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)"),
    ("SII", "SII (672nm)", "0.82", "0.20", "Linear", "低光子窄基座防黑点+保留激波细丝", "SII 672nm 弱信噪底噪基座保护 (SII Tight-Pedestal Safe)"),
    ("R", "R 红 (640nm)", "0.80", "0.34", "Linear", "剥离饱和红巨星散射裙+护河外旋臂核", "宽带 R 红通道去红巨星晕+护星系核 (Broadband R Red 640nm)"),
    ("G", "G 绿 (532nm)", "0.74", "0.22", "Linear", "高密银河微星云团与粘连双星分离", "宽带 G 绿通道高密银河星场剥离 (Broadband G Green 532nm)"),
    ("B", "B 蓝 (450nm)", "0.95", "0.24", "Linear", "强消大气色散肥星裙与 OB 蓝星瑞利晕", "宽带 B 蓝通道肥星色散晕强剥离 (Broadband B Blue 450nm)"),
    ("RGB", "RGB / L 合成", "0.88", "0.30", "Linear", "三通道星晕联动消蓝圈+完整保反射云", "宽带 RGB / L 合成图三通道协同去星 (RGB / L Coherent)"),
    ("SHO", "已拉伸反滤色", "0.85", "0.25", "Unscreen", "适合已做直方图/GHS拉伸图的反滤色拆星", "已拉伸图像反滤色去星 (Stretched Unscreen Stars)"),
]

CUSTOM_PRESET_LABEL = "自定义参数 (Custom Parameters)"


def _require_sc_backend() -> None:
    if _SC_IMPORT_ERROR is not None or StarXParams is None or run_starx is None:
        raise RuntimeError(
            f"无法加载 sc_astro_siril 核心包 (Failed to import sc_astro_siril): {_SC_IMPORT_ERROR}"
        )


def resolve_starx_preset(name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    key = name.strip().lower()
    for title, cfg in STARX_PRESETS.items():
        if key == title.lower() or key in cfg.get("aliases", ()):
            return title, cfg
    return None


def recommend_starx_preset_for_context(ctx: Any) -> str:
    is_lin = bool(getattr(ctx, "is_linear", True))
    band = str(getattr(ctx, "channel_band", getattr(ctx, "filter_name", "Broadband"))).upper()
    flt = str(getattr(ctx, "filter_name", "Broadband")).upper()
    key = band if band not in ("BROADBAND", "UNIVERSAL", "") else flt
    if not is_lin:
        return "已拉伸图像反滤色去星 (Stretched Unscreen Stars)"
    if key == "HA":
        return "Ha 656nm 亮星云脊净星+消偏心鬼影 (Ha Bright Curtain & Ghost)"
    if key == "OIII":
        return "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)"
    if key == "SII":
        return "SII 672nm 弱信噪底噪基座保护 (SII Tight-Pedestal Safe)"
    if key == "R":
        return "宽带 R 红通道去红巨星晕+护星系核 (Broadband R Red 640nm)"
    if key == "G":
        return "宽带 G 绿通道高密银河星场剥离 (Broadband G Green 532nm)"
    if key == "B":
        return "宽带 B 蓝通道肥星色散晕强剥离 (Broadband B Blue 450nm)"
    if key in ("RGB", "L"):
        return "宽带 RGB / L 合成图三通道协同去星 (RGB / L Coherent)"
    return "线性窄带无损去星 (Linear Narrowband + Save Stars)"


def compute_siril_stars_filepath(
    siril: Any, image_filename: Optional[str] = None, custom_path: Optional[str] = None
) -> Tuple[str, str]:
    """
    Computes `(stars_filepath, stem)` inside `siril.get_siril_wd()` named `stars_<stem>.fit`.
    """
    if custom_path and custom_path.strip():
        p = Path(custom_path.strip())
        return str(p), p.stem

    wd = ""
    if siril is not None:
        try:
            wd = siril.get_siril_wd() or ""
        except Exception:
            wd = ""
    if not wd:
        wd = os.getcwd()

    fn = image_filename
    if not fn and siril is not None:
        try:
            fn = siril.get_image_filename()
        except Exception:
            fn = None

    if fn and str(fn).strip():
        stem = Path(str(fn).strip()).stem
        while stem.lower().endswith((".fit", ".fits", ".fts")):
            stem = Path(stem).stem
    else:
        stem = "siril_image"

    if not stem:
        stem = "siril_image"

    stars_path = Path(wd) / f"stars_{stem}.fit"
    return str(stars_path), stem


def save_siril_star_layer(
    siril: Any,
    stars_data: np.ndarray,
    header_str: Optional[str],
    stars_filepath: str,
    unscreen_stars: bool = False,
    recombined: bool = False,
) -> str:
    """
    Saves extracted star layer via `siril.save_image_file(stars_data, header=header_str, filename=...)`
    with automatic fallback to `astropy.io.fits.writeto` when `header_str` is empty or path > 255 bytes.
    Logs saved path in GREEN to Siril console.
    """
    out_path = Path(stars_filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_path = str(out_path)
    arr = np.ascontiguousarray(stars_data)

    saved_via_siril = False
    if (
        siril is not None
        and header_str
        and isinstance(header_str, str)
        and header_str.strip()
        and len(final_path.encode("utf-8")) <= 255
    ):
        try:
            saved_via_siril = bool(
                siril.save_image_file(arr, header=header_str, filename=final_path)
            )
        except Exception:
            saved_via_siril = False

    if not saved_via_siril or not out_path.is_file():
        from astropy.io import fits

        hdr = None
        if header_str and isinstance(header_str, str) and header_str.strip():
            try:
                hdr = fits.Header.fromstring(header_str, sep="\n")
            except Exception:
                hdr = None
        if hdr is None:
            hdr = fits.Header()
        try:
            mode_str = "unscreen" if unscreen_stars else "linear_subtract"
            hdr.add_history(f"SC StarXTerminator NB v{VERSION} star layer ({mode_str})")
        except Exception:
            pass
        fits.writeto(final_path, arr, header=hdr, overwrite=True)

    if siril is not None and s is not None:
        stem = out_path.stem
        siril.log(
            f"[SC StarXTerminator] 独立星点图像已保存 (Star layer saved): {final_path}",
            s.LogColor.GREEN,
        )
        pm_expr = (
            f"~((~$T)*(~{stem}))" if unscreen_stars else f"$T + {stem}"
        )
        siril.log(
            ("[SC Astro] 当前图已回叠。导出的星点层保持原强度，请勿重复相加。"
             if recombined else f"[SC Astro] Siril PixelMath 可在无星图上使用 {pm_expr}"),
            s.LogColor.BLUE,
        )

    return final_path


# ---------------------------------------------------------------------------
# Self-Contained Theme, Telemetry & Exact ROI Utilities
# ---------------------------------------------------------------------------
def build_siril_stylesheet(dark: bool = True) -> str:
    if dark:
        return """
        QMainWindow, QDialog, QWidget#RootWidget {
            background-color: #1b1e24; color: #e2e8f0;
            font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 12px;
        }
        QWidget {
            color: #e2e8f0; font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 12px;
        }
        QFrame#TelemetryCard {
            background-color: #222730; border: 1px solid #334155;
            border-left: 3px solid #38bdf8; border-radius: 8px;
        }
        QGroupBox {
            background-color: #22262f; border: 1px solid #303744;
            border-radius: 8px; margin-top: 10px;
            padding: 12px 10px 10px 10px; font-weight: 600; color: #7dd3fc;
        }
        QGroupBox::title {
            subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #38bdf8;
        }
        QLabel#TitleBanner { font-size: 15px; font-weight: 700; color: #f8fafc; }
        QLabel#SubtitleBanner { font-size: 11px; color: #94a3b8; }
        QLabel#TelemetryKey { font-size: 11px; color: #94a3b8; }
        QLabel#TelemetryVal {
            font-family: "Consolas", "JetBrains Mono", monospace;
            font-size: 12px; font-weight: 600; color: #f1f5f9;
        }
        QLabel#FilterBadge {
            background-color: #0c4a6e; color: #7dd3fc; border: 1px solid #0284c7;
            border-radius: 5px; padding: 2px 8px; font-weight: 700; font-family: "Consolas", monospace;
        }
        QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
            background-color: #15181e; color: #f1f5f9; border: 1px solid #3b4454;
            border-radius: 5px; padding: 4px 8px; min-height: 22px;
        }
        QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {
            border-color: #38bdf8;
        }
        QComboBox::drop-down { border: none; width: 22px; }
        QComboBox QAbstractItemView {
            background-color: #1e232b; color: #f1f5f9;
            selection-background-color: #0369a1; border: 1px solid #38bdf8;
        }
        QSlider::groove:horizontal {
            border: 1px solid #2d3544; height: 6px; background: #14171c; border-radius: 3px;
        }
        QSlider::sub-page:horizontal {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #38bdf8);
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #f8fafc; border: 2px solid #38bdf8;
            width: 14px; margin: -5px 0; border-radius: 8px;
        }
        QSlider::handle:horizontal:hover { background: #38bdf8; }
        QCheckBox { spacing: 7px; color: #e2e8f0; }
        QCheckBox::indicator {
            width: 16px; height: 16px; border-radius: 4px;
            border: 1px solid #475569; background-color: #15181e;
        }
        QCheckBox::indicator:checked { background-color: #0284c7; border-color: #38bdf8; }
        QPushButton {
            background-color: #28303d; color: #e2e8f0; border: 1px solid #3d485c;
            border-radius: 6px; padding: 6px 14px; font-weight: 600;
        }
        QPushButton:hover { background-color: #323c4c; border-color: #38bdf8; }
        QPushButton:disabled {
            background-color: #1e222a; color: #64748b; border-color: #2a303c;
        }
        QPushButton#PreviewBtn {
            background-color: #422c0a; color: #fcd34d; border: 1px solid #d97706;
        }
        QPushButton#PreviewBtn:hover { background-color: #5c3d0e; border-color: #fbbf24; }
        QPushButton#ApplyBtn {
            background-color: #0369a1; color: #ffffff; border: 1px solid #38bdf8; font-weight: 700;
        }
        QPushButton#ApplyBtn:hover { background-color: #0284c7; border-color: #7dd3fc; }
        QPushButton#CancelBtn {
            background-color: #4c1d24; color: #fca5a5; border: 1px solid #dc2626;
        }
        QPushButton#CancelBtn:hover { background-color: #69232d; border-color: #f87171; }
        QProgressBar {
            background-color: #14171d; border: 1px solid #303744; border-radius: 6px;
            text-align: center; color: #f8fafc; font-weight: 600; min-height: 18px;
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
            font-family: "Consolas", monospace; font-size: 12px; font-weight: 600; color: #0f172a;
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
    orig_pixels: np.ndarray, x0: int, y0: int, w: int, h: int, pad: int = 80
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
        prog="SC_Astro_Studio.py --tool starx",
        description="SC StarXTerminator — Narrowband Non-Negative AI Star Removal for Siril 1.4.6",
    )
    p.add_argument("--input", "-i", type=str, default=None, help="Standalone input FITS path")
    p.add_argument("--output", "-o", type=str, default=None, help="Standalone starless output FITS path")
    p.add_argument(
        "--stars-output",
        "--stars_output",
        dest="stars_output",
        type=str,
        default=None,
        help="Output FITS path for extracted star layer (defaults to stars_<stem>.fit)",
    )
    p.add_argument("--apply", action="store_true", help="Run headlessly inside Siril on loaded image")
    p.add_argument("--gui", action="store_true", help="Force interactive PyQt6 GUI")
    p.add_argument(
        "--lang",
        choices=("auto", "en", "zh"),
        default="auto",
        help="UI language: auto (OS/saved preference), en (English), or zh (Chinese)",
    )
    p.add_argument("--preset", type=str, default=None, help="Preset alias (linear, oiii, stretched)")
    p.add_argument(
        "--generate-stars",
        "--generate_stars",
        dest="generate_stars",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--no-generate-stars",
        "--no_generate_stars",
        "--no-stars",
        dest="generate_stars",
        action="store_false",
    )
    p.add_argument(
        "--unscreen-stars",
        "--unscreen_stars",
        "--unscreen",
        dest="unscreen_stars",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--linear-subtract",
        "--no-unscreen-stars",
        dest="unscreen_stars",
        action="store_false",
    )
    p.add_argument(
        "--large-overlap",
        "--large_overlap",
        dest="large_overlap",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--no-large-overlap",
        "--no_large_overlap",
        dest="large_overlap",
        action="store_false",
    )
    p.add_argument(
        "--protect-hii-knots",
        "--protect_hii_knots",
        dest="protect_hii_knots",
        type=float,
        default=None,
    )
    p.add_argument(
        "--halo-suppression",
        "--halo_suppression",
        dest="halo_suppression",
        type=float,
        default=None,
    )
    p.add_argument(
        "--filter",
        "--channel",
        dest="filter_override",
        type=str,
        default=None,
        help="Channel strategy override: Auto, Ha, OIII, SII, R, G, B, L, RGB, SHO, HOO",
    )
    p.add_argument("--tile-size", "--tile_size", dest="tile_size", type=int, default=None)
    p.add_argument("--use-gpu", "--use_gpu", dest="use_gpu", action="store_true", default=None)
    p.add_argument("--cpu", "--no-gpu", "--no_gpu", dest="use_gpu", action="store_false")
    p.add_argument("--recombine", action="store_true", default=None, help="Output the recomposed image")
    p.add_argument("--shrink-strength", type=float, default=None, help="0 = full stars, 1 = maximum reduction")

    return p


def params_from_cli_args(args: argparse.Namespace) -> "StarXParams":
    _require_sc_backend()
    params = StarXParams(adaptive=True)
    if args.preset:
        matched = resolve_starx_preset(args.preset)
        if matched is None:
            valid = ", ".join(STARX_PRESETS.keys())
            raise ValueError(f"未知预设 (Unknown preset) '{args.preset}'. 可选: {valid}")
        _, cfg = matched
        for k, v in cfg.items():
            if k != "aliases" and hasattr(params, k):
                setattr(params, k, v)

    if args.generate_stars is not None:
        params.generate_stars = bool(args.generate_stars)
    if args.unscreen_stars is not None:
        params.unscreen_stars = bool(args.unscreen_stars)
    if args.large_overlap is not None:
        params.large_overlap = bool(args.large_overlap)
    if args.protect_hii_knots is not None:
        params.protect_hii_knots = float(np.clip(args.protect_hii_knots, 0.0, 1.0))
    if getattr(args, "halo_suppression", None) is not None:
        params.halo_suppression = float(np.clip(args.halo_suppression, 0.0, 1.0))
    if getattr(args, "filter_override", None):
        params.filter_override = str(args.filter_override).strip()
    if args.tile_size is not None:
        params.tile_size = max(128, int(args.tile_size))
    if args.use_gpu is not None:
        params.use_gpu = bool(args.use_gpu)
    params.recombine = bool(args.recombine)
    if args.shrink_strength is not None:
        if not 0 <= args.shrink_strength <= 1:
            raise ValueError("--shrink-strength must be in [0, 1]")
        params.shrink_strength = args.shrink_strength
    return params


def has_cli_action_flags(args: argparse.Namespace) -> bool:
    keys = (
        "input",
        "output",
        "stars_output",
        "preset",
        "generate_stars",
        "unscreen_stars",
        "large_overlap",
        "protect_hii_knots",
        "halo_suppression",
        "recombine", "shrink_strength",
        "filter_override",
        "tile_size",
        "use_gpu",
    )
    return bool(args.apply or any(getattr(args, k, None) is not None for k in keys))


def run_standalone_cli(args: argparse.Namespace) -> int:
    _require_sc_backend()
    if not args.input or not args.output:
        print(
            "Error: Standalone FITS CLI requires both --input <in.fit> and --output <starless.fit>.",
            file=sys.stderr,
        )
        return 2

    t0 = time.perf_counter()
    pixels, header, meta = load_fits_file(args.input)
    ctx = analyze_fits_context(pixels, header_dict=dict(header))
    params = params_from_cli_args(args)

    print(
        f"[SC StarXTerminator] Input: {args.input} ({pixels.shape}, {pixels.dtype}) | "
        f"Sensor: {ctx.camera} | Filter: {ctx.filter_name} | Linear: {ctx.is_linear}"
    )

    def _prog(msg: str, frac: float) -> None:
        pct = int(round(np.clip(frac, 0.0, 1.0) * 100))
        print(f"\r  [{pct:3d}%] {msg:<60}", end="", flush=True)

    starless, stars_data, _ = run_starx(pixels, params=params, fits_ctx=ctx, progress_cb=_prog)
    print()

    out_starless = np.transpose(starless, (1, 2, 0)) if meta.get("transposed_hwc") else starless
    note = (
        f"SC Astro StarX recombine={params.recombine} shrink={params.shrink_strength} "
        f"(unscreen={params.unscreen_stars}, "
        f"hii_protect={params.protect_hii_knots:.2f})"
    )
    save_fits_file(args.output, out_starless, header=header, history_note=note)

    stars_path_str = None
    if params.generate_stars and stars_data is not None:
        if args.stars_output:
            stars_path_str = args.stars_output
        else:
            out_p = Path(args.output)
            in_stem = Path(args.input).stem
            ext = out_p.suffix or ".fit"
            stars_path_str = str(out_p.parent / f"stars_{in_stem}{ext}")
        out_stars = np.transpose(stars_data, (1, 2, 0)) if meta.get("transposed_hwc") else stars_data
        save_fits_file(
            stars_path_str,
            out_stars,
            header=header,
            history_note=f"SC StarXTerminator NB v{VERSION}: extracted star layer",
        )

    dt = time.perf_counter() - t0
    print(f"[SC Astro] Saved {'recombined' if params.recombine else 'starless'} -> {args.output} ({dt:.2f}s)")
    if stars_path_str:
        print(f"[SC StarXTerminator] Saved Stars    -> {stars_path_str}")
    return 0


def run_siril_headless(siril: Any, args: argparse.Namespace) -> int:
    _require_sc_backend()
    if not siril.is_image_loaded():
        siril.log(
            "[SC StarXTerminator] 未加载图像，请先在 Siril 中打开 FITS 图像 (No image loaded).",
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

    pixels = siril.get_image_pixeldata()
    ctx = analyze_fits_context(pixels, keywords=keywords)
    params = params_from_cli_args(args)

    siril.log(
        f"[SC StarXTerminator] 开始无损星点剥离 | {ctx.camera} | {ctx.filter_name} | "
        f"generate_stars={params.generate_stars}, unscreen={params.unscreen_stars}, "
        f"hii_protect={params.protect_hii_knots:.2f}",
        s.LogColor.BLUE,
    )

    def _prog(msg: str, frac: float) -> None:
        try:
            siril.update_progress(msg, float(np.clip(frac, 0.0, 1.0)))
        except Exception:
            pass

    try:
        starless, stars_data, _ = run_starx(pixels, params=params, fits_ctx=ctx, progress_cb=_prog)
        with siril.image_lock():
            siril.undo_save_state(UNDO_LABEL)
            siril.set_image_pixeldata(starless)

        if params.generate_stars and stars_data is not None:
            stars_filepath, _ = compute_siril_stars_filepath(
                siril, image_filename=filename, custom_path=args.stars_output
            )
            save_siril_star_layer(
                siril,
                stars_data,
                header_str=header_str,
                stars_filepath=stars_filepath,
                unscreen_stars=params.unscreen_stars,
                recombined=params.recombine,
            )

        dt = time.perf_counter() - t0
        siril.log(
            f"[SC Astro] {'缩星回叠' if params.recombine else '星云分离'}完成 ({dt:.2f}s)，支持 Ctrl+Z 撤销。",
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
        QFileDialog,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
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
            title_lbl = QLabel("📡 传感器与星点剥离遥测 (FITS & Stellar Flux Separation Telemetry)")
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
                (2, 2, "extra", "星点层输出 / Star Layer Output:"),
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
            self, ctx: Any, use_gpu: bool = True, extra_text: str = "stars_<stem>.fit (Flux-Conserved)"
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

    class StarXConfigPanel(QWidget):
        """Embeddable StarXTerminator Parameter & Preset Panel (used standalone & in Suite Tab 2)."""

        params_changed = pyqtSignal()

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self._applying_preset = False
            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(8)

            # 1. Presets
            preset_box = QGroupBox("🎯 ASI294MM Pro 窄带去星预设 (Narrowband Star Removal Presets)")
            p_lay = QHBoxLayout(preset_box)
            p_lay.addWidget(QLabel("快速预设 / Preset:"))
            self.preset_combo = QComboBox()
            for title in STARX_PRESETS:
                self.preset_combo.addItem(title)
            self.preset_combo.addItem(CUSTOM_PRESET_LABEL)
            self.preset_combo.setCurrentText("线性窄带无损去星 (Linear Narrowband + Save Stars)")

            self.auto_preset_btn = QPushButton("✨ 按状态推荐 (Auto Match)")
            self.auto_preset_btn.setToolTip("根据线性/非线性状态与窄带滤镜通道自动切换最佳星点剥离模式")

            p_lay.addWidget(self.preset_combo, 1)
            p_lay.addWidget(self.auto_preset_btn)
            root.addWidget(preset_box)

            # 2. Star Layer Export & Math Mode
            star_box = QGroupBox("★ 星点层无损导出与通量分解方程 (Star Layer Export & Flux Math)")
            s_lay = QVBoxLayout(star_box)

            self.chk_generate_stars = QCheckBox(
                "生成并自动保存独立星点 FITS 文件 (Generate & Save Star Image: stars_<stem>.fit)"
            )
            self.chk_generate_stars.setChecked(True)
            self.chk_generate_stars.setToolTip(
                "自动将剥离出的星点图像保存到当前 Siril 工作目录，便于后期在 PixelMath 中单独调色并无损合星"
            )
            s_lay.addWidget(self.chk_generate_stars)

            path_row = QHBoxLayout()
            path_row.addWidget(QLabel("星点保存路径 / Stars FITS:"))
            self.stars_path_edit = QLineEdit()
            self.stars_path_edit.setPlaceholderText("自动保存至 Siril 工作目录: stars_<stem>.fit")
            self.browse_stars_btn = QPushButton("浏览...")
            self.browse_stars_btn.setFixedWidth(72)
            self.browse_stars_btn.clicked.connect(self._browse_stars_path)
            path_row.addWidget(self.stars_path_edit, 1)
            path_row.addWidget(self.browse_stars_btn)
            s_lay.addLayout(path_row)

            self.chk_unscreen = QCheckBox(
                "非线性反滤色星点剥离 (Unscreen Stars — 仅用于已拉伸图像；线性 FITS 请保持关闭以严格守恒光子通量)"
            )
            self.chk_unscreen.setChecked(False)
            self.chk_unscreen.setToolTip(
                "关闭: S = I - N (线性光子通量严格守恒, PixelMath: $T + stars);\n"
                "开启: S = (I - N)/(1 - N) (反滤色模式, 适合已做直方图/GHS拉伸图像, PixelMath: ~((~$T)*(~stars)))"
            )
            s_lay.addWidget(self.chk_unscreen)

            self.chk_recombine = QCheckBox("预览和应用缩星回叠图")
            self.row_shrink = FloatSliderRow("缩星强度", 0., 1., .65, step=.01)
            self.row_shrink.setEnabled(False)
            self.chk_recombine.toggled.connect(self.row_shrink.setEnabled)

            s_lay.addWidget(self.chk_recombine)
            s_lay.addWidget(self.row_shrink)
            root.addWidget(star_box)

            # 3. 6-Channel Wavelength Strategy, Giant Ghost-Halo Envelope & Anisotropic Filament Guard
            hii_box = QGroupBox("🌌 六通道波长模型、大光晕鬼影消除与细丝保护 (6-Channel Halo & Structure)")
            h_lay = QVBoxLayout(hii_box)

            ch_row = QHBoxLayout()
            self.lbl_filter_override = QLabel("通道波长策略 / Channel Band:")
            self.filter_combo = QComboBox()
            for f_opt in ("Auto", "Universal", "Ha", "OIII", "SII", "R", "G", "B", "L", "RGB", "SHO", "HOO"):
                self.filter_combo.addItem(f_opt)
            self.filter_combo.setCurrentText("Auto")
            ch_row.addWidget(self.lbl_filter_override)
            ch_row.addWidget(self.filter_combo, 1)
            h_lay.addLayout(ch_row)

            self.chk_large_overlap = QCheckBox(
                "启用 512px 全感受野大重叠与偏心干涉鬼影盘包络剥离 (Large Overlap + Ghost Envelope)"
            )
            self.chk_large_overlap.setChecked(True)
            h_lay.addWidget(self.chk_large_overlap)

            self.row_halo_suppression = FloatSliderRow(
                "大光晕与干涉鬼影消除 (Halo Clean):",
                0.00,
                1.00,
                0.85,
                step=0.01,
                tooltip="按实测亮星径向轮廓减去平滑的外晕分量。反射星云附近建议适当调低。",
            )
            h_lay.addWidget(self.row_halo_suppression)

            self.row_protect_hii = FloatSliderRow(
                "细丝与星系旋臂保护 (Filament Guard):",
                0.00,
                1.00,
                0.22,
                step=0.01,
                tooltip="基于结构张量各向异性相干度，仅保护拉长电离锋/HH喷流/星系旋臂，绝不把亮星云上的圆星误判保留",
            )
            h_lay.addWidget(self.row_protect_hii)
            root.addWidget(hii_box)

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
            root.addWidget(eng_box)

            self.preset_combo.currentTextChanged.connect(self._on_preset_selected)
            self.chk_generate_stars.toggled.connect(self._sync_star_path_enabled)

            self.chk_recombine.toggled.connect(lambda _: self.params_changed.emit())
            self.row_shrink.value_changed.connect(lambda _: self.params_changed.emit())
            for sig in (
                self.chk_generate_stars.toggled,
                self.chk_unscreen.toggled,
                self.filter_combo.currentTextChanged,
                self.chk_large_overlap.toggled,
                self.row_halo_suppression.value_changed,
                self.row_protect_hii.value_changed,
                self.chk_use_gpu.toggled,
                self.tile_combo.currentTextChanged,
            ):
                sig.connect(self._mark_custom_and_emit)

        def _browse_stars_path(self) -> None:
            cur = self.stars_path_edit.text().strip() or "stars_image.fit"
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "选择独立星点层保存路径 / Save Star Layer FITS",
                cur,
                "FITS Images (*.fit *.fits *.fts)",
            )
            if chosen:
                self.stars_path_edit.setText(chosen)

        def _sync_star_path_enabled(self) -> None:
            en = self.chk_generate_stars.isChecked()
            self.stars_path_edit.setEnabled(en)
            self.browse_stars_btn.setEnabled(en)

        def set_default_stars_path_hint(self, path_str: str) -> None:
            self.stars_path_edit.setPlaceholderText(path_str)

        def custom_stars_path(self) -> Optional[str]:
            txt = self.stars_path_edit.text().strip()
            return txt if txt else None

        def _on_preset_selected(self, text: str) -> None:
            from sc_astro_siril.i18n import canonical_preset_key

            canon = canonical_preset_key(text)
            if self._applying_preset or canon == CUSTOM_PRESET_LABEL:
                return
            cfg = STARX_PRESETS.get(canon)
            if not cfg:
                return
            self._applying_preset = True
            try:
                self.chk_generate_stars.setChecked(bool(cfg["generate_stars"]))
                self.chk_unscreen.setChecked(bool(cfg["unscreen_stars"]))
                self.chk_large_overlap.setChecked(bool(cfg["large_overlap"]))
                self.row_halo_suppression.set_value(float(cfg.get("halo_suppression", 0.85)))
                self.row_protect_hii.set_value(float(cfg["protect_hii_knots"]))
                fov = str(cfg.get("filter_override", "Auto"))
                if self.filter_combo.findText(fov) >= 0:
                    self.filter_combo.setCurrentText(fov)
                self._sync_star_path_enabled()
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

            title = recommend_starx_preset_for_context(ctx)
            disp = title if self.preset_combo.findText(title) >= 0 else localized_preset_label(title, "en")
            self.preset_combo.setCurrentText(disp)
            return disp

        def get_params(self) -> "StarXParams":
            _require_sc_backend()
            return StarXParams(
                adaptive=True,
                recombine=self.chk_recombine.isChecked(),
                shrink_strength=self.row_shrink.value(),
                generate_stars=self.chk_generate_stars.isChecked(),
                unscreen_stars=self.chk_unscreen.isChecked(),
                large_overlap=self.chk_large_overlap.isChecked(),
                protect_hii_knots=self.row_protect_hii.value(),
                halo_suppression=self.row_halo_suppression.value(),
                filter_override=self.filter_combo.currentText(),
                tile_size=int(self.tile_combo.currentText()),
                use_gpu=self.chk_use_gpu.isChecked(),
            )

        def summary_text(self) -> str:
            p = self.get_params()
            mode = "Unscreen" if p.unscreen_stars else "Linear I-N"
            save_tag = "Save Stars ON" if p.generate_stars else "No Star File"
            output = f"Recompose {p.shrink_strength:.0%}" if p.recombine else "Starless"
            return f"{mode} | {p.filter_override} | Halo {p.halo_suppression:.2f} | {output} | {save_tag}"

    class StarXWorker(QThread):
        progress = pyqtSignal(str, float)
        finished_ok = pyqtSignal(object, object, dict, float)
        cancelled = pyqtSignal()
        failed = pyqtSignal(str, str)

        def __init__(
            self,
            image: np.ndarray,
            params: "StarXParams",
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
                starless, stars_arr, info = run_starx(
                    self._image,
                    params=self._params,
                    fits_ctx=self._fits_ctx,
                    progress_cb=self._on_prog,
                    cancel_cb=self._is_cancelled,
                )
                if self._cancel_flag or (isinstance(info, dict) and info.get("cancelled")):
                    self.cancelled.emit()
                    return
                self.finished_ok.emit(
                    starless,
                    stars_arr,
                    info if isinstance(info, dict) else {},
                    time.perf_counter() - t0,
                )
            except Exception as exc:
                if self._cancel_flag or "cancel" in str(exc).lower():
                    self.cancelled.emit()
                else:
                    self.failed.emit(str(exc), traceback.format_exc())

    class StarXMainWindow(QMainWindow):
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
            self.star_target_text: str = "stars_<stem>.fit"
            self.preview_active: bool = False
            self._worker: Optional[StarXWorker] = None
            self._worker_mode: str = "full"
            self._active_params: Optional["StarXParams"] = None
            self._roi_paste_box: Optional[Tuple[int, int, int, int]] = None
            self._roi_trim_box: Optional[Tuple[int, int, int, int]] = None
            self._last_pipe_prog_t: float = 0.0

            self.setWindowTitle(
                f"SC StarXTerminator v{VERSION} — 窄带无损星点剥离与星层保存 (ASI294MM Pro Optimized)"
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
            t_lbl = QLabel("★ SC StarXTerminator — 窄带无损星点剥离与星层保存")
            t_lbl.setObjectName("TitleBanner")
            sub_lbl = QLabel(
                "Flux-Conserving Stellar Separation, OIII Large-Halo Context & HII Knot Protection"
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

            self.panel = StarXConfigPanel()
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
            self.btn_preview = QPushButton("🔍 预览选区去星 (Preview ROI)")
            self.btn_preview.setObjectName("PreviewBtn")
            self.btn_reset_preview = QPushButton("↩ 恢复原图 (Reset Preview)")
            self.btn_reset_preview.setEnabled(False)
            self.btn_cancel = QPushButton("⏹ 取消 (Cancel)")
            self.btn_cancel.setObjectName("CancelBtn")
            self.btn_cancel.setEnabled(False)
            self.btn_apply = QPushButton("🚀 应用全图去星 (Apply to Siril)")
            self.btn_apply.setObjectName("ApplyBtn")
            self.btn_apply.setMinimumWidth(185)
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
                extra_text=self.star_target_text,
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

            self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
            default_stars_path, _ = compute_siril_stars_filepath(self.siril, self.filename)
            self.panel.set_default_stars_path_hint(default_stars_path)
            self.star_target_text = Path(default_stars_path).name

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
            padded_crop, trim_box = extract_padded_roi(self.orig_pixels, x0, y0, w, h, pad=80)

            params = self.panel.get_params()
            # During ROI preview we don't need to write stars_<stem>.fit to disk
            roi_params = StarXParams(
                generate_stars=False,
                unscreen_stars=params.unscreen_stars,
                large_overlap=params.large_overlap,
                protect_hii_knots=params.protect_hii_knots,
                tile_size=params.tile_size,
                use_gpu=params.use_gpu,
            )

            self._worker_mode = "roi"
            self._active_params = roi_params
            self._roi_paste_box = (x0, y0, w, h)
            self._roi_trim_box = trim_box
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(
                f"正在预览选区去星 ({raw_sel[2]}×{raw_sel[3]})... / Previewing Starless ROI..."
            )

            self._worker = StarXWorker(padded_crop, roi_params, self.fits_ctx, parent=self)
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
                    self.progress_bar.setFormat("已恢复含星原图 / Original Starry Image Restored")
                    self.siril.log("[SC StarXTerminator] 已恢复预览前含星原图。", s.LogColor.BLUE)
            except Exception as exc:
                if not silent:
                    QMessageBox.warning(self, "恢复原图失败", f"无法写回 Siril 图像缓冲区:\n{exc}")

        def _start_full_apply(self) -> None:
            if self.orig_pixels is None or not self.siril.is_image_loaded():
                QMessageBox.warning(self, "未加载图像", "请先在 Siril 中打开一幅 FITS 图像。")
                return

            params = self.panel.get_params()
            self._worker_mode = "full"
            self._active_params = params
            self._set_busy_ui(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("正在执行全图无损去星... / Running Full Image StarX...")

            self._worker = StarXWorker(self.orig_pixels.copy(), params, self.fits_ctx, parent=self)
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

        def _on_worker_finished(
            self, starless: Any, stars_data: Any, info: dict, elapsed: float
        ) -> None:
            try:
                self.siril.reset_progress()
            except Exception:
                pass

            try:
                if self._worker_mode == "roi" and self._roi_paste_box and self._roi_trim_box:
                    x0, y0, w, h = self._roi_paste_box
                    ix0, iy0, ix1, iy1 = self._roi_trim_box
                    roi_res = starless[..., iy0:iy1, ix0:ix1]
                    preview_buf = self.orig_pixels.copy()
                    preview_buf[..., y0 : y0 + h, x0 : x0 + w] = roi_res
                    with self.siril.image_lock():
                        self.siril.set_image_pixeldata(preview_buf)
                    self.viewport_pixels = preview_buf
                    self.preview_active = True
                    self.progress_bar.setValue(100)
                    self.progress_bar.setFormat(
                        f"选区去星预览已更新 ({w}×{h}, {elapsed:.2f}s) — 点击 [恢复原图] 闪烁对比"
                    )
                    self.siril.log(
                        f"[SC StarXTerminator] 选区 ROI 去星预览已叠加 ({w}×{h}, {elapsed:.2f}s)",
                        s.LogColor.BLUE,
                    )
                else:
                    with self.siril.image_lock():
                        if self.preview_active and self.orig_pixels is not None:
                            self.siril.set_image_pixeldata(self.orig_pixels)
                        self.siril.undo_save_state(UNDO_LABEL)
                        self.siril.set_image_pixeldata(starless)

                    saved_star_msg = ""
                    params = self._active_params or self.panel.get_params()
                    if params.generate_stars and stars_data is not None:
                        stars_fp, _ = compute_siril_stars_filepath(
                            self.siril,
                            image_filename=self.filename,
                            custom_path=self.panel.custom_stars_path(),
                        )
                        saved_fp = save_siril_star_layer(
                            self.siril,
                            stars_data,
                            header_str=self.header_str,
                            stars_filepath=stars_fp,
                            unscreen_stars=params.unscreen_stars,
                        )
                        self.star_target_text = f"Saved: {Path(saved_fp).name}"
                        saved_star_msg = f" | 星点已保存: {Path(saved_fp).name}"

                    self.orig_pixels = starless.copy()
                    self.viewport_pixels = starless.copy()
                    self.preview_active = False
                    self.fits_ctx = analyze_fits_context(self.orig_pixels, keywords=self.keywords)
                    self._refresh_telemetry_labels()
                    self.progress_bar.setValue(100)
                    self.progress_bar.setFormat(
                        f"✅ 全图无损去星完成 ({elapsed:.2f}s){saved_star_msg} — 可按 Ctrl+Z 撤销"
                    )
                    self.siril.log(
                        f"[SC StarXTerminator] 全图无损去星完成 ({elapsed:.2f}s)! 可按 Ctrl+Z 撤销。",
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
            self.siril.log("[SC StarXTerminator] 用户已取消处理。", s.LogColor.SALMON)

        def _on_worker_failed(self, err_msg: str, tb_str: str) -> None:
            try:
                self.siril.reset_progress()
            except Exception:
                pass
            self._set_busy_ui(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("❌ 处理出错 / Error")
            self.siril.log(f"[SC StarXTerminator] Error: {err_msg}", s.LogColor.RED)
            QMessageBox.critical(
                self,
                "SC StarXTerminator 错误",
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
        "StarXConfigPanel": StarXConfigPanel,
        "StarXWorker": StarXWorker,
        "StarXMainWindow": StarXMainWindow,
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
        initial_tab=1,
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
                "桌面独立启动 GUI: python SC_Astro_Studio.py --tool starx --gui [--input <in.fit>]\n"
                "独立命令行批处理: python SC_Astro_Studio.py --tool starx --input <in.fit> --output <starless.fit> [--stars-output <stars.fit>]"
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
