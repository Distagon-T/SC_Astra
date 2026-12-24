# -*- coding: utf-8 -*-
"""
NebulaGlass Studio UI — Modern Astronomical AI Workstation Interface for Siril 1.4.x
====================================================================================
Replaces the dated, utilitarian legacy gray dialog aesthetic with a
purpose-built, Retina/HiDPI-crisp astrophotography workstation featuring:
  1. Interactive Before/After Draggable Curtain Split-Screen Viewport (`SplitCompareViewport`)
     with non-destructive Auto-STF linear screen stretch, Blink compare, and live dual
     `3×` nearest-neighbor pixel-peeping magnifier callout.
  2. Live 72-bin Logarithmic Astronomical Histogram Sparkline & Wavelength-Coded Sensor HUD
     (`Ha 656.3nm` Crimson, `OIII 500.7nm` Cyan-Teal, `SII 672.4nm` Amber, `SHO` Gold).
  3. Dynamic Hardware Accelerator Badge (`Apple M1/M2/M3/M4 Metal MPS / CoreML ANE` & `NVIDIA CUDA FP16`).
  4. Segmented Glass Navigation Rail, One-Click Filter Preset Chips, Visual 3-Node Pipeline Graph,
     and 3 Studio Themes (`🌌 深空黑曜石 Obsidian`, `🔴 暗夜红光护眼 Night-Vision`, `☀️ 极简浅色 Daylight`).
"""

from __future__ import annotations

import math
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .mtf_tiling import mtf_stretch
from .batch_runner import (
    BATCH_CHANNEL_CHOICES,
    BATCH_CHANNEL_LABELS,
    BatchJobItem,
    build_batch_plan,
    channel_profile_params,
    discover_batch_fits_files,
    execute_batch_jobs,
)
from .i18n import (
    CHANNEL_REFERENCE_GUIDE_EN,
    NOISEX_CHANNEL_REFERENCE_GUIDE_EN,
    STARX_CHANNEL_REFERENCE_GUIDE_EN,
    canonical_preset_key,
    localized_preset_label,
    resolve_initial_language,
    save_language_preference,
    tr,
)
from .processors import (
    BlurXParams,
    NoiseXParams,
    StarXParams,
    plan_field_stages, recompose_image,
    _restore_image_format,
    get_device_info,
    run_blurx,
    run_noisex,
    run_starx,
)
from .sensor_physics import FITSContext, analyze_fits_context
from .field_joint import compose, measure_field

# Cross-platform UI font stack: crisp on macOS Retina (PingFang SC / SF Pro) & Windows HiDPI (YaHei UI + Symbol/Emoji)
FONT_STACK_UI = '"PingFang SC", "SF Pro Display", "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "Segoe UI Symbol", "Segoe UI Emoji", "Apple Color Emoji", sans-serif'
FONT_STACK_MONO = '"SF Mono", "JetBrains Mono", "Cascadia Mono", "Consolas", "Menlo", "Segoe UI Symbol", monospace'

_ACTIVE_STUDIO_WINDOW: Any = None


def _siril_quoted_path(path: str) -> str:
    """Quote a filesystem path for Siril `cmd('load', ...)` parsing (Windows & macOS safe)."""
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _parse_fits_header_string(header_str: Optional[str]) -> Any:
    """Parse a raw FITS header string returned by Siril into an `astropy.io.fits.Header`."""
    if not header_str or not isinstance(header_str, str) or not header_str.strip():
        return None
    try:
        from astropy.io import fits

        return fits.Header.fromstring(header_str, sep="\n")
    except Exception:
        return None


def _normalize_siril_array(arr: np.ndarray) -> np.ndarray:
    """Ensure contiguous float32/uint16 array accepted by Siril `set_image_pixeldata()` & FITS I/O."""
    out = np.asarray(arr)
    if out.dtype == np.uint16:
        return np.ascontiguousarray(out, dtype=np.uint16)
    return np.ascontiguousarray(out, dtype=np.float32)


def get_accelerator_checkbox_label(lang: str = "zh") -> str:
    """Return platform-aware GPU toggle label (Apple Silicon M-series vs NVIDIA CUDA vs DirectML)."""
    info = get_device_info(use_gpu=True)
    dev = str(info.get("device", "cpu")).lower()
    name = str(info.get("name", "")).replace("NVIDIA GeForce ", "").strip()
    if lang == "en":
        if dev == "mps" or (sys.platform == "darwin" and dev in ("coreml", "cpu")):
            return f"★ Enable Apple Silicon Metal Acceleration ({name})" if "Apple" in name else "★ Enable Apple Silicon Metal / CoreML"
        if dev == "coreml":
            return f"★ Enable CoreML Neural Engine ({name})"
        if dev == "cuda":
            return f"✦ Enable CUDA FP16 Acceleration ({name})"
        if dev == "dml":
            return "✦ Enable DirectML GPU Acceleration"
        return "✦ Enable GPU / Neural Hardware Acceleration"
    if dev == "mps" or (sys.platform == "darwin" and dev in ("coreml", "cpu")):
        return f"★ 启用 Apple M芯片硬件加速 ({name})" if "Apple" in name else "★ 启用 Apple Silicon Metal / CoreML 加速"
    if dev == "coreml":
        return f"★ 启用 CoreML 神经网络引擎 ({name})"
    if dev == "cuda":
        return f"✦ 启用 CUDA FP16 加速 ({name})"
    if dev == "dml":
        return "✦ 启用 DirectML GPU 硬件加速"
    return "✦ 启用 GPU / 神经网络硬件加速 (可用时自动激活)"


def filter_accent_colors(filter_name: str, theme: str = "obsidian") -> Tuple[str, str]:
    """Return `(fg_hex, bg_hex)` tailored to narrowband & broadband L/R/G/B/RGB wavelengths."""
    if theme == "night_red":
        return "#ff6b7a", "#320810"
    fn = str(filter_name or "Broadband").upper()
    if fn == "HA":
        return "#ff5c7c", "#3b1020"  # H-alpha 656.28nm deep crimson
    if fn == "OIII":
        return "#00f5d4", "#07363a"  # [OIII] 500.7nm doubly-ionized teal
    if fn == "SII":
        return "#ffb703", "#3a2505"  # [SII] 672.4nm sulfur amber
    if fn in ("SHO", "HOO"):
        return "#a78bfa", "#241646"  # Hubble / Bicolor violet-gold
    if fn == "L":
        return "#e2e8f0", "#1e293b"  # Luminance crisp silver-white
    if fn == "R":
        return "#fb7185", "#3f121d"  # Broadband Red 640nm ruby
    if fn == "G":
        return "#4ade80", "#0b3320"  # Broadband Green 532nm emerald
    if fn == "B":
        return "#60a5fa", "#10254a"  # Broadband Blue 450nm sapphire
    if fn in ("RGB", "UNIVERSAL", "BROADBAND"):
        return "#38bdf8", "#0c2d48"  # Universal / Polychromatic sky-cyan
    return "#38bdf8", "#0c2d48"


def build_nebula_glass_stylesheet(theme: str = "obsidian") -> str:
    """Generate complete PyQt6 QSS for `obsidian`, `night_red`, or `daylight` studio themes."""
    if theme == "night_red":
        p = {
            "bg": "#0a0305",
            "panel": "#130609",
            "card": "#1a080d",
            "input": "#0e0406",
            "border": "#3b1219",
            "border_hi": "#ff3b4e",
            "text": "#ffd6da",
            "muted": "#b86b75",
            "accent": "#ff3b4e",
            "accent2": "#d91e36",
            "accent_soft": "#2e0a10",
            "btn": "#240b10",
            "btn_hover": "#361018",
            "apply_bg": "#b81428",
            "apply_hi": "#db1a32",
            "prev_bg": "#380d14",
            "prev_fg": "#ff8fa0",
        }
    elif theme == "daylight":
        p = {
            "bg": "#f1f5f9",
            "panel": "#ffffff",
            "card": "#f8fafc",
            "input": "#ffffff",
            "border": "#cbd5e1",
            "border_hi": "#0284c7",
            "text": "#0f172a",
            "muted": "#64748b",
            "accent": "#0284c7",
            "accent2": "#4f46e5",
            "accent_soft": "#e0f2fe",
            "btn": "#e2e8f0",
            "btn_hover": "#cbd5e1",
            "apply_bg": "#0284c7",
            "apply_hi": "#0369a1",
            "prev_bg": "#fef3c7",
            "prev_fg": "#b45309",
        }
    else:  # "obsidian" (Default Deep-Space Glass)
        p = {
            "bg": "#090d16",
            "panel": "#0f1624",
            "card": "#131c2e",
            "input": "#0a101c",
            "border": "#22314d",
            "border_hi": "#00e5ff",
            "text": "#ecf3ff",
            "muted": "#8ba1c4",
            "accent": "#00e5ff",
            "accent2": "#7c4dff",
            "accent_soft": "#102a42",
            "btn": "#172238",
            "btn_hover": "#20304f",
            "apply_bg": "#0077b6",
            "apply_hi": "#0096c7",
            "prev_bg": "#152b38",
            "prev_fg": "#5ef2ff",
        }

    return f"""
    QMainWindow, QDialog, QWidget#StudioRoot {{
        background-color: {p['bg']};
        color: {p['text']};
        font-family: {FONT_STACK_UI};
        font-size: 12px;
    }}
    QWidget {{
        color: {p['text']};
        font-family: {FONT_STACK_UI};
        font-size: 12px;
    }}
    QFrame#HeaderBar {{
        background-color: {p['panel']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}
    QFrame#GlassCard {{
        background-color: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 11px;
    }}
    QGroupBox {{
        background-color: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        margin-top: 10px;
        padding: 13px 10px 10px 10px;
        font-weight: 700;
        color: {p['accent']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 11px;
        padding: 0 6px;
        color: {p['accent']};
    }}
    QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget, QStackedWidget {{
        background-color: {p['bg']};
        border: none;
    }}
    QScrollBar:vertical {{
        background: {p['bg']};
        width: 8px;
        margin: 2px 0;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['border']};
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p['border_hi']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['panel']};
        color: {p['text']};
        selection-background-color: {p['apply_bg']};
        border: 1px solid {p['border_hi']};
    }}
    QTableWidget {{
        background-color: {p['input']};
        color: {p['text']};
        gridline-color: {p['border']};
        border: 1px solid {p['border']};
        border-radius: 7px;
        selection-background-color: {p['accent_soft']};
    }}
    QHeaderView::section {{
        background-color: {p['panel']};
        color: {p['accent']};
        border: none;
        border-bottom: 1px solid {p['border']};
        padding: 5px 6px;
        font-weight: 700;
        font-size: 11px;
    }}
    QFrame#ViewportFrame {{
        background-color: {p['panel']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}
    QFrame#NavRail {{
        background-color: {p['input']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}
    QLabel#StudioTitle {{
        font-size: 16px;
        font-weight: 800;
        color: {p['text']};
    }}
    QLabel#StudioSub {{
        font-size: 11px;
        color: {p['muted']};
    }}
    QLabel#SectionTitle {{
        font-size: 12px;
        font-weight: 700;
        color: {p['accent']};
    }}
    QLabel#MetricKey {{
        font-size: 10px;
        color: {p['muted']};
    }}
    QLabel#MetricVal {{
        font-family: {FONT_STACK_MONO};
        font-size: 12px;
        font-weight: 700;
        color: {p['text']};
    }}
    QLabel#DeviceBadge {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['border_hi']};
        border-radius: 6px;
        padding: 3px 9px;
        font-family: {FONT_STACK_MONO};
        font-size: 11px;
        font-weight: 700;
    }}
    QPushButton {{
        background-color: {p['btn']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 7px;
        padding: 6px 12px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {p['btn_hover']};
        border-color: {p['border_hi']};
    }}
    QPushButton:disabled {{
        background-color: {p['input']};
        color: {p['muted']};
        border-color: {p['border']};
    }}
    QPushButton#NavPill {{
        background-color: transparent;
        border: none;
        border-radius: 7px;
        padding: 7px 10px;
        font-weight: 700;
        color: {p['muted']};
    }}
    QPushButton#NavPill:hover {{
        color: {p['text']};
        background-color: {p['btn']};
    }}
    QPushButton#NavPill:checked {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['border_hi']};
    }}
    QPushButton#PresetChip {{
        background-color: {p['input']};
        color: {p['muted']};
        border: 1px solid {p['border']};
        border-radius: 13px;
        padding: 4px 11px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#PresetChip:hover {{
        color: {p['text']};
        border-color: {p['border_hi']};
    }}
    QPushButton#PresetChip:checked {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['border_hi']};
        font-weight: 700;
    }}
    QPushButton#PreviewActionBtn {{
        background-color: {p['prev_bg']};
        color: {p['prev_fg']};
        border: 1px solid {p['border_hi']};
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 700;
    }}
    QPushButton#PreviewActionBtn:hover {{
        background-color: {p['btn_hover']};
    }}
    QPushButton#ApplyActionBtn {{
        background-color: {p['apply_bg']};
        color: #ffffff;
        border: 1px solid {p['border_hi']};
        border-radius: 8px;
        padding: 8px 20px;
        font-size: 13px;
        font-weight: 800;
    }}
    QPushButton#ApplyActionBtn:hover {{
        background-color: {p['apply_hi']};
    }}
    QPushButton#DangerBtn {{
        background-color: #3b111b;
        color: #fda4af;
        border: 1px solid #e11d48;
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 700;
    }}
    QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
        background-color: {p['input']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 22px;
    }}
    QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
        border-color: {p['border_hi']};
    }}
    QSlider::groove:horizontal {{
        border: none;
        height: 6px;
        background: {p['input']};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p['accent2']}, stop:1 {p['accent']});
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: #ffffff;
        border: 2px solid {p['accent']};
        width: 14px;
        margin: -5px 0;
        border-radius: 8px;
    }}
    QCheckBox {{
        spacing: 7px;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {p['border']};
        background-color: {p['input']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {p['apply_bg']};
        border-color: {p['border_hi']};
    }}
    QProgressBar {{
        background-color: {p['input']};
        border: 1px solid {p['border']};
        border-radius: 7px;
        min-height: 22px;
        text-align: center;
        color: {p['text']};
        font-weight: 700;
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p['accent2']}, stop:1 {p['accent']});
        border-radius: 6px;
    }}
    """


def _prepare_display_rgb_uint8(arr: np.ndarray, apply_stf: bool = True, levels=None) -> np.ndarray:
    """Convert `(H, W)` or `(C, H, W)` or `(H, W, C)` astronomical array into `(H, W, 3)` uint8 for display."""
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        f = a.astype(np.float32) / 65535.0
    elif a.dtype == np.uint8:
        f = a.astype(np.float32) / 255.0
    else:
        f = np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0)
        pmax = float(np.max(f)) if f.size else 1.0
        if levels is not None:
            pmax = levels.setdefault("scale", max(65535., pmax) if pmax > 1.5 else 1.)
        if pmax > 1.5:
            f = f / pmax
        f = np.clip(f, 0.0, 1.0)

    if f.ndim == 2:
        chw = f[np.newaxis, :, :]
    elif f.ndim == 3 and f.shape[0] in (1, 3):
        chw = f
    elif f.ndim == 3 and f.shape[2] in (1, 3):
        chw = np.moveaxis(f, -1, 0)
    else:
        chw = f[:1] if f.ndim == 3 else f[np.newaxis, :, :]

    # Subsample huge >2400px planes for instant 60fps interactive curtain dragging while keeping sharp detail
    _, h, w = chw.shape
    step = max(1, int(max(h, w) // 1600))
    if step > 1:
        chw = chw[:, ::step, ::step]

    if apply_stf and levels is not None:
        # Lock the preview stretch to the original ROI, even as the stars change.
        if "stretch" not in levels:
            sample = chw[:, ::3, ::3]
            med = np.median(sample, axis=(1, 2), keepdims=True)
            mad = np.median(abs(sample-med), axis=(1, 2), keepdims=True)
            black = np.maximum(0., med-2.8*1.4826*mad)
            levels["stretch"] = (black, np.maximum(1.e-7, (med-black)*3.8)) if med.mean() < .14 else None
        if levels["stretch"] is not None:
            black, mid = levels["stretch"]
            signal = np.maximum(0., chw-black)
            chw = signal/(signal+mid)
    elif apply_stf:
        med = float(np.median(chw[:, ::4, ::4]))
        if med < 0.14:
            st, _ = mtf_stretch(chw, target_median=0.21)
            chw = st

    if chw.shape[0] == 1:
        rgb = np.repeat(chw, 3, axis=0)
    else:
        rgb = chw[:3]

    # FITS & Siril pixeldata store row 0 at bottom; flip vertically for screen display to match Siril canvas
    hwc = np.moveaxis(np.clip(rgb[:, ::-1, :], 0.0, 1.0), 0, -1)
    return np.ascontiguousarray(np.clip(hwc * 255.0 + 0.5, 0, 255).astype(np.uint8))


def compute_log_histogram(arr: Optional[np.ndarray], bins: int = 72) -> Optional[np.ndarray]:
    """Compute smooth 72-bin logarithmic stretched histogram in `[0, 1]` for live HUD sparkline."""
    if arr is None or arr.size == 0:
        return None
    flat = np.asarray(arr, dtype=np.float32).ravel()
    stride = max(1, flat.size // 65536)
    sub = np.nan_to_num(flat[::stride], nan=0.0)
    if sub.max() > 1.5:
        sub = sub / max(float(sub.max()), 1e-6)
    sub = np.clip(sub, 0.0, 1.0)
    if float(np.median(sub)) < 0.14:
        sub_2d, _ = mtf_stretch(sub.reshape(1, -1), target_median=0.21)
        sub = sub_2d.ravel()
    counts, _ = np.histogram(sub, bins=bins, range=(0.0, 1.0))
    log_c = np.log1p(counts.astype(np.float32))
    m = float(np.max(log_c))
    return (log_c / m) if m > 0 else log_c


def launch_nebula_glass_studio(
    siril_iface: Any = None,
    initial_tab: int = 3,
    standalone_fits_path: Optional[str] = None,
    initial_theme: Optional[str] = None,
    auto_close_ms: Optional[int] = None,
    screenshot_out_path: Optional[str] = None,
    single_instance: bool = True,
    ipc_server_name: str = "SC_Astro_NebulaGlass_Studio_v4",
    lang: Optional[str] = None,
) -> int:
    """
    Launch the NebulaGlass Studio PyQt6 Workstation (`initial_tab`: 0=BXT, 1=SXT, 2=NXT, 3=1-Click Pipeline).
    Works seamlessly inside Siril 1.4.x (`siril_iface` connected) OR as a standalone desktop FITS app!
    """
    from PyQt6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QColor,
        QFont,
        QImage,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PyQt6.QtNetwork import QLocalServer, QLocalSocket
    from PyQt6.QtWidgets import (
        QApplication,
        QButtonGroup,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QStackedWidget,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    from .plugins import (
        sc_blurx as mod_bxt,
        sc_noisex as mod_nxt,
        sc_starx as mod_sxt,
        sc_suite as mod_suite,
    )

    class HistogramSparkWidget(QWidget):
        """Custom-painted 72-bin logarithmic astronomical histogram sparkline (Before vs After)."""

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self.setMinimumSize(175, 52)
            self.setMaximumHeight(58)
            self._hist_before: Optional[np.ndarray] = None
            self._hist_after: Optional[np.ndarray] = None
            self._theme = "obsidian"
            self._lang = "zh"

        def set_language(self, lang: str) -> None:
            self._lang = "en" if lang == "en" else "zh"
            self.update()

        def set_histograms(
            self,
            h_before: Optional[np.ndarray],
            h_after: Optional[np.ndarray] = None,
            theme: str = "obsidian",
        ) -> None:
            self._hist_before = h_before
            self._hist_after = h_after
            self._theme = theme
            self.update()

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            r = QRectF(1, 1, self.width() - 2, self.height() - 2)

            bg_col = "#0d0406" if self._theme == "night_red" else ("#f1f5f9" if self._theme == "daylight" else "#080d17")
            bd_col = "#3b1219" if self._theme == "night_red" else ("#cbd5e1" if self._theme == "daylight" else "#1e2d47")
            p.fillRect(r, QColor(bg_col))
            p.setPen(QPen(QColor(bd_col), 1.0))
            p.drawRoundedRect(r, 6, 6)

            if self._hist_before is None:
                p.setPen(QColor("#64748b"))
                p.setFont(QFont("Microsoft YaHei UI", 8))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, tr(self._lang, "MTF 直方图待命", "Log MTF Histogram"))
                return

            def _draw_curve(h_arr: np.ndarray, line_hex: str, fill_top_hex: str) -> None:
                n = len(h_arr)
                if n < 2:
                    return
                pad_x, pad_y = 6.0, 6.0
                w_eff = r.width() - 2 * pad_x
                h_eff = r.height() - 2 * pad_y - 8
                base_y = r.bottom() - pad_y

                fill_path = QPainterPath()
                line_path = QPainterPath()
                fill_path.moveTo(r.left() + pad_x, base_y)
                for i, val in enumerate(h_arr):
                    x = r.left() + pad_x + (i / float(n - 1)) * w_eff
                    y = base_y - float(np.clip(val, 0.0, 1.0)) * h_eff
                    if i == 0:
                        line_path.moveTo(x, y)
                    else:
                        line_path.lineTo(x, y)
                    fill_path.lineTo(x, y)
                fill_path.lineTo(r.left() + pad_x + w_eff, base_y)
                fill_path.closeSubpath()

                grad = QLinearGradient(0, r.top(), 0, r.bottom())
                c_top = QColor(fill_top_hex)
                c_top.setAlpha(105)
                c_bot = QColor(fill_top_hex)
                c_bot.setAlpha(8)
                grad.setColorAt(0.0, c_top)
                grad.setColorAt(1.0, c_bot)
                p.fillPath(fill_path, grad)
                p.setPen(QPen(QColor(line_hex), 1.5))
                p.drawPath(line_path)

            c1 = "#ff4d6d" if self._theme == "night_red" else "#38bdf8"
            c2 = "#ffb703" if self._theme == "night_red" else "#00e676"
            _draw_curve(self._hist_before, c1, c1)
            if self._hist_after is not None:
                _draw_curve(self._hist_after, c2, c2)

            p.setPen(QColor("#94a3b8"))
            p.setFont(QFont("Microsoft YaHei UI", 7, QFont.Weight.Bold))
            if self._hist_after is not None:
                lbl = tr(self._lang, "MTF 对数直方图 (绿: AI后)", "Log MTF Histogram (Green: AI)")
            else:
                lbl = tr(self._lang, "MTF 对数直方图 (原片)", "Log MTF Histogram (Input)")
            p.drawText(r.adjusted(7, 3, -6, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, lbl)

    class SplitCompareViewport(QWidget):
        """Interactive Before/After Curtain Split-Screen Astronomical Canvas + 3x Twin Loupe."""

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self.setMinimumSize(460, 410)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.setMouseTracking(True)

            self._raw_before: Optional[np.ndarray] = None
            self._raw_after: Optional[np.ndarray] = None
            self._u8_before: Optional[np.ndarray] = None
            self._u8_after: Optional[np.ndarray] = None
            self._qimg_before: Optional[QImage] = None
            self._qimg_after: Optional[QImage] = None

            self._apply_stf: bool = True
            self._show_loupe: bool = True
            self._blink_before_only: bool = False
            self._split_ratio: float = 0.52
            self._loupe_norm_yx: Tuple[float, float] = (0.42, 0.36)
            self._dragging_split: bool = False
            self._dragging_loupe: bool = False
            self._theme: str = "obsidian"
            self._stage_caption: str = ""
            self._lang: str = "zh"

        def set_language(self, lang: str) -> None:
            self._lang = "en" if lang == "en" else "zh"
            self.update()

        def set_theme(self, theme: str) -> None:
            self._theme = theme
            self.update()

        def set_stf_enabled(self, enabled: bool) -> None:
            self._apply_stf = bool(enabled)
            self._rebuild_qimages()
            self.update()

        def set_loupe_enabled(self, enabled: bool) -> None:
            self._show_loupe = bool(enabled)
            self.update()

        def set_blink_original(self, blink_orig: bool) -> None:
            self._blink_before_only = bool(blink_orig)
            self.update()

        def set_images(
            self,
            before_arr: Optional[np.ndarray],
            after_arr: Optional[np.ndarray] = None,
            stage_caption: str = "",
        ) -> None:
            self._raw_before = before_arr
            self._raw_after = after_arr
            self._stage_caption = stage_caption
            self._rebuild_qimages()
            self.update()

        def _rebuild_qimages(self) -> None:
            levels = {} if self._raw_before is not None and self._raw_after is not None else None
            if self._raw_before is None:
                self._u8_before = None
                self._qimg_before = None
            else:
                u8 = _prepare_display_rgb_uint8(self._raw_before, apply_stf=self._apply_stf, levels=levels)
                self._u8_before = u8
                h, w, _ = u8.shape
                self._qimg_before = QImage(u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

            if self._raw_after is None:
                self._u8_after = None
                self._qimg_after = None
            else:
                u8a = _prepare_display_rgb_uint8(self._raw_after, apply_stf=self._apply_stf, levels=levels)
                self._u8_after = u8a
                h, w, _ = u8a.shape
                self._qimg_after = QImage(u8a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

        def _compute_fit_rect(self) -> QRectF:
            pad = 10.0
            avail_w = max(10.0, self.width() - 2 * pad)
            avail_h = max(10.0, self.height() - 2 * pad)
            if self._qimg_before is None or self._qimg_before.width() <= 0 or self._qimg_before.height() <= 0:
                return QRectF(pad, pad, avail_w, avail_h)
            iw = float(self._qimg_before.width())
            ih = float(self._qimg_before.height())
            scale = min(avail_w / iw, avail_h / ih)
            dw, dh = iw * scale, ih * scale
            return QRectF(pad + (avail_w - dw) * 0.5, pad + (avail_h - dh) * 0.5, dw, dh)

        def mousePressEvent(self, ev: Any) -> None:
            if self._qimg_before is None:
                return
            img_r = self._compute_fit_rect()
            pos = ev.position()
            if not img_r.contains(pos):
                return
            if self._qimg_after is not None and not self._blink_before_only:
                split_x = img_r.left() + self._split_ratio * img_r.width()
                if abs(pos.x() - split_x) <= 22.0 or ev.button() == Qt.MouseButton.LeftButton:
                    if abs(pos.x() - split_x) <= 26.0:
                        self._dragging_split = True
                    else:
                        # Left-click anywhere moves both loupe inspection center & split curtain smoothly
                        self._loupe_norm_yx = (
                            float(np.clip((pos.y() - img_r.top()) / max(img_r.height(), 1.0), 0.08, 0.92)),
                            float(np.clip((pos.x() - img_r.left()) / max(img_r.width(), 1.0), 0.08, 0.92)),
                        )
                        self._dragging_loupe = True
                    self.update()
                    return
            self._loupe_norm_yx = (
                float(np.clip((pos.y() - img_r.top()) / max(img_r.height(), 1.0), 0.08, 0.92)),
                float(np.clip((pos.x() - img_r.left()) / max(img_r.width(), 1.0), 0.08, 0.92)),
            )
            self._dragging_loupe = True
            self.update()

        def mouseMoveEvent(self, ev: Any) -> None:
            if self._qimg_before is None:
                return
            img_r = self._compute_fit_rect()
            pos = ev.position()
            if self._dragging_split and img_r.width() > 1:
                self._split_ratio = float(np.clip((pos.x() - img_r.left()) / img_r.width(), 0.03, 0.97))
                self.update()
            elif self._dragging_loupe and img_r.width() > 1 and img_r.height() > 1:
                self._loupe_norm_yx = (
                    float(np.clip((pos.y() - img_r.top()) / img_r.height(), 0.08, 0.92)),
                    float(np.clip((pos.x() - img_r.left()) / img_r.width(), 0.08, 0.92)),
                )
                self.update()
            elif self._qimg_after is not None and not self._blink_before_only:
                split_x = img_r.left() + self._split_ratio * img_r.width()
                if abs(pos.x() - split_x) <= 16.0 and img_r.top() <= pos.y() <= img_r.bottom():
                    self.setCursor(Qt.CursorShape.SplitHCursor)
                else:
                    self.setCursor(Qt.CursorShape.CrossCursor)

        def mouseReleaseEvent(self, _ev: Any) -> None:
            self._dragging_split = False
            self._dragging_loupe = False

        def paintEvent(self, _ev: Any) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            bg_hex = "#070204" if self._theme == "night_red" else ("#e2e8f0" if self._theme == "daylight" else "#060a12")
            accent_hex = "#ff3b4e" if self._theme == "night_red" else ("#0284c7" if self._theme == "daylight" else "#00e5ff")
            p.fillRect(self.rect(), QColor(bg_hex))

            img_r = self._compute_fit_rect()
            if self._qimg_before is None:
                p.setPen(QPen(QColor("#22314d"), 1.5, Qt.PenStyle.DashLine))
                p.drawRoundedRect(img_r, 10, 10)
                p.setPen(QColor("#8ba1c4"))
                p.setFont(QFont("Microsoft YaHei UI", 12, QFont.Weight.Bold))
                p.drawText(
                    img_r,
                    Qt.AlignmentFlag.AlignCenter,
                    tr(
                        self._lang,
                        "🌌 尚未加载深空 FITS 图像\n\n在 Siril 1.4 中打开 .fit 图像或序列后将自动实时同步\n也可点击右上角「打开 .FIT」加载本地文件处理并保存",
                        "🌌 No Deep-Sky FITS Image Loaded\n\nOpen a .fit image or sequence in Siril 1.4 to auto-sync live,\nor click 'Open .FIT' at top-right to process & save a local file",
                    ),
                )
                return

            has_compare = (self._qimg_after is not None) and (not self._blink_before_only)
            if not has_compare:
                p.drawImage(img_r, self._qimg_before)
            else:
                split_x = img_r.left() + self._split_ratio * img_r.width()
                # Left curtain: BEFORE
                p.save()
                p.setClipRect(QRectF(img_r.left(), img_r.top(), split_x - img_r.left(), img_r.height()))
                p.drawImage(img_r, self._qimg_before)
                p.restore()

                # Right curtain: AFTER
                p.save()
                p.setClipRect(QRectF(split_x, img_r.top(), img_r.right() - split_x, img_r.height()))
                p.drawImage(img_r, self._qimg_after)
                p.restore()

                # Glowing vertical curtain divider & drag pill handle
                p.setPen(QPen(QColor(accent_hex), 2.0))
                p.drawLine(QPointF(split_x, img_r.top()), QPointF(split_x, img_r.bottom()))

                hy = img_r.top() + img_r.height() * 0.5
                h_rect = QRectF(split_x - 20, hy - 14, 40, 28)
                hp = QPainterPath()
                hp.addRoundedRect(h_rect, 14, 14)
                p.fillPath(hp, QColor(10, 16, 28, 232))
                p.setPen(QPen(QColor(accent_hex), 1.8))
                p.drawPath(hp)

                # Vector left/right chevrons inside the curtain drag pill (100% font-independent & Retina crisp)
                chev_pen = QPen(QColor("#ffffff"), 2.0)
                chev_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                chev_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(chev_pen)
                p.drawLine(QPointF(split_x - 6, hy - 4.5), QPointF(split_x - 10.5, hy))
                p.drawLine(QPointF(split_x - 10.5, hy), QPointF(split_x - 6, hy + 4.5))
                p.drawLine(QPointF(split_x + 6, hy - 4.5), QPointF(split_x + 10.5, hy))
                p.drawLine(QPointF(split_x + 10.5, hy), QPointF(split_x + 6, hy + 4.5))

                # Floating corner badges (BEFORE / AFTER)
                b1 = QRectF(img_r.left() + 10, img_r.top() + 10, 128, 24)
                p.fillRect(b1, QColor(9, 13, 22, 208))
                p.setPen(QPen(QColor("#475569"), 1.0))
                p.drawRect(b1)
                p.setPen(QColor("#e2e8f0"))
                p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
                p.drawText(b1, Qt.AlignmentFlag.AlignCenter, tr(self._lang, "‹ 原始输入 BEFORE", "‹ BEFORE (Input)"))

                b2 = QRectF(img_r.right() - 176, img_r.top() + 10, 166, 24)
                p.fillRect(b2, QColor(6, 40, 34, 220) if self._theme != "night_red" else QColor(48, 10, 18, 225))
                after_col = "#00e676" if self._theme != "night_red" else "#ff8fa0"
                p.setPen(QPen(QColor(after_col), 1.0))
                p.drawRect(b2)
                p.setPen(QColor(after_col))
                if self._lang == "en":
                    txt_after = f"AFTER ({self._stage_caption}) ›" if self._stage_caption else "AFTER (AI Result) ›"
                else:
                    txt_after = f"AI 预览 ({self._stage_caption}) ›" if self._stage_caption else "AI 处理后 AFTER ›"
                p.drawText(b2, Qt.AlignmentFlag.AlignCenter, txt_after)

            # Outer subtle frame border
            p.setPen(QPen(QColor("#263858" if self._theme != "night_red" else "#4a121b"), 1.3))
            p.drawRect(img_r)

            # 3x Nearest-Neighbor Pixel-Peeping Loupe Callout
            if self._show_loupe and self._u8_before is not None:
                H, W, _ = self._u8_before.shape
                rsz = max(24, min(64, min(H, W) // 7))
                cy = int(round(self._loupe_norm_yx[0] * H))
                cx = int(round(self._loupe_norm_yx[1] * W))
                ry = max(0, min(H - rsz, cy - rsz // 2))
                rx = max(0, min(W - rsz, cx - rsz // 2))

                # Draw target reticle on main canvas
                sx = img_r.left() + (rx / float(W)) * img_r.width()
                sy = img_r.top() + (ry / float(H)) * img_r.height()
                sw = (rsz / float(W)) * img_r.width()
                sh = (rsz / float(H)) * img_r.height()
                p.setPen(QPen(QColor(accent_hex), 1.5, Qt.PenStyle.DashLine))
                p.drawRect(QRectF(sx, sy, sw, sh))

                box_sz = 114.0
                margin = 10.0
                c_b = np.ascontiguousarray(self._u8_before[ry : ry + rsz, rx : rx + rsz])
                qb = QImage(c_b.data, rsz, rsz, 3 * rsz, QImage.Format.Format_RGB888).copy()
                qb_3x = qb.scaled(int(box_sz), int(box_sz), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation)

                if self._u8_after is not None and self._u8_after.shape == self._u8_before.shape:
                    # Twin side-by-side 3x comparison callout (Before 3x | After 3x)
                    ix1 = img_r.right() - 2 * box_sz - margin - 6
                    iy = img_r.bottom() - box_sz - margin
                    r_l1 = QRectF(ix1, iy, box_sz, box_sz)
                    r_l2 = QRectF(ix1 + box_sz + 6, iy, box_sz, box_sz)

                    c_a = np.ascontiguousarray(self._u8_after[ry : ry + rsz, rx : rx + rsz])
                    qa = QImage(c_a.data, rsz, rsz, 3 * rsz, QImage.Format.Format_RGB888).copy()
                    qa_3x = qa.scaled(int(box_sz), int(box_sz), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation)

                    p.drawImage(r_l1, qb_3x)
                    p.drawImage(r_l2, qa_3x)

                    p.setPen(QPen(QColor("#94a3b8"), 1.8))
                    p.drawRect(r_l1)
                    p.setPen(QPen(QColor("#00e676" if self._theme != "night_red" else "#ff6b7a"), 2.0))
                    p.drawRect(r_l2)

                    p.fillRect(QRectF(r_l1.x(), r_l1.y(), box_sz, 18), QColor(8, 12, 20, 215))
                    p.setPen(QColor("#cbd5e1"))
                    p.setFont(QFont("Microsoft YaHei UI", 7, QFont.Weight.Bold))
                    p.drawText(
                        QRectF(r_l1.x() + 4, r_l1.y(), box_sz - 8, 18),
                        Qt.AlignmentFlag.AlignVCenter,
                        tr(self._lang, "3× 原片像素", "3× Input Pixels"),
                    )

                    p.fillRect(QRectF(r_l2.x(), r_l2.y(), box_sz, 18), QColor(6, 36, 28, 220))
                    p.setPen(QColor("#69f0ae" if self._theme != "night_red" else "#ff8fa0"))
                    p.drawText(
                        QRectF(r_l2.x() + 4, r_l2.y(), box_sz - 8, 18),
                        Qt.AlignmentFlag.AlignVCenter,
                        tr(self._lang, "3× AI 处理后", "3× AI Result"),
                    )
                else:
                    ix1 = img_r.right() - box_sz - margin
                    iy = img_r.bottom() - box_sz - margin
                    r_l1 = QRectF(ix1, iy, box_sz, box_sz)
                    p.drawImage(r_l1, qb_3x)
                    p.setPen(QPen(QColor(accent_hex), 1.8))
                    p.drawRect(r_l1)
                    p.fillRect(QRectF(r_l1.x(), r_l1.y(), box_sz, 18), QColor(8, 12, 20, 215))
                    p.setPen(QColor(accent_hex))
                    p.setFont(QFont("Microsoft YaHei UI", 7, QFont.Weight.Bold))
                    p.drawText(
                        QRectF(r_l1.x() + 4, r_l1.y(), box_sz - 8, 18),
                        Qt.AlignmentFlag.AlignVCenter,
                        tr(self._lang, "3× 像素放大镜 (点击移动)", "3× Pixel Loupe (Click)"),
                    )

    class PresetChipBar(QWidget):
        """Modern 1-click pill chip selector arranged in a clean responsive multi-row grid."""

        chip_clicked = pyqtSignal(str)

        def __init__(
            self,
            chip_specs: List[Tuple[str, ...]],
            cols: int = 3,
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            lay = QGridLayout(self)
            lay.setContentsMargins(0, 2, 0, 0)
            lay.setHorizontalSpacing(6)
            lay.setVerticalSpacing(6)
            self._group = QButtonGroup(self)
            self._group.setExclusive(True)
            self._buttons: Dict[str, QPushButton] = {}
            self._labels: Dict[str, Tuple[str, str]] = {}
            self._lang = "zh"

            for idx_c, spec in enumerate(chip_specs):
                if len(spec) >= 3:
                    zh_lbl, en_lbl, full_preset_key = spec[0], spec[1], spec[2]
                else:
                    zh_lbl, en_lbl, full_preset_key = spec[0], spec[0], spec[1]
                btn = QPushButton(zh_lbl)
                btn.setObjectName("PresetChip")
                btn.setCheckable(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(
                    lambda _checked=False, k=full_preset_key: self.chip_clicked.emit(
                        localized_preset_label(k, self._lang)
                    )
                )
                self._group.addButton(btn)
                self._buttons[full_preset_key] = btn
                self._labels[full_preset_key] = (zh_lbl, en_lbl)
                lay.addWidget(btn, idx_c // cols, idx_c % cols)

        def set_language(self, lang: str) -> None:
            self._lang = "en" if lang == "en" else "zh"
            for k, btn in self._buttons.items():
                zh_l, en_l = self._labels[k]
                btn.setText(en_l if self._lang == "en" else zh_l)

        def sync_active_key(self, full_preset_key: str) -> None:
            canon = canonical_preset_key(full_preset_key)
            self._group.setExclusive(False)
            for k, b in self._buttons.items():
                b.setChecked(k == canon)
            self._group.setExclusive(True)

    class StudioPipelineWorker(QThread):
        """Non-blocking background neural worker for ROI previews & sequential full-image pipelines."""

        progress = pyqtSignal(str, float)
        finished_ok = pyqtSignal(object, object, dict, float)
        cancelled = pyqtSignal()
        failed = pyqtSignal(str, str)

        def __init__(
            self,
            stages: List[str],
            image: np.ndarray,
            fits_ctx: Any,
            bxt_params: BlurXParams,
            sxt_params: StarXParams,
            nxt_params: NoiseXParams,
            siril_stars: Optional[list] = None,
            is_roi: bool = False,
            stage_offset: int = 0,
            total_stages: int = 1,
            field_reference: Optional[np.ndarray] = None,
            saved_layer: Optional[np.ndarray] = None,
            requested_star: Optional[StarXParams] = None,
            parent: Optional[QWidget] = None,
        ) -> None:
            super().__init__(parent)
            self._stages = stages
            self._image = image
            self._ctx = fits_ctx
            self._bxt = bxt_params
            self._sxt = sxt_params
            self._nxt = nxt_params
            self._stars = siril_stars
            self._is_roi = is_roi
            self._field_reference = field_reference
            self._saved_layer = saved_layer
            self._requested_star = requested_star or sxt_params
            self._offset = stage_offset
            self._total = max(1, total_stages)
            self._cancel = False

        def request_cancel(self) -> None:
            self._cancel = True

        def _is_cancelled(self) -> bool:
            return self._cancel

        def run(self) -> None:
            t0 = time.perf_counter()
            try:
                cur = self._image
                stars_out = self._saved_layer
                merged: Dict[str, Any] = {}
                stats = measure_field(self._field_reference) if self._field_reference is not None else None
                denom = len(self._stages) if self._is_roi else self._total

                for i, st in enumerate(self._stages):
                    if self._cancel:
                        self.cancelled.emit()
                        return
                    b_idx = i if self._is_roi else (self._offset + i)

                    def _mk_cb(tag: str, idx_val: int, d_val: int):
                        def _cb(msg: str, frac: float) -> None:
                            overall = (idx_val + float(np.clip(frac, 0.0, 1.0))) / max(1, d_val)
                            pref = f"[{idx_val + 1}/{d_val} {tag}] " if d_val > 1 else f"[{tag}] "
                            self.progress.emit(pref + str(msg), overall)
                        return _cb

                    if st == "bxt":
                        cur, info = run_blurx(
                            cur,
                            params=self._bxt,
                            fits_ctx=self._ctx,
                            siril_stars=None if self._is_roi else self._stars,
                            progress_cb=_mk_cb("BlurX", b_idx, denom),
                            cancel_cb=self._is_cancelled,
                        )
                        if isinstance(info, dict):
                            merged.update(info)
                    elif st == "sxt":
                        defer = "compose" in self._stages
                        sp = replace(self._sxt, generate_stars=defer) if self._is_roi else self._sxt
                        cur, stars_out, info = run_starx(
                            cur,
                            params=sp,
                            fits_ctx=self._ctx,
                            cache_preview=self._is_roi and not defer,
                            field_stats=stats,
                            progress_cb=_mk_cb("StarX", b_idx, denom),
                            cancel_cb=self._is_cancelled,
                        )
                        if isinstance(info, dict):
                            merged.update(info)
                        stats = None  # NoiseX measures its own starless input
                    elif st == "compose":
                        cur, info = recompose_image(cur, stars_out, self._requested_star,
                                                    cache_preview=self._is_roi)
                        merged.update(info)
                        stars_out = None
                    elif st == "nxt":
                        cur, info = run_noisex(
                            cur,
                            params=self._nxt,
                            fits_ctx=self._ctx,
                            field_stats=stats,
                            progress_cb=_mk_cb("NoiseX", b_idx, denom),
                            cancel_cb=self._is_cancelled,
                        )
                        if isinstance(info, dict):
                            merged.update(info)

                if self._cancel:
                    self.cancelled.emit()
                    return
                self.finished_ok.emit(cur, stars_out, merged, time.perf_counter() - t0)
            except Exception as exc:
                if self._cancel or "cancel" in str(exc).lower():
                    self.cancelled.emit()
                else:
                    self.failed.emit(str(exc), traceback.format_exc())

    class BatchQueueWorker(QThread):
        """Background worker executing a queue of `BatchJobItem` FITS files by suffix or uniform strategy."""

        progress = pyqtSignal(int, int, str, float)
        file_done = pyqtSignal(int, object, object, object, float)
        finished_all = pyqtSignal(list, float)
        cancelled = pyqtSignal()
        failed = pyqtSignal(str, str)

        def __init__(self, jobs: List[BatchJobItem], parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self._jobs = list(jobs)
            self._cancel = False

        def request_cancel(self) -> None:
            self._cancel = True

        def _is_cancelled(self) -> bool:
            return self._cancel

        def run(self) -> None:
            t0 = time.perf_counter()
            try:
                res = execute_batch_jobs(
                    self._jobs,
                    progress_cb=lambda ji, tot, msg, frac: self.progress.emit(ji, tot, msg, frac),
                    file_done_cb=lambda ji, job, bef, aft, dt: self.file_done.emit(ji, job, bef, aft, dt),
                    cancel_cb=self._is_cancelled,
                )
                if self._cancel:
                    self.cancelled.emit()
                    return
                self.finished_all.emit(res, time.perf_counter() - t0)
            except Exception as exc:
                if self._cancel or "cancel" in str(exc).lower():
                    self.cancelled.emit()
                else:
                    self.failed.emit(str(exc), traceback.format_exc())

    class NebulaGlassStudioWindow(QMainWindow):
        """Flagship 2-Column Split-Screen Astronomical AI Studio Workstation for Siril 1.4.x."""

        def __init__(self, siril: Any, start_tab: int = 3, initial_lang: str = "zh") -> None:
            super().__init__()
            self.siril = siril
            self._lang: str = "en" if initial_lang == "en" else "zh"
            self._theme_cycle = ["obsidian", "night_red", "daylight"]
            self._theme_idx = 0
            if siril is not None and not mod_bxt.detect_siril_dark_theme(siril):
                self._theme_idx = 2

            self.orig_pixels: Optional[np.ndarray] = None
            self.viewport_pixels: Optional[np.ndarray] = None
            self.keywords: Any = None
            self.header_obj: Any = None
            self.header_str: Optional[str] = None
            self.filename: Optional[str] = None
            self.fits_ctx: Optional[FITSContext] = None
            self.cached_siril_stars: Optional[list] = None
            self.preview_active: bool = False
            self._roi_preview_dirty: bool = False
            self._star_preview = None
            self._shrink_timer = QTimer(self)
            self._shrink_timer.setSingleShot(True)
            self._shrink_timer.timeout.connect(self._redraw_stars)
            self._sync_preview_timer = QTimer(self)
            self._sync_preview_timer.setSingleShot(True)
            self._sync_preview_timer.timeout.connect(self._sync_star_preview)
            self._standalone_meta: dict = {}
            self._image_source: str = "none"  # "none" | "siril" | "siril_seq" | "local"
            self._siril_seq_frame: Optional[int] = None
            self._siril_sync_sig: Optional[Tuple[Any, ...]] = None
            self._siril_center_fp: Optional[Tuple[float, float, float]] = None
            self._last_saved_path: Optional[str] = None
            self._last_commit_mode: str = "none"
            self._pipeline_stages_run: List[str] = []
            self._sync_in_progress: bool = False
            self._ipc_server: Optional[QLocalServer] = None
            self._ipc_server_name: Optional[str] = None

            self._worker: Optional[StudioPipelineWorker] = None
            self._batch_worker: Optional[BatchQueueWorker] = None
            self._batch_files: List[Path] = []
            self._batch_jobs: List[BatchJobItem] = []
            self._exec_kind: str = "roi"
            self._pipeline_queue: List[str] = []
            self._pending_layer = None
            self._pipeline_total: int = 0
            self._pipeline_step_idx: int = 0
            self._pipeline_t0: float = 0.0
            self._current_stage: str = ""
            self._roi_paste_box: Optional[Tuple[int, int, int, int]] = None
            self._roi_trim_box: Optional[Tuple[int, int, int, int]] = None
            self._last_siril_prog_t: float = 0.0

            self.setWindowTitle("SC Astro — NebulaGlass 深空窄带 AI 工作台 (Siril 1.4 • Windows CUDA & Mac M-Series)")
            self.resize(1360, 830)
            self.setMinimumSize(1140, 710)

            central = QWidget()
            central.setObjectName("StudioRoot")
            self.setCentralWidget(central)
            outer = QVBoxLayout(central)
            outer.setContentsMargins(14, 12, 14, 12)
            outer.setSpacing(10)

            # =================================================================
            # 1. TOP TELEMETRY & HISTOGRAM HUD BAR
            # =================================================================
            hdr_card = QFrame()
            hdr_card.setObjectName("HeaderBar")
            hdr_lay = QHBoxLayout(hdr_card)
            hdr_lay.setContentsMargins(14, 10, 14, 10)
            hdr_lay.setSpacing(14)

            # Brand + Filter & Device Badges
            brand_col = QVBoxLayout()
            brand_col.setSpacing(4)
            title_row = QHBoxLayout()
            title_row.setSpacing(8)
            self.lbl_title = QLabel("✦ SC Astro")
            self.lbl_title.setObjectName("StudioTitle")
            self.lbl_filter_pill = QLabel("FILTER: --")
            self.lbl_device_pill = QLabel("GPU: Probing...")
            self.lbl_device_pill.setObjectName("DeviceBadge")
            title_row.addWidget(self.lbl_title)
            title_row.addWidget(self.lbl_filter_pill)
            title_row.addWidget(self.lbl_device_pill)
            title_row.addStretch(1)

            self.lbl_sub = QLabel("NebulaGlass Studio • ASI294MM Pro 窄带专调 • 40万切片 v4 • CUDA / Mac M芯片 MPS")
            self.lbl_sub.setObjectName("StudioSub")
            brand_col.addLayout(title_row)
            brand_col.addWidget(self.lbl_sub)
            hdr_lay.addLayout(brand_col, 2)

            # 4 Compact Sensor Telemetry Readouts
            tele_grid = QGridLayout()
            tele_grid.setHorizontalSpacing(12)
            tele_grid.setVerticalSpacing(2)
            self.val_cam = QLabel("--")
            self.val_dim = QLabel("--")
            self.val_gain = QLabel("--")
            self.val_noise = QLabel("--")
            self._tele_key_labels: List[QLabel] = []
            for col_i, (k_txt, v_lbl) in enumerate(
                [
                    ("传感器 & 量子效率", self.val_cam),
                    ("画幅 & 数据态", self.val_dim),
                    ("增益 & 曝光堆栈", self.val_gain),
                    ("背景噪声 σ", self.val_noise),
                ]
            ):
                kl = QLabel(k_txt)
                kl.setObjectName("MetricKey")
                v_lbl.setObjectName("MetricVal")
                self._tele_key_labels.append(kl)
                tele_grid.addWidget(kl, 0, col_i)
                tele_grid.addWidget(v_lbl, 1, col_i)
            hdr_lay.addLayout(tele_grid, 3)

            # Live Logarithmic MTF Histogram Sparkline
            self.hist_spark = HistogramSparkWidget()
            hdr_lay.addWidget(self.hist_spark)

            # Utility Buttons (Reload Siril / Open Local FITS / Language Toggle / Save FITS / Cycle Studio Theme)
            util_col = QVBoxLayout()
            util_col.setSpacing(5)
            u_top = QHBoxLayout()
            u_top.setSpacing(5)
            self.btn_reload = QPushButton("↻ 刷新 Siril")
            self.btn_reload.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_open_fits = QPushButton("＋ 打开 .FIT")
            self.btn_open_fits.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_lang = QPushButton("🌐 EN")
            self.btn_lang.setCursor(Qt.CursorShape.PointingHandCursor)
            u_top.addWidget(self.btn_reload)
            u_top.addWidget(self.btn_open_fits)
            u_top.addWidget(self.btn_lang)

            u_bot = QHBoxLayout()
            u_bot.setSpacing(5)
            self.btn_save_fits = QPushButton("💾 保存 .FIT")
            self.btn_save_fits.setEnabled(False)
            self.btn_save_fits.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_theme = QPushButton("✦ 黑曜石")
            self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
            u_bot.addWidget(self.btn_save_fits)
            u_bot.addWidget(self.btn_theme, 1)

            util_col.addLayout(u_top)
            util_col.addLayout(u_bot)
            hdr_lay.addLayout(util_col)

            outer.addWidget(hdr_card)

            # =================================================================
            # 2. MAIN 2-COLUMN WORKSPACE: LEFT CONTROL DECK | RIGHT SPLIT VIEWPORT
            # =================================================================
            body = QHBoxLayout()
            body.setSpacing(12)

            # ---------------- LEFT COLUMN: CONTROL DECK ----------------
            left_col = QVBoxLayout()
            left_col.setSpacing(9)

            # Segmented Glass Navigation Rail
            nav_frame = QFrame()
            nav_frame.setObjectName("NavRail")
            nav_lay = QHBoxLayout(nav_frame)
            nav_lay.setContentsMargins(5, 5, 5, 5)
            nav_lay.setSpacing(4)

            self.nav_group = QButtonGroup(self)
            self.nav_group.setExclusive(True)
            self.nav_btns: List[QPushButton] = []
            nav_specs = [
                ("✦ BlurX", 0),
                ("★ StarX", 1),
                ("◆ NoiseX", 2),
                ("▶ 单图流水线", 3),
                ("▤ 批量处理", 4),
            ]
            for lbl, idx_val in nav_specs:
                b = QPushButton(lbl)
                b.setObjectName("NavPill")
                b.setCheckable(True)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(lambda _c=False, iv=idx_val: self._switch_tab(iv))
                self.nav_group.addButton(b, idx_val)
                self.nav_btns.append(b)
                nav_lay.addWidget(b, 1)
            left_col.addWidget(nav_frame)

            # Stacked Tool Panels inside clean scrollable glass deck
            self._page_header_labels: List[Tuple[QLabel, QLabel]] = []
            self.stack = QStackedWidget()
            self._build_page_blurx()
            self._build_page_starx()
            self._build_page_noisex()
            self._build_page_pipeline()
            self._build_page_batch()

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setFixedWidth(545)
            scroll.setWidget(self.stack)
            left_col.addWidget(scroll, 1)

            body.addLayout(left_col, 0)

            # ---------------- RIGHT COLUMN: SPLIT-SCREEN VIEWPORT ----------------
            right_card = QFrame()
            right_card.setObjectName("ViewportFrame")
            right_lay = QVBoxLayout(right_card)
            right_lay.setContentsMargins(10, 8, 10, 10)
            right_lay.setSpacing(6)

            vp_bar = QHBoxLayout()
            vp_bar.setSpacing(8)
            self.lbl_vp_title = QLabel("✦ 交互式前后拉帘对比视口 (拖动分隔线对比 • 点击画面移动 3× 放大镜)")
            self.lbl_vp_title.setObjectName("SectionTitle")
            vp_bar.addWidget(self.lbl_vp_title)
            vp_bar.addStretch(1)

            self.chk_stf = QCheckBox("Auto-STF 屏幕拉伸")
            self.chk_stf.setChecked(True)
            self.chk_stf.setToolTip("仅用于屏幕可视化暗弱线性星云，绝不改动底层 32-bit FITS 线性像素值")
            self.chk_loupe = QCheckBox("3× 双联放大镜")
            self.chk_loupe.setChecked(True)
            self.btn_blink = QPushButton("按住看原片 (Blink)")
            self.btn_blink.setToolTip("按住鼠标瞬间切换全屏原始输入，松开恢复前后对比 (Blink Compare)")

            vp_bar.addWidget(self.chk_stf)
            vp_bar.addWidget(self.chk_loupe)
            vp_bar.addWidget(self.btn_blink)
            right_lay.addLayout(vp_bar)

            self.viewport = SplitCompareViewport()
            right_lay.addWidget(self.viewport, 1)

            body.addWidget(right_card, 1)
            outer.addLayout(body, 1)

            # =================================================================
            # 3. BOTTOM PROGRESS & ACTION COMMAND DECK
            # =================================================================
            bot_lay = QHBoxLayout()
            bot_lay.setSpacing(10)

            self.btn_preview = QPushButton("✦ 极速预览拉帘对比")
            self.btn_preview.setObjectName("PreviewActionBtn")
            self.btn_reset = QPushButton("↺ 恢复原图")
            self.btn_reset.setEnabled(False)

            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("就绪 • SC Astro Ready")

            self.btn_cancel = QPushButton("■ 中止")
            self.btn_cancel.setObjectName("DangerBtn")
            self.btn_cancel.setEnabled(False)

            self.btn_apply = QPushButton("▶ 应用到全图")
            self.btn_apply.setObjectName("ApplyActionBtn")
            self.chk_auto_close = QCheckBox("应用后关闭")
            self.chk_auto_close.setChecked(self.siril is not None)
            self.chk_auto_close.setToolTip(
                "勾选后，全图应用完成并写回 Siril 时自动关闭本窗口并释放脚本进程；取消勾选可在全图完成后留在窗口内拉帘对比。"
            )
            self.btn_close = QPushButton("关闭")

            bot_lay.addWidget(self.btn_preview)
            bot_lay.addWidget(self.btn_reset)
            bot_lay.addWidget(self.progress_bar, 1)
            bot_lay.addWidget(self.btn_cancel)
            bot_lay.addWidget(self.chk_auto_close)
            bot_lay.addWidget(self.btn_apply)
            bot_lay.addWidget(self.btn_close)
            outer.addLayout(bot_lay)

            # Wire global UI events
            self.btn_theme.clicked.connect(self._cycle_theme)
            self.btn_lang.clicked.connect(self._toggle_language)
            self.btn_reload.clicked.connect(lambda: self._reload_from_siril(initial=False, silent_if_empty=False))
            self.btn_open_fits.clicked.connect(self._open_local_fits_dialog)
            self.btn_save_fits.clicked.connect(self._save_current_fits_dialog)
            self.chk_stf.toggled.connect(self.viewport.set_stf_enabled)
            self.chk_loupe.toggled.connect(self.viewport.set_loupe_enabled)
            self.btn_blink.pressed.connect(lambda: self.viewport.set_blink_original(True))
            self.btn_blink.released.connect(lambda: self.viewport.set_blink_original(False))

            self.btn_preview.clicked.connect(self._on_preview_clicked)
            self.btn_reset.clicked.connect(lambda: self._restore_original_preview(silent=False))
            self.btn_cancel.clicked.connect(self._cancel_worker)
            self.btn_apply.clicked.connect(self._on_apply_clicked)
            self.btn_close.clicked.connect(self.close)

            self._apply_language()
            self._apply_current_theme()
            self._switch_tab(start_tab)

            if standalone_fits_path and Path(standalone_fits_path).is_file():
                self._load_standalone_fits(standalone_fits_path)
                if start_tab == 4:
                    p_dir = Path(standalone_fits_path).parent
                    self.batch_in_edit.setText(str(p_dir))
                    self.batch_out_edit.setText(str(p_dir / "sc_astro_out"))
                    self._rebuild_batch_table()
            elif standalone_fits_path and Path(standalone_fits_path).is_dir():
                p_dir = Path(standalone_fits_path)
                self.batch_in_edit.setText(str(p_dir))
                self.batch_out_edit.setText(str(p_dir / "sc_astro_out"))
                self._rebuild_batch_table()
                if self._batch_files:
                    self._load_standalone_fits(str(self._batch_files[0]))
            elif self.siril is not None:
                self._reload_from_siril(initial=True)
            else:
                self._refresh_hud_labels()

            # Automatic live sync with Siril 1.4.x (detects opened/switched FITS images & sequences automatically)
            self._sync_timer = QTimer(self)
            self._sync_timer.setInterval(1500)
            self._sync_timer.timeout.connect(lambda: self._check_siril_auto_sync(deep_check=False))
            if self.siril is not None:
                self._sync_timer.start()
                QTimer.singleShot(350, lambda: self._check_siril_auto_sync(deep_check=True))

        # -----------------------------------------------------------------
        # Tool Pages Construction (Reusing verified panel logic with modern glass styling)
        # -----------------------------------------------------------------
        def _wrap_glass_page(
            self,
            heading: str,
            desc: str,
            chips: PresetChipBar,
            inner_panel: QWidget,
            extra_card: Optional[QWidget] = None,
        ) -> QWidget:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(2, 2, 4, 2)
            lay.setSpacing(8)

            card = QFrame()
            card.setObjectName("GlassCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(12, 10, 12, 10)
            c_lay.setSpacing(6)
            h_lbl = QLabel(heading)
            h_lbl.setObjectName("SectionTitle")
            d_lbl = QLabel(desc)
            d_lbl.setObjectName("StudioSub")
            d_lbl.setWordWrap(True)
            self._page_header_labels.append((h_lbl, d_lbl))
            c_lay.addWidget(h_lbl)
            c_lay.addWidget(d_lbl)
            c_lay.addWidget(chips)
            lay.addWidget(card)

            if extra_card is not None:
                lay.addWidget(extra_card)

            # Update GPU checkbox & compact overly wide labels so left scroll pane fits 545px cleanly
            gpu_lbl = get_accelerator_checkbox_label(self._lang)
            if hasattr(inner_panel, "chk_use_gpu"):
                inner_panel.chk_use_gpu.setText(gpu_lbl)
                inner_panel.chk_use_gpu.toggled.connect(self._refresh_hud_labels)
            if hasattr(inner_panel, "chk_correct_only"):
                inner_panel.chk_correct_only.setText("仅修正边缘彗差与导星拖线，不额外缩星 (Correct Only)")
            if hasattr(inner_panel, "chk_rgb_align"):
                inner_panel.chk_rgb_align.setText("宽带 RGB 三通道星径自动对齐消色边 (以最锐通道 FWHM 消除蓝紫星边)")
            if hasattr(inner_panel, "chk_large_overlap"):
                inner_panel.chk_large_overlap.setText("大重叠 128px + 64px 宏观背景上下文 (完整剥离 OIII 大光晕)")
            for gb in inner_panel.findChildren(QWidget):
                if gb.__class__.__name__ == "QGroupBox":
                    t_gb = gb.title()
                    for em in ("🎯 ", "🌌 ", "⚡ "):
                        t_gb = t_gb.replace(em, "✦ ")
                    gb.setTitle(t_gb)

            inner_panel.setMaximumWidth(522)
            lay.addWidget(inner_panel)
            lay.addStretch(1)
            return page

        def _build_blurx_reference_card(self) -> QFrame:
            """Build interactive per-channel reference values table directly inside BlurX UI."""
            ref_card = QFrame()
            ref_card.setObjectName("GlassCard")
            ref_card.setMaximumWidth(522)
            rlay = QVBoxLayout(ref_card)
            rlay.setContentsMargins(10, 8, 10, 8)
            rlay.setSpacing(5)

            hdr_row = QHBoxLayout()
            self.lbl_ref_title = QLabel("✦ 全通道反卷积参考设定值 (窄带 Ha/OIII/SII + 宽带 L/R/G/B/RGB)")
            self.lbl_ref_title.setObjectName("SectionTitle")
            self.btn_ref_toggle = QPushButton("收起 ▴")
            self.btn_ref_toggle.setFixedWidth(68)
            self.btn_ref_toggle.setStyleSheet("padding: 2px 6px; font-size: 11px;")
            hdr_row.addWidget(self.lbl_ref_title, 1)
            hdr_row.addWidget(self.btn_ref_toggle)
            rlay.addLayout(hdr_row)

            self._ref_table_body = QWidget()
            grid = QGridLayout(self._ref_table_body)
            grid.setContentsMargins(0, 2, 0, 0)
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(3)

            col_headers = ["通道 / 类型", "Stars", "Halos", "Nonstel", "策略要点", "套用"]
            self._ref_col_labels: List[QLabel] = []
            for ci, ch_txt in enumerate(col_headers):
                hl = QLabel(ch_txt)
                hl.setObjectName("MetricKey")
                hl.setStyleSheet("font-weight: 700;")
                self._ref_col_labels.append(hl)
                grid.addWidget(hl, 0, ci)

            self._ref_row_widgets: List[Tuple[QLabel, QLabel, QLabel, QPushButton]] = []
            guide_rows = getattr(mod_bxt, "CHANNEL_REFERENCE_GUIDE", [])
            for ri, (band_key, ch_label, v_star, v_halo, v_neb, note_txt, preset_title) in enumerate(guide_rows, start=1):
                fg, bg = filter_accent_colors(band_key, theme="obsidian")
                pill = QLabel(f"● {ch_label}")
                pill.setStyleSheet(
                    f"background:{bg}; color:{fg}; border:1px solid {fg}; border-radius:4px; "
                    f"padding:1px 5px; font-size:10px; font-weight:700;"
                )
                s_lbl = QLabel(v_star)
                s_lbl.setObjectName("MetricVal")
                s_lbl.setStyleSheet("font-size:11px;")
                h_lbl = QLabel(v_halo)
                h_lbl.setObjectName("MetricVal")
                h_lbl.setStyleSheet("font-size:11px;")
                n_lbl = QLabel(v_neb)
                n_lbl.setObjectName("MetricVal")
                n_lbl.setStyleSheet("font-size:11px;")
                nt_lbl = QLabel(note_txt)
                nt_lbl.setObjectName("StudioSub")
                nt_lbl.setStyleSheet("font-size:10px;")

                apply_b = QPushButton("载入")
                apply_b.setFixedWidth(48)
                apply_b.setCursor(Qt.CursorShape.PointingHandCursor)
                apply_b.setStyleSheet("padding: 2px 4px; font-size: 10px; font-weight: 700;")
                apply_b.clicked.connect(
                    lambda _c=False, pt=preset_title: self._select_combo_preset(self.bxt_panel.preset_combo, pt)
                )
                self._ref_row_widgets.append((pill, s_lbl, nt_lbl, apply_b))

                grid.addWidget(pill, ri, 0)
                grid.addWidget(s_lbl, ri, 1)
                grid.addWidget(h_lbl, ri, 2)
                grid.addWidget(n_lbl, ri, 3)
                grid.addWidget(nt_lbl, ri, 4)
                grid.addWidget(apply_b, ri, 5)

            rlay.addWidget(self._ref_table_body)

            def _toggle_ref() -> None:
                vis = not self._ref_table_body.isVisible()
                self._ref_table_body.setVisible(vis)
                if self._lang == "en":
                    self.btn_ref_toggle.setText("Hide ▴" if vis else "Show ▾")
                else:
                    self.btn_ref_toggle.setText("收起 ▴" if vis else "展开 ▾")

            self.btn_ref_toggle.clicked.connect(_toggle_ref)
            return ref_card

        def _build_page_blurx(self) -> None:
            bxt_qt = mod_bxt.get_qt_Exports()
            self.bxt_panel = bxt_qt["BlurXConfigPanel"]()
            self.bxt_chips = PresetChipBar(
                [
                    ("通用均衡(0.22)", "Universal (0.22)", "通用均衡默认 (Universal Balanced — 窄带/宽带通用)"),
                    ("Ha 尘埃(0.32)", "Ha Pillars (0.32)", "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)"),
                    ("OIII 消晕(0.45)", "OIII Halo (0.45)", "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)"),
                    ("SII 护弱(0.20)", "SII Safe (0.20)", "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)"),
                    ("L 明度(0.25)", "L Detail (0.25)", "宽带 L 明度主力精修 (Luminance High-Detail)"),
                    ("R 红通(0.20)", "R 640nm (0.20)", "宽带 R 红通道单帧堆栈 (Red 650nm Balanced)"),
                    ("G 绿基(0.20)", "G 532nm (0.20)", "宽带 G 绿通道星径基准 (Green 530nm Reference)"),
                    ("B 蓝消边(0.28)", "B Fringe (0.28)", "宽带 B 蓝通道缩星消蓝边 (Blue 450nm Fringe Control)"),
                    ("RGB 星系(0.20)", "RGB Galaxy (0.20)", "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)"),
                    ("RGB 反射云(0.18)", "RGB IFN (0.18)", "宽带 RGB 合成图 — 反射/暗分子云 (RGB Reflection / IFN)"),
                    ("仅修圆/LRGB彩", "Correct Only", "仅修正像差/彗差/LRGB彩通消色边 (Correct Only)"),
                ],
                cols=3,
            )
            self.bxt_chips.chip_clicked.connect(self.bxt_panel.preset_combo.setCurrentText)
            self.bxt_panel.preset_combo.currentTextChanged.connect(self.bxt_chips.sync_active_key)
            self.bxt_panel.auto_preset_btn.clicked.connect(lambda: self._auto_match_single(self.bxt_panel))
            self.bxt_panel.params_changed.connect(self._update_pipeline_cards)
            self.bxt_chips.sync_active_key(self.bxt_panel.preset_combo.currentText())

            ref_card = self._build_blurx_reference_card()
            page = self._wrap_glass_page(
                "✦ BlurXTerminator v4 — 窄带 & 宽带 LRGB 空间可变 PSF 反卷积",
                "逐网格拟合椭圆 Moffat PSF；窄带分波段消晕提锐，宽带 RGB 自动对齐三通道星径消除紫蓝边并保护恒星色温。",
                self.bxt_chips,
                self.bxt_panel,
                extra_card=ref_card,
            )
            self.stack.addWidget(page)

        def _build_starx_reference_card(self) -> QFrame:
            """Build interactive 9-row per-channel StarX reference table inside StarX UI."""
            ref_card = QFrame()
            ref_card.setObjectName("GlassCard")
            ref_card.setMaximumWidth(522)
            rlay = QVBoxLayout(ref_card)
            rlay.setContentsMargins(10, 8, 10, 8)
            rlay.setSpacing(5)

            hdr_row = QHBoxLayout()
            self.lbl_sxt_ref_title = QLabel("✦ 六通道去星与消鬼影参考设定值 (R / G / B / Ha / OIII / SII)")
            self.lbl_sxt_ref_title.setObjectName("SectionTitle")
            self.btn_sxt_ref_toggle = QPushButton("收起 ▴")
            self.btn_sxt_ref_toggle.setFixedWidth(68)
            self.btn_sxt_ref_toggle.setStyleSheet("padding: 2px 6px; font-size: 11px;")
            hdr_row.addWidget(self.lbl_sxt_ref_title, 1)
            hdr_row.addWidget(self.btn_sxt_ref_toggle)
            rlay.addLayout(hdr_row)

            self._sxt_ref_table_body = QWidget()
            self._sxt_ref_table_body.hide()
            grid = QGridLayout(self._sxt_ref_table_body)
            grid.setContentsMargins(0, 2, 0, 0)
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(3)

            col_headers = ["通道 / 类型", "Halo", "Guard", "Mode", "策略要点", "套用"]
            self._sxt_ref_col_labels: List[QLabel] = []
            for ci, ch_txt in enumerate(col_headers):
                hl = QLabel(ch_txt)
                hl.setObjectName("MetricKey")
                hl.setStyleSheet("font-weight: 700;")
                self._sxt_ref_col_labels.append(hl)
                grid.addWidget(hl, 0, ci)

            self._sxt_ref_row_widgets: List[Tuple[QLabel, QLabel, QPushButton]] = []
            guide_rows = getattr(mod_sxt, "STARX_CHANNEL_REFERENCE_GUIDE", [])
            for ri, (band_key, ch_label, v_halo, v_guard, v_mode, note_txt, preset_title) in enumerate(guide_rows, start=1):
                fg, bg = filter_accent_colors(band_key, theme="obsidian")
                pill = QLabel(f"● {ch_label}")
                pill.setStyleSheet(
                    f"background:{bg}; color:{fg}; border:1px solid {fg}; border-radius:4px; "
                    f"padding:1px 5px; font-size:10px; font-weight:700;"
                )
                h_lbl = QLabel(v_halo)
                h_lbl.setObjectName("MetricVal")
                h_lbl.setStyleSheet("font-size:11px;")
                g_lbl = QLabel(v_guard)
                g_lbl.setObjectName("MetricVal")
                g_lbl.setStyleSheet("font-size:11px;")
                m_lbl = QLabel(v_mode)
                m_lbl.setObjectName("MetricVal")
                m_lbl.setStyleSheet("font-size:10px;")
                nt_lbl = QLabel(note_txt)
                nt_lbl.setObjectName("StudioSub")
                nt_lbl.setStyleSheet("font-size:10px;")

                apply_b = QPushButton("载入")
                apply_b.setFixedWidth(48)
                apply_b.setCursor(Qt.CursorShape.PointingHandCursor)
                apply_b.setStyleSheet("padding: 2px 4px; font-size: 10px; font-weight: 700;")
                apply_b.clicked.connect(
                    lambda _c=False, pt=preset_title: self._select_combo_preset(self.sxt_panel.preset_combo, pt)
                )
                self._sxt_ref_row_widgets.append((pill, nt_lbl, apply_b))

                grid.addWidget(pill, ri, 0)
                grid.addWidget(h_lbl, ri, 1)
                grid.addWidget(g_lbl, ri, 2)
                grid.addWidget(m_lbl, ri, 3)
                grid.addWidget(nt_lbl, ri, 4)
                grid.addWidget(apply_b, ri, 5)

            rlay.addWidget(self._sxt_ref_table_body)

            def _toggle_sxt_ref() -> None:
                vis = not self._sxt_ref_table_body.isVisible()
                self._sxt_ref_table_body.setVisible(vis)
                if self._lang == "en":
                    self.btn_sxt_ref_toggle.setText("Hide ▴" if vis else "Show ▾")
                else:
                    self.btn_sxt_ref_toggle.setText("收起 ▴" if vis else "展开 ▾")

            self.btn_sxt_ref_toggle.clicked.connect(_toggle_sxt_ref)
            return ref_card

        def _build_page_starx(self) -> None:
            sxt_qt = mod_sxt.get_qt_Exports()
            self.sxt_panel = sxt_qt["StarXConfigPanel"]()
            self.sxt_chips = PresetChipBar(
                [
                    ("通用无损去星", "Universal Linear", "线性窄带无损去星 (Linear Narrowband + Save Stars)"),
                    ("Ha 亮脊+消鬼影", "Ha 656nm Curtain", "Ha 656nm 亮星云脊净星+消偏心鬼影 (Ha Bright Curtain & Ghost)"),
                    ("OIII 双层光晕", "OIII 501nm Halo", "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)"),
                    ("SII 弱底噪保护", "SII 672nm Safe", "SII 672nm 弱信噪底噪基座保护 (SII Tight-Pedestal Safe)"),
                    ("R 红巨星晕", "R 640nm Red", "宽带 R 红通道去红巨星晕+护星系核 (Broadband R Red 640nm)"),
                    ("G 高密银河星场", "G 532nm Dense", "宽带 G 绿通道高密银河星场剥离 (Broadband G Green 532nm)"),
                    ("B 蓝通道消色散", "B 450nm Bloat", "宽带 B 蓝通道肥星色散晕强剥离 (Broadband B Blue 450nm)"),
                    ("RGB / L 协同", "RGB / L Coherent", "宽带 RGB / L 合成图三通道协同去星 (RGB / L Coherent)"),
                    ("已拉伸反滤色", "Stretched Unscreen", "已拉伸图像反滤色去星 (Stretched Unscreen Stars)"),
                ],
                cols=3,
            )
            self.sxt_chips.chip_clicked.connect(self.sxt_panel.preset_combo.setCurrentText)
            self.sxt_panel.preset_combo.currentTextChanged.connect(self.sxt_chips.sync_active_key)
            self.sxt_panel.auto_preset_btn.clicked.connect(lambda: self._auto_match_single(self.sxt_panel))
            self.sxt_panel.params_changed.connect(self._update_pipeline_cards)
            self.sxt_panel.params_changed.connect(self._star_controls_changed)
            self.sxt_chips.sync_active_key(self.sxt_panel.preset_combo.currentText())

            sxt_ref_card = self._build_starx_reference_card()
            page = self._wrap_glass_page(
                "★ StarX · FieldNet 去星与缩星回叠",
                "在线性 RGB、Ha、SII、OIII 图像上分离星点。预览后可切换无星图与回叠图。",
                self.sxt_chips,
                self.sxt_panel,
                extra_card=sxt_ref_card,
            )
            self.stack.addWidget(page)

        def _build_noisex_reference_card(self) -> QFrame:
            """Build interactive per-channel denoising reference table inside NoiseX UI."""
            ref_card = QFrame()
            ref_card.setObjectName("GlassCard")
            ref_card.setMaximumWidth(522)
            rlay = QVBoxLayout(ref_card)
            rlay.setContentsMargins(10, 8, 10, 8)
            rlay.setSpacing(5)

            hdr_row = QHBoxLayout()
            self.lbl_nxt_ref_title = QLabel("✦ 全通道降噪参考设定值 (窄带 + 宽带 L/R/G/B + RGB 彩噪解耦)")
            self.lbl_nxt_ref_title.setObjectName("SectionTitle")
            self.btn_nxt_ref_toggle = QPushButton("收起 ▴")
            self.btn_nxt_ref_toggle.setFixedWidth(68)
            self.btn_nxt_ref_toggle.setStyleSheet("padding: 2px 6px; font-size: 11px;")
            hdr_row.addWidget(self.lbl_nxt_ref_title, 1)
            hdr_row.addWidget(self.btn_nxt_ref_toggle)
            rlay.addLayout(hdr_row)

            self._nxt_ref_table_body = QWidget()
            grid = QGridLayout(self._nxt_ref_table_body)
            grid.setContentsMargins(0, 2, 0, 0)
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(3)

            col_headers = ["通道 / 类型", "Denoise", "Detail", "Chroma", "策略要点", "套用"]
            self._nxt_ref_col_labels: List[QLabel] = []
            for ci, ch_txt in enumerate(col_headers):
                hl = QLabel(ch_txt)
                hl.setObjectName("MetricKey")
                hl.setStyleSheet("font-weight: 700;")
                self._nxt_ref_col_labels.append(hl)
                grid.addWidget(hl, 0, ci)

            self._nxt_ref_row_widgets: List[Tuple[QLabel, QLabel, QPushButton]] = []
            guide_rows = getattr(mod_nxt, "NOISEX_CHANNEL_REFERENCE_GUIDE", [])
            for ri, (band_key, ch_label, v_den, v_det, v_chr, note_txt, preset_title) in enumerate(guide_rows, start=1):
                fg, bg = filter_accent_colors(band_key, theme="obsidian")
                pill = QLabel(f"● {ch_label}")
                pill.setStyleSheet(
                    f"background:{bg}; color:{fg}; border:1px solid {fg}; border-radius:4px; "
                    f"padding:1px 5px; font-size:10px; font-weight:700;"
                )
                d_lbl = QLabel(v_den)
                d_lbl.setObjectName("MetricVal")
                d_lbl.setStyleSheet("font-size:11px;")
                dt_lbl = QLabel(v_det)
                dt_lbl.setObjectName("MetricVal")
                dt_lbl.setStyleSheet("font-size:11px;")
                c_lbl = QLabel(v_chr)
                c_lbl.setObjectName("MetricVal")
                c_lbl.setStyleSheet("font-size:11px;")
                nt_lbl = QLabel(note_txt)
                nt_lbl.setObjectName("StudioSub")
                nt_lbl.setStyleSheet("font-size:10px;")

                apply_b = QPushButton("载入")
                apply_b.setFixedWidth(48)
                apply_b.setCursor(Qt.CursorShape.PointingHandCursor)
                apply_b.setStyleSheet("padding: 2px 4px; font-size: 10px; font-weight: 700;")
                apply_b.clicked.connect(
                    lambda _c=False, pt=preset_title: self._select_combo_preset(self.nxt_panel.preset_combo, pt)
                )
                self._nxt_ref_row_widgets.append((pill, nt_lbl, apply_b))

                grid.addWidget(pill, ri, 0)
                grid.addWidget(d_lbl, ri, 1)
                grid.addWidget(dt_lbl, ri, 2)
                grid.addWidget(c_lbl, ri, 3)
                grid.addWidget(nt_lbl, ri, 4)
                grid.addWidget(apply_b, ri, 5)

            rlay.addWidget(self._nxt_ref_table_body)

            def _toggle_nxt_ref() -> None:
                vis = not self._nxt_ref_table_body.isVisible()
                self._nxt_ref_table_body.setVisible(vis)
                if self._lang == "en":
                    self.btn_nxt_ref_toggle.setText("Hide ▴" if vis else "Show ▾")
                else:
                    self.btn_nxt_ref_toggle.setText("收起 ▴" if vis else "展开 ▾")

            self.btn_nxt_ref_toggle.clicked.connect(_toggle_nxt_ref)
            return ref_card

        def _build_page_noisex(self) -> None:
            nxt_qt = mod_nxt.get_qt_Exports()
            self.nxt_panel = nxt_qt["NoiseXConfigPanel"]()
            self.nxt_chips = PresetChipBar(
                [
                    ("通用均衡(0.82)", "Universal (0.82)", "通用均衡默认降噪 (Universal Balanced Denoise)"),
                    ("Ha 标准(0.88)", "Ha 656nm (0.88)", "ASI294MM Gain120 Ha 标准降噪"),
                    ("OIII/SII 护壳", "OIII/SII Shell", "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)"),
                    ("L 明度保锐", "L Detail (0.76)", "宽带 L 明度高保真降噪 (Luminance Sharp Detail)"),
                    ("R / G 单通道", "Mono R/G (0.84)", "宽带 R / G 单通道均衡降噪 (Mono Red / Green)"),
                    ("B 蓝消天光", "Mono B (0.90)", "宽带 B 蓝通道天光净底 (Mono Blue Skyglow Clean)"),
                    ("RGB 明度+彩噪", "RGB Luma+Chroma", "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)"),
                    ("OSC 深度消彩斑", "OSC/IFN Chroma", "宽带 RGB / OSC 深度消彩斑 (OSC / IFN Deep Chroma)"),
                    ("RGB 仅除彩噪", "Chroma-Only", "宽带 RGB 仅除彩噪保明度颗粒 (RGB Chroma-Only)"),
                    ("SHO/HOO 合成", "SHO/HOO (0.85)", "SHO/HOO 合成图降噪"),
                ],
                cols=3,
            )
            self.nxt_chips.chip_clicked.connect(self.nxt_panel.preset_combo.setCurrentText)
            self.nxt_panel.preset_combo.currentTextChanged.connect(self.nxt_chips.sync_active_key)
            self.nxt_panel.auto_preset_btn.clicked.connect(lambda: self._auto_match_single(self.nxt_panel))
            self.nxt_panel.params_changed.connect(self._update_pipeline_cards)
            self.nxt_chips.sync_active_key(self.nxt_panel.preset_combo.currentText())

            nxt_ref_card = self._build_noisex_reference_card()
            page = self._wrap_glass_page(
                "◆ NoiseX · FieldNet 线性图降噪",
                "逐通道估计背景与散粒噪声，按局部信号保留星核与星云纹理。彩噪参数仅用于彩色图。",
                self.nxt_chips,
                self.nxt_panel,
                extra_card=nxt_ref_card,
            )
            self.stack.addWidget(page)

        def _build_page_pipeline(self) -> None:
            page = QWidget()
            page.setMaximumWidth(526)
            lay = QVBoxLayout(page)
            lay.setContentsMargins(2, 2, 4, 2)
            lay.setSpacing(10)

            # Top Workflow Template Card
            wf_card = QFrame()
            wf_card.setObjectName("GlassCard")
            wf_lay = QVBoxLayout(wf_card)
            wf_lay.setContentsMargins(12, 10, 12, 10)
            wf_lay.setSpacing(7)

            self.lbl_wf_title = QLabel("▶ 一键窄带黄金流水线 (1-Click Narrowband Studio Pipeline)")
            self.lbl_wf_title.setObjectName("SectionTitle")
            self.lbl_wf_desc = QLabel("按最佳天体物理顺序自动串联：先反卷积修圆星点 → 无损剥离并导出独立星点层 → 纯星云深度净底降噪。")
            self.lbl_wf_desc.setObjectName("StudioSub")
            self.lbl_wf_desc.setWordWrap(True)
            wf_lay.addWidget(self.lbl_wf_title)
            wf_lay.addWidget(self.lbl_wf_desc)

            self.pipe_chips = PresetChipBar(
                [
                    ("通用均衡保星", "Universal Keep-Stars", "通用全场景均衡流水线 (Universal Balanced: BXT → NXT 保星)"),
                    ("通用去星全流程", "Universal Starless", "通用全场景去星流水线 (Universal Starless: BXT → SXT → NXT)"),
                    ("Ha 黄金全流程", "Ha Golden Full", "ASI294MM 线性单通道黄金全流程 (Ha/SII: BXT → SXT → NXT)"),
                    ("OIII 消晕全流程", "OIII Halo-Clean", "ASI294MM OIII 强光晕消光晕+去星+弱壳保护全流程 (OIII Full)"),
                    ("SII 弱光全流程", "SII Low-SNR Safe", "ASI294MM SII 极弱信噪比保护全流程 (SII Low-SNR Full)"),
                    ("RGB/L 星系保星", "RGB/L Galaxy", "宽带 RGB / L明度 星系保星精修流水线 (Broadband Galaxy: BXT → NXT)"),
                ],
                cols=3,
            )
            wf_lay.addWidget(self.pipe_chips)

            combo_row = QHBoxLayout()
            self.wf_combo = QComboBox()
            for title in mod_suite.SUITE_WORKFLOW_PRESETS:
                self.wf_combo.addItem(title)
            self.wf_auto_btn = QPushButton("★ 智能匹配滤镜")
            combo_row.addWidget(self.wf_combo, 1)
            combo_row.addWidget(self.wf_auto_btn)
            wf_lay.addLayout(combo_row)
            lay.addWidget(wf_card)

            self.pipe_chips.chip_clicked.connect(self.wf_combo.setCurrentText)

            # Visual 3-Stage Node Cards
            self.chk_pipe_bxt = QCheckBox("① BlurXTerminator — 全视场椭圆 PSF 反卷积与星点修圆")
            self.chk_pipe_bxt.setChecked(True)
            self.lbl_pipe_bxt = QLabel("")
            self.lbl_pipe_bxt.setObjectName("MetricVal")

            self.chk_pipe_sxt = QCheckBox("② StarXTerminator — 无损剥离针尖星点并保存 stars_<文件名>.fit")
            self.chk_pipe_sxt.setChecked(True)
            self.lbl_pipe_sxt = QLabel("")
            self.lbl_pipe_sxt.setObjectName("MetricVal")

            self.chk_pipe_nxt = QCheckBox("③ NoiseXTerminator — 对纯净无星窄带星云执行深度物理降噪")
            self.chk_pipe_nxt.setChecked(True)
            self.lbl_pipe_nxt = QLabel("")
            self.lbl_pipe_nxt.setObjectName("MetricVal")

            self._pipe_edit_btns: List[QPushButton] = []
            for idx_node, (chk, sum_lbl, jump_idx) in enumerate(
                [
                    (self.chk_pipe_bxt, self.lbl_pipe_bxt, 0),
                    (self.chk_pipe_sxt, self.lbl_pipe_sxt, 1),
                    (self.chk_pipe_nxt, self.lbl_pipe_nxt, 2),
                ]
            ):
                nc = QFrame()
                nc.setObjectName("GlassCard")
                nl = QVBoxLayout(nc)
                nl.setContentsMargins(12, 9, 12, 9)
                nl.setSpacing(4)
                top_r = QHBoxLayout()
                chk.setStyleSheet("font-weight: 700; font-size: 12px;")
                edit_btn = QPushButton("精调参数 ▸")
                edit_btn.setFixedWidth(92)
                edit_btn.clicked.connect(lambda _c=False, j=jump_idx: self._switch_tab(j))
                self._pipe_edit_btns.append(edit_btn)
                top_r.addWidget(chk, 1)
                top_r.addWidget(edit_btn)
                sum_lbl.setWordWrap(True)
                nl.addLayout(top_r)
                nl.addWidget(sum_lbl)
                lay.addWidget(nc)

            panel = self.sxt_panel
            self.pipe_recombine = QCheckBox()
            self.pipe_recombine.setChecked(panel.chk_recombine.isChecked())
            self.pipe_recombine.toggled.connect(panel.chk_recombine.setChecked)
            panel.chk_recombine.toggled.connect(self.pipe_recombine.setChecked)
            row = mod_sxt.get_qt_Exports()["FloatSliderRow"]
            self.pipe_shrink = row("", 0., 1., panel.row_shrink.value(), step=.01)
            self.pipe_shrink.setEnabled(self.pipe_recombine.isChecked())
            self.pipe_recombine.toggled.connect(self.pipe_shrink.setEnabled)
            self.pipe_recombine.setEnabled(self.chk_pipe_sxt.isChecked())
            self.chk_pipe_sxt.toggled.connect(self.pipe_recombine.setEnabled)
            self.chk_pipe_sxt.toggled.connect(lambda on: self.pipe_shrink.setEnabled(
                on and self.pipe_recombine.isChecked()))
            panel.row_shrink.value_changed.connect(self.pipe_shrink.set_value)
            self.pipe_shrink.value_changed.connect(panel.row_shrink.spin.setValue)
            lay.addWidget(self.pipe_recombine)
            lay.addWidget(self.pipe_shrink)

            self.wf_combo.currentTextChanged.connect(self._on_workflow_preset_changed)
            self.wf_auto_btn.clicked.connect(self._apply_recommended_workflow)
            self.pipe_chips.sync_active_key(self.wf_combo.currentText())
            self._update_pipeline_cards()

            lay.addStretch(1)
            self.stack.addWidget(page)

        def _build_page_batch(self) -> None:
            """5th Tab: Suffix-Routed & Universal Multi-File FITS Batch Processor."""
            page = QWidget()
            page.setMaximumWidth(526)
            lay = QVBoxLayout(page)
            lay.setContentsMargins(2, 2, 4, 2)
            lay.setSpacing(8)

            # 1. Input / Output & Extension Filter Card
            io_card = QFrame()
            io_card.setObjectName("GlassCard")
            io_lay = QVBoxLayout(io_card)
            io_lay.setContentsMargins(12, 10, 12, 10)
            io_lay.setSpacing(6)

            self.lbl_batch_title = QLabel("▤ 批量文件后缀路由工作台 (Suffix-Routed & Universal Batch Mode)")
            self.lbl_batch_title.setObjectName("SectionTitle")
            self.lbl_batch_desc = QLabel("扫描文件夹或多文件批量处理：支持按文件尾部后缀 (*_Ha / *_OIII / *_SII / *_L / *_R / *_G / *_B) 自动分配通道参数，未匹配后缀自动采用「通用均衡默认」。")
            self.lbl_batch_desc.setObjectName("StudioSub")
            self.lbl_batch_desc.setWordWrap(True)
            io_lay.addWidget(self.lbl_batch_title)
            io_lay.addWidget(self.lbl_batch_desc)

            in_row = QHBoxLayout()
            self.batch_in_edit = QLineEdit()
            self.batch_in_edit.setPlaceholderText("选择待批处理的 FITS 文件夹或多文件...")
            self.btn_batch_pick_dir = QPushButton("选择目录")
            self.btn_batch_pick_files = QPushButton("选多文件")
            in_row.addWidget(self.batch_in_edit, 1)
            in_row.addWidget(self.btn_batch_pick_dir)
            in_row.addWidget(self.btn_batch_pick_files)
            io_lay.addLayout(in_row)

            out_row = QHBoxLayout()
            self.lbl_batch_out = QLabel("输出目录:")
            out_row.addWidget(self.lbl_batch_out)
            self.batch_out_edit = QLineEdit()
            self.batch_out_edit.setPlaceholderText("默认输出到 <输入目录>/sc_astro_out")
            self.btn_batch_pick_out = QPushButton("浏览")
            out_row.addWidget(self.batch_out_edit, 1)
            out_row.addWidget(self.btn_batch_pick_out)
            io_lay.addLayout(out_row)

            ext_row = QHBoxLayout()
            self.lbl_batch_ext = QLabel("文件扩展名:")
            ext_row.addWidget(self.lbl_batch_ext)
            self.batch_ext_edit = QLineEdit(".fit, .fits, .fts")
            ext_row.addWidget(self.batch_ext_edit, 1)
            self.btn_batch_rescan = QPushButton("↻ 扫描队列")
            ext_row.addWidget(self.btn_batch_rescan)
            io_lay.addLayout(ext_row)
            lay.addWidget(io_card)

            # 2. Routing Strategy & Stages Card
            rule_card = QFrame()
            rule_card.setObjectName("GlassCard")
            rule_lay = QVBoxLayout(rule_card)
            rule_lay.setContentsMargins(12, 9, 12, 9)
            rule_lay.setSpacing(6)

            self.chk_batch_by_suffix = QCheckBox("按文件后缀自动匹配通道策略 (未匹配走「通用均衡」，关闭则统一用当前参数)")
            self.chk_batch_by_suffix.setChecked(True)
            rule_lay.addWidget(self.chk_batch_by_suffix)

            suf_row = QHBoxLayout()
            self.lbl_batch_suf = QLabel("自定义后缀补充:")
            suf_row.addWidget(self.lbl_batch_suf)
            self.batch_suffix_edit = QLineEdit()
            self.batch_suffix_edit.setPlaceholderText("可选，如: _h=Ha, _o=OIII, _s=SII, _lum=L")
            suf_row.addWidget(self.batch_suffix_edit, 1)
            rule_lay.addLayout(suf_row)

            st_row = QHBoxLayout()
            self.lbl_batch_stages = QLabel("执行模块:")
            st_row.addWidget(self.lbl_batch_stages)
            self.chk_batch_bxt = QCheckBox("BlurX 反卷积")
            self.chk_batch_bxt.setChecked(True)
            self.chk_batch_sxt = QCheckBox("StarX 去星(导星层)")
            self.chk_batch_sxt.setChecked(False)
            self.chk_batch_nxt = QCheckBox("NoiseX 降噪")
            self.chk_batch_nxt.setChecked(True)
            st_row.addWidget(self.chk_batch_bxt)
            st_row.addWidget(self.chk_batch_sxt)
            st_row.addWidget(self.chk_batch_nxt)
            st_row.addStretch(1)
            rule_lay.addLayout(st_row)
            lay.addWidget(rule_card)

            # 3. Interactive Batch Queue Table
            tbl_card = QFrame()
            tbl_card.setObjectName("GlassCard")
            tbl_lay = QVBoxLayout(tbl_card)
            tbl_lay.setContentsMargins(10, 8, 10, 8)
            tbl_lay.setSpacing(5)
            self.lbl_batch_summary = QLabel("✦ 批量队列 (0 个文件) — 可在下表逐文件检查或手动下拉修改通道策略")
            self.lbl_batch_summary.setObjectName("SectionTitle")
            tbl_lay.addWidget(self.lbl_batch_summary)

            self.batch_table = QTableWidget(0, 4)
            self.batch_table.setHorizontalHeaderLabels(["文件名", "后缀识别", "应用通道策略", "状态"])
            self.batch_table.verticalHeader().setVisible(False)
            self.batch_table.setMinimumHeight(230)
            hdr_v = self.batch_table.horizontalHeader()
            hdr_v.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            hdr_v.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            hdr_v.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            hdr_v.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
            tbl_lay.addWidget(self.batch_table)
            lay.addWidget(tbl_card, 1)

            self.btn_batch_pick_dir.clicked.connect(self._on_batch_pick_dir)
            self.btn_batch_pick_files.clicked.connect(self._on_batch_pick_files)
            self.btn_batch_pick_out.clicked.connect(self._on_batch_pick_out_dir)
            self.btn_batch_rescan.clicked.connect(self._rebuild_batch_table)
            self.chk_batch_by_suffix.toggled.connect(self._rebuild_batch_table)
            self.batch_suffix_edit.textChanged.connect(self._rebuild_batch_table)
            self.chk_batch_bxt.toggled.connect(self._rebuild_batch_table)
            self.chk_batch_sxt.toggled.connect(self._rebuild_batch_table)
            self.chk_batch_nxt.toggled.connect(self._rebuild_batch_table)

            self.stack.addWidget(page)

        def _on_batch_pick_dir(self) -> None:
            d = QFileDialog.getExistingDirectory(self, "选择批量 FITS 输入目录", str(Path.home()))
            if d:
                self.batch_in_edit.setText(d)
                if not self.batch_out_edit.text().strip():
                    self.batch_out_edit.setText(str(Path(d) / "sc_astro_out"))
                exts = [e.strip() for e in self.batch_ext_edit.text().split(",") if e.strip()]
                self._batch_files = discover_batch_fits_files([d], extensions=exts)
                self._rebuild_batch_table()

        def _on_batch_pick_files(self) -> None:
            fps, _ = QFileDialog.getOpenFileNames(
                self,
                "选择多个 FITS 文件",
                str(Path.home()),
                "FITS Astronomical Images (*.fit *.fits *.fts);;All Files (*)",
            )
            if fps:
                self._batch_files = [Path(f).resolve() for f in fps]
                self.batch_in_edit.setText(f"已选 {len(fps)} 个文件 ({Path(fps[0]).parent})")
                if not self.batch_out_edit.text().strip():
                    self.batch_out_edit.setText(str(Path(fps[0]).parent / "sc_astro_out"))
                self._rebuild_batch_table()

        def _on_batch_pick_out_dir(self) -> None:
            d = QFileDialog.getExistingDirectory(self, "选择批量输出目录", self.batch_out_edit.text() or str(Path.home()))
            if d:
                self.batch_out_edit.setText(d)
                self._rebuild_batch_table()

        def _rebuild_batch_table(self) -> None:
            in_txt = self.batch_in_edit.text().strip()
            if in_txt and Path(in_txt).is_dir():
                exts = [e.strip() for e in self.batch_ext_edit.text().split(",") if e.strip()] or [".fit", ".fits", ".fts"]
                self._batch_files = discover_batch_fits_files([in_txt], extensions=exts)

            if not self._batch_files:
                self._batch_jobs = []
                self.batch_table.setRowCount(0)
                self.lbl_batch_summary.setText(
                    tr(
                        self._lang,
                        "✦ 批量队列 (0 个文件) — 请先选择输入文件夹或多个 .FIT 文件",
                        "✦ Batch Queue (0 files) — Select an input folder or multiple .FIT files above",
                    )
                )
                return

            out_txt = self.batch_out_edit.text().strip()
            out_dir = Path(out_txt) if out_txt else (self._batch_files[0].parent / "sc_astro_out")
            stages = []
            if self.chk_batch_bxt.isChecked():
                stages.append("bxt")
            if self.chk_batch_sxt.isChecked():
                stages.append("sxt")
            if self.chk_batch_nxt.isChecked():
                stages.append("nxt")

            self._batch_jobs = build_batch_plan(
                files=self._batch_files,
                output_dir=out_dir,
                stages=stages or ["bxt"],
                route_by_suffix=self.chk_batch_by_suffix.isChecked(),
                custom_suffix_spec=self.batch_suffix_edit.text().strip(),
                uniform_bxt=self.bxt_panel.get_params(),
                uniform_sxt=self.sxt_panel.get_params(),
                uniform_nxt=self.nxt_panel.get_params(),
                use_gpu=self.bxt_panel.chk_use_gpu.isChecked(),
            )

            self.batch_table.setRowCount(len(self._batch_jobs))
            for r_i, jb in enumerate(self._batch_jobs):
                it_name = QTableWidgetItem(jb.input_path.name)
                it_name.setFlags(it_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
                suf_disp = jb.matched_suffix
                if self._lang == "en" and not suf_disp.isascii():
                    suf_disp = "Uniform UI" if "统一" in suf_disp else "Default (None)"
                it_suf = QTableWidgetItem(suf_disp)
                it_suf.setFlags(it_suf.flags() & ~Qt.ItemFlag.ItemIsEditable)

                ch_combo = QComboBox()
                for ck in BATCH_CHANNEL_CHOICES:
                    ch_combo.addItem(ck)
                ch_combo.setCurrentText(jb.channel_key)
                if self._lang != "en":
                    ch_combo.setToolTip(BATCH_CHANNEL_LABELS.get(jb.channel_key, ""))
                ch_combo.currentTextChanged.connect(
                    lambda new_ch, row_idx=r_i: self._on_batch_row_channel_overridden(row_idx, new_ch)
                )

                it_st = QTableWidgetItem(tr(self._lang, "待处理", "Pending"))
                it_st.setFlags(it_st.flags() & ~Qt.ItemFlag.ItemIsEditable)

                self.batch_table.setItem(r_i, 0, it_name)
                self.batch_table.setItem(r_i, 1, it_suf)
                self.batch_table.setCellWidget(r_i, 2, ch_combo)
                self.batch_table.setItem(r_i, 3, it_st)

            self.lbl_batch_summary.setText(
                tr(
                    self._lang,
                    f"✦ 批量队列 ({len(self._batch_jobs)} 个文件 → {out_dir.name}/) • 可手动调整单文件通道",
                    f"✦ Batch Queue ({len(self._batch_jobs)} files → {out_dir.name}/) • Override any row channel below",
                )
            )

        def _on_batch_row_channel_overridden(self, row_idx: int, new_channel: str) -> None:
            if 0 <= row_idx < len(self._batch_jobs):
                jb = self._batch_jobs[row_idx]
                bxt_p, sxt_p, nxt_p = channel_profile_params(
                    new_channel,
                    use_gpu=self.bxt_panel.chk_use_gpu.isChecked(),
                )
                jb.channel_key = new_channel
                jb.bxt_params = bxt_p
                jb.sxt_params = sxt_p
                jb.nxt_params = nxt_p

        # -----------------------------------------------------------------
        # Theme, Language (i18n), Navigation & HUD Telemetry
        # -----------------------------------------------------------------
        def _select_combo_preset(self, combo: QComboBox, preset_key_or_text: str) -> None:
            canon = canonical_preset_key(preset_key_or_text)
            disp = localized_preset_label(canon, self._lang)
            if combo.findText(disp) >= 0:
                combo.setCurrentText(disp)
            elif combo.findText(canon) >= 0:
                combo.setCurrentText(canon)

        def _localize_preset_combo(self, combo: QComboBox) -> None:
            cur_canon = canonical_preset_key(combo.currentText())
            with QSignalBlocker(combo):
                for i in range(combo.count()):
                    canon = combo.itemData(i, Qt.ItemDataRole.UserRole)
                    if not canon:
                        canon = canonical_preset_key(combo.itemText(i))
                        combo.setItemData(i, canon, Qt.ItemDataRole.UserRole)
                    combo.setItemText(i, localized_preset_label(str(canon), self._lang))
                disp = localized_preset_label(cur_canon, self._lang)
                idx_t = combo.findText(disp)
                if idx_t >= 0:
                    combo.setCurrentIndex(idx_t)

        def _toggle_language(self) -> None:
            self._lang = "zh" if self._lang == "en" else "en"
            save_language_preference(self._lang)
            self._apply_language()

        def _apply_language(self) -> None:
            from PyQt6.QtWidgets import QGroupBox

            lg = self._lang
            self.setWindowTitle(
                tr(
                    lg,
                    "SC Astro — NebulaGlass 深空窄带 AI 工作台 (Siril 1.4 • Windows CUDA & Mac M-Series)",
                    "SC Astro — NebulaGlass Astrophotography AI Studio (Siril 1.4 • Windows CUDA & Apple Silicon)",
                )
            )
            self.lbl_sub.setText(
                tr(
                    lg,
                    "NebulaGlass Studio • ASI294MM Pro 窄带专调 • 40万切片 v4 • CUDA / Mac M芯片 MPS",
                    "NebulaGlass Studio • Narrowband & LRGB • 400k-Tile v4 • CUDA & Apple Metal",
                )
            )

            tele_keys = (
                ["SENSOR & QE", "FRAME & STATE", "GAIN & BINNING", "SKY NOISE σ"]
                if lg == "en"
                else ["传感器 & 量子效率", "画幅 & 数据态", "增益 & 曝光堆栈", "背景噪声 σ"]
            )
            for kl, ktxt in zip(self._tele_key_labels, tele_keys):
                kl.setText(ktxt)

            self.hist_spark.set_language(lg)
            self.viewport.set_language(lg)

            self.btn_reload.setText(tr(lg, "↻ 刷新 Siril", "↻ Sync Siril"))
            self.btn_reload.setToolTip(
                tr(
                    lg,
                    "重新从 Siril 当前活动视口读取 FITS 图像与星点信息",
                    "Reload active FITS image and star list from Siril viewport",
                )
            )
            self.btn_open_fits.setText(tr(lg, "＋ 打开 .FIT", "＋ Open .FIT"))
            self.btn_open_fits.setToolTip(
                tr(
                    lg,
                    "加载本地 .fit / .fits 文件（若 Siril 当前无图将自动同步载入 Siril）",
                    "Open a local .fit / .fits file (auto-loads into Siril when Siril viewport is empty)",
                )
            )
            self.btn_save_fits.setText(tr(lg, "💾 保存 .FIT", "💾 Save .FIT"))
            self.btn_save_fits.setToolTip(
                tr(
                    lg,
                    "将当前/处理后的 32-bit FITS 图像及完整 FITS 头文件保存到磁盘",
                    "Save current or processed 32-bit FITS image with full FITS header to disk",
                )
            )
            self.btn_lang.setText("🌐 中文" if lg == "en" else "🌐 EN")
            self.btn_lang.setToolTip(
                "Switch UI language to Simplified Chinese (切换为简体中文)"
                if lg == "en"
                else "一键切换界面语言为英文 (Switch UI to English)"
            )
            self.btn_theme.setToolTip(
                tr(
                    lg,
                    "一键切换：深空黑曜石 / 暗夜红光护眼 / 极简星光白",
                    "Cycle studio theme: Deep Obsidian / Night-Vision Red / Starlight White",
                )
            )

            # 5 Navigation Rail Buttons
            nav_txts = (
                ["✦ BlurX", "★ StarX", "◆ NoiseX", "▶ Pipeline", "▤ Batch"]
                if lg == "en"
                else ["✦ BlurX", "★ StarX", "◆ NoiseX", "▶ 单图流水线", "▤ 批量处理"]
            )
            for b, nt in zip(self.nav_btns, nav_txts):
                b.setText(nt)

            # Viewport Header & Bottom Controls
            self.lbl_vp_title.setText(
                tr(
                    lg,
                    "✦ 交互式前后拉帘对比视口 (拖动分隔线对比 • 点击画面移动 3× 放大镜)",
                    "✦ Split-Curtain Viewport (Drag Divider • Click Canvas to Move 3× Loupe)",
                )
            )
            self.chk_stf.setText(tr(lg, "Auto-STF 屏幕拉伸", "Auto-STF Stretch"))
            self.chk_stf.setToolTip(
                tr(
                    lg,
                    "仅用于屏幕可视化暗弱线性星云，绝不改动底层 32-bit FITS 线性像素值",
                    "Non-destructive screen stretch for faint linear FITS visualization (never alters 32-bit FITS data)",
                )
            )
            self.chk_loupe.setText(tr(lg, "3× 双联放大镜", "3× Twin Loupe"))
            self.btn_blink.setText(tr(lg, "按住看原片 (Blink)", "Hold to Blink Input"))
            self.btn_blink.setToolTip(
                tr(
                    lg,
                    "按住鼠标瞬间切换全屏原始输入，松开恢复前后对比 (Blink Compare)",
                    "Press and hold to view full-frame original input; release to restore Before/After split",
                )
            )

            self.btn_reset.setText(tr(lg, "↺ 恢复原图", "↺ Reset Preview"))
            self.btn_cancel.setText(tr(lg, "■ 中止", "■ Cancel"))
            self.chk_auto_close.setText(tr(lg, "应用后关闭", "Close After Apply"))
            self.chk_auto_close.setToolTip(
                tr(
                    lg,
                    "勾选后，全图应用完成并写回 Siril 时自动关闭本窗口并释放脚本进程；取消勾选可在全图完成后留在窗口内拉帘对比。",
                    "Automatically close this window and release the Siril script pipe once full-image processing finishes.",
                )
            )
            self.btn_close.setText(tr(lg, "关闭", "Close"))
            if self.progress_bar.value() == 0:
                self.progress_bar.setFormat(tr(lg, "就绪 • SC Astro Ready", "Ready • SC Astro AI Engine"))

            # Page Headers (BlurX / StarX / NoiseX)
            page_texts = [
                (
                    tr(
                        lg,
                        "✦ BlurXTerminator v4 — 窄带 & 宽带 LRGB 空间可变 PSF 反卷积",
                        "✦ BlurXTerminator v4 — Spatially-Variant Narrowband & LRGB Deconvolution",
                    ),
                    tr(
                        lg,
                        "逐网格拟合椭圆 Moffat PSF；窄带分波段消晕提锐，宽带 RGB 自动对齐三通道星径消除紫蓝边并保护恒星色温。",
                        "Fits a 3×3 spatial elliptical Moffat PSF field; suppresses narrowband OIII halos and aligns RGB polychromatic star FWHM to eliminate blue fringes.",
                    ),
                ),
                (
                    tr(
                        lg,
                        "★ StarX · FieldNet 去星与缩星回叠",
                        "★ StarX · FieldNet separation and recomposition",
                    ),
                    tr(
                        lg,
                        "在线性 RGB、Ha、SII、OIII 图像上分离星点。运行预览后，勾选回叠并拖动缩星强度即可查看变化。",
                        "Separate stars in linear RGB, Ha, SII and OIII. Run preview once, then enable recomposition and drag the shrink slider.",
                    ),
                ),
                (
                    tr(
                        lg,
                        "◆ NoiseX · FieldNet 线性图降噪",
                        "◆ NoiseX · FieldNet linear denoising",
                    ),
                    tr(
                        lg,
                        "逐通道估计背景与散粒噪声，按局部信号保留星核与星云纹理。彩噪参数仅用于彩色图。",
                        "Estimates sky and shot noise per channel and protects stellar cores and nebula detail. Chroma applies to color images only.",
                    ),
                ),
            ]
            for (hl, dl), (ht, dt_txt) in zip(self._page_header_labels, page_texts):
                hl.setText(ht)
                dl.setText(dt_txt)

            # Preset Chip Bars & Combo Boxes
            for chips in (self.bxt_chips, self.sxt_chips, self.nxt_chips, self.pipe_chips):
                chips.set_language(lg)
            for combo in (
                self.bxt_panel.preset_combo,
                self.sxt_panel.preset_combo,
                self.nxt_panel.preset_combo,
                self.wf_combo,
            ):
                self._localize_preset_combo(combo)

            # 11-Row Deconvolution Reference Card
            self.lbl_ref_title.setText(
                tr(
                    lg,
                    "✦ 全通道反卷积参考设定值 (窄带 Ha/OIII/SII + 宽带 L/R/G/B/RGB)",
                    "✦ Per-Channel Deconvolution Reference (Narrowband + LRGB)",
                )
            )
            vis_ref = not self._ref_table_body.isHidden()
            self.btn_ref_toggle.setText(
                ("Hide ▴" if vis_ref else "Show ▾") if lg == "en" else ("收起 ▴" if vis_ref else "展开 ▾")
            )
            ref_cols = (
                ["Channel", "Stars", "Halos", "Nonstel", "Recommended Strategy", "Preset"]
                if lg == "en"
                else ["通道 / 类型", "Stars", "Halos", "Nonstel", "策略要点", "套用"]
            )
            for cl, ctxt in zip(self._ref_col_labels, ref_cols):
                cl.setText(ctxt)
            rows_src = CHANNEL_REFERENCE_GUIDE_EN if lg == "en" else getattr(mod_bxt, "CHANNEL_REFERENCE_GUIDE", [])
            for (pill, s_lbl, nt_lbl, apply_b), row_t in zip(self._ref_row_widgets, rows_src):
                pill.setText(f"● {row_t[1]}")
                s_lbl.setText(row_t[2])
                nt_lbl.setText(row_t[5])
                apply_b.setText("Load" if lg == "en" else "载入")

            # Inner Sub-Panel 1: BlurXConfigPanel
            gpu_lbl = get_accelerator_checkbox_label(lg)
            bxt_gbs = self.bxt_panel.findChildren(QGroupBox)
            if len(bxt_gbs) >= 4:
                bxt_gbs[0].setTitle(tr(lg, "✦ 窄带与宽带反卷积预设", "✦ Deconvolution Channel Presets"))
                bxt_gbs[1].setTitle(tr(lg, "✦ 恒星 PSF 与星晕控制", "✦ Stellar PSF & Halo Control"))
                bxt_gbs[2].setTitle(tr(lg, "✦ 全场空间 PSF 建模与星云细节反卷积", "✦ Spatial PSF Field & Nonstellar Detail"))
                bxt_gbs[3].setTitle(tr(lg, "✦ 分块无缝融合与硬件加速", "✦ Seamless Hann Tiling & Hardware Engine"))
                p_lbls = bxt_gbs[0].findChildren(QLabel)
                if p_lbls:
                    p_lbls[0].setText(tr(lg, "快速预设:", "Preset:"))
            self.bxt_panel.auto_preset_btn.setText(tr(lg, "✨ 按滤镜推荐", "✨ Auto-Match"))
            self.bxt_panel.chk_correct_only.setText(
                tr(
                    lg,
                    "仅修正边缘彗差与导星拖线，不额外缩星 (Correct Only)",
                    "Correct Only — Round Coma & Guiding Elongation Without Shrinking",
                )
            )
            self.bxt_panel.row_sharpen_stars.label.setText(tr(lg, "星点锐化收紧 (Sharpen Stars):", "Sharpen Stars (FWHM):"))
            self.bxt_panel.row_adjust_halos.label.setText(tr(lg, "窄带星晕调节 (Adjust Halos):", "Adjust Star Halos:"))
            self.bxt_panel.chk_auto_psf.setText(tr(lg, "自动全场 3×3 网格 PSF 探测", "Auto Spatial 3×3 Moffat PSF"))
            self.bxt_panel.chk_dark_ringing.setText(tr(lg, "熊猫眼暗环抑制保护", "Dark Ringing Guard"))
            self.bxt_panel.chk_rgb_align.setText(
                tr(
                    lg,
                    "宽带 RGB 三通道星径自动对齐消色边 (以最锐通道 FWHM 消除蓝紫星边)",
                    "RGB Polychromatic Star-FWHM Alignment (Eliminate Blue/Violet Fringes)",
                )
            )
            self.bxt_panel.row_manual_fwhm.label.setText(tr(lg, "手动 PSF 直径 (Manual FWHM):", "Manual PSF FWHM (px):"))
            self.bxt_panel.row_sharpen_nonstellar.label.setText(
                tr(lg, "星云结构锐化 (Nonstellar):", "Sharpen Nonstellar Detail:")
            )
            self.bxt_panel.chk_use_gpu.setText(gpu_lbl)

            # Inner Sub-Panel 2: StarXConfigPanel & 9-Row StarX 6-Channel Reference Card
            self.lbl_sxt_ref_title.setText(
                tr(
                    lg,
                    "✦ 六通道去星与消鬼影参考设定值 (R / G / B / Ha / OIII / SII)",
                    "✦ 6-Channel Star & Ghost-Halo Reference (R / G / B / Ha / OIII / SII)",
                )
            )
            vis_sxt_ref = not self._sxt_ref_table_body.isHidden()
            self.btn_sxt_ref_toggle.setText(
                ("Hide ▴" if vis_sxt_ref else "Show ▾") if lg == "en" else ("收起 ▴" if vis_sxt_ref else "展开 ▾")
            )
            sxt_ref_cols = (
                ["Channel", "Halo", "Guard", "Mode", "Recommended Strategy", "Preset"]
                if lg == "en"
                else ["通道 / 类型", "Halo", "Guard", "Mode", "策略要点", "套用"]
            )
            for cl, ctxt in zip(self._sxt_ref_col_labels, sxt_ref_cols):
                cl.setText(ctxt)
            sxt_rows_src = (
                STARX_CHANNEL_REFERENCE_GUIDE_EN
                if lg == "en"
                else getattr(mod_sxt, "STARX_CHANNEL_REFERENCE_GUIDE", [])
            )
            for (pill, nt_lbl, apply_b), row_t in zip(self._sxt_ref_row_widgets, sxt_rows_src):
                pill.setText(f"● {row_t[1]}")
                nt_lbl.setText(row_t[5])
                apply_b.setText("Load" if lg == "en" else "载入")

            sxt_gbs = self.sxt_panel.findChildren(QGroupBox)
            if len(sxt_gbs) >= 4:
                sxt_gbs[0].setTitle(tr(lg, "✦ 六通道无损去星预设", "✦ 6-Channel Star Removal Presets"))
                sxt_gbs[1].setTitle(tr(lg, "✦ 星点层与缩星回叠", "✦ Star Layer & Recomposition"))
                sxt_gbs[2].setTitle(tr(lg, "✦ 波长策略、偏心鬼影消除与细丝保护", "✦ Channel Band, Ghost-Halo Clean & Filament Guard"))
                sxt_gbs[3].setTitle(tr(lg, "✦ 分块无缝融合与硬件加速", "✦ Seamless Hann Tiling & Hardware Engine"))
                sp_lbls = sxt_gbs[0].findChildren(QLabel)
                if sp_lbls:
                    sp_lbls[0].setText(tr(lg, "快速预设:", "Preset:"))
                st_lbls = sxt_gbs[1].findChildren(QLabel)
                if st_lbls:
                    st_lbls[0].setText(tr(lg, "星点保存路径:", "Star Layer Path:"))
            if hasattr(self.sxt_panel, "lbl_filter_override"):
                self.sxt_panel.lbl_filter_override.setText(tr(lg, "通道波长策略:", "Channel Band:"))
            self.sxt_panel.auto_preset_btn.setText(tr(lg, "✨ 按通道推荐", "✨ Auto-Match"))
            self.sxt_panel.chk_generate_stars.setText(
                tr(
                    lg,
                    "生成并自动保存独立星点 FITS 文件 (stars_<stem>.fit)",
                    "Generate & Save Extracted Star Layer FITS (stars_<stem>.fit)",
                )
            )
            ph = self.sxt_panel.stars_path_edit.placeholderText()
            if "自动保存" in ph or "Auto-saved" in ph:
                self.sxt_panel.stars_path_edit.setPlaceholderText(
                    tr(lg, "自动保存至工作目录: stars_<stem>.fit", "Auto-saved to working folder: stars_<stem>.fit")
                )
            self.sxt_panel.browse_stars_btn.setText(tr(lg, "浏览...", "Browse..."))
            self.sxt_panel.chk_unscreen.setText(
                tr(
                    lg,
                    "非线性反滤色去星 (Unscreen Stars — 仅用于已拉伸图；线性图请保持关闭)",
                    "Unscreen Stars (Stretched Images Only — Keep OFF for Linear Flux I - N)",
                )
            )
            self.pipe_recombine.setText(tr(lg, "最后缩星回叠（需启用去星）", "Add reduced stars last (requires StarX)"))
            self.pipe_shrink.label.setText(tr(lg, "缩星强度", "Star reduction"))
            self.sxt_panel.chk_recombine.setText(tr(lg, "预览和应用缩星回叠图（导出保留完整星点）",
                                                    "Preview and apply recomposition (export full stars)"))
            self.sxt_panel.row_shrink.label.setText(tr(lg, "缩星强度  0 原星 · 1 最强", "Shrink  0 full · 1 strongest"))
            self.sxt_panel.row_shrink.setToolTip(tr(lg, "首次预览后拖动可直接更新。关闭回叠可查看无星图。",
                                                     "Drag after preview for live updates. Uncheck to see starless."))
            self.sxt_panel.chk_large_overlap.setText(tr(lg, "大重叠与双方向推理（线性图）",
                                                       "Large overlap and two orientations (linear data)"))
            if hasattr(self.sxt_panel, "row_halo_suppression"):
                self.sxt_panel.row_halo_suppression.label.setText(
                    tr(lg, "大光晕与干涉鬼影消除 (Halo Clean):", "Halo & Filter-Ghost Clean:")
                )
            self.sxt_panel.row_protect_hii.label.setText(
                tr(lg, "细丝与星系旋臂保护 (Filament Guard):", "Anisotropic Filament / Galaxy Guard:")
            )
            self.sxt_panel.chk_use_gpu.setText(gpu_lbl)

            # Inner Sub-Panel 3: NoiseXConfigPanel & 10-Row NoiseX Reference Card
            self.lbl_nxt_ref_title.setText(
                tr(
                    lg,
                    "✦ 全通道降噪参考设定值 (窄带 + 宽带 L/R/G/B + RGB 彩噪解耦)",
                    "✦ Per-Channel Denoise Reference (NB + LRGB + RGB)",
                )
            )
            vis_nxt_ref = not self._nxt_ref_table_body.isHidden()
            self.btn_nxt_ref_toggle.setText(
                ("Hide ▴" if vis_nxt_ref else "Show ▾") if lg == "en" else ("收起 ▴" if vis_nxt_ref else "展开 ▾")
            )
            nxt_ref_cols = (
                ["Channel", "Denoise", "Detail", "Chroma", "Recommended Strategy", "Preset"]
                if lg == "en"
                else ["通道 / 类型", "Denoise", "Detail", "Chroma", "策略要点", "套用"]
            )
            for cl, ctxt in zip(self._nxt_ref_col_labels, nxt_ref_cols):
                cl.setText(ctxt)
            nxt_rows_src = (
                NOISEX_CHANNEL_REFERENCE_GUIDE_EN
                if lg == "en"
                else getattr(mod_nxt, "NOISEX_CHANNEL_REFERENCE_GUIDE", [])
            )
            for (pill, nt_lbl, apply_b), row_t in zip(self._nxt_ref_row_widgets, nxt_rows_src):
                pill.setText(f"● {row_t[1]}")
                nt_lbl.setText(row_t[5])
                apply_b.setText("Load" if lg == "en" else "载入")

            nxt_gbs = self.nxt_panel.findChildren(QGroupBox)
            if len(nxt_gbs) >= 4:
                nxt_gbs[0].setTitle(tr(lg, "✦ 窄带与宽带 LRGB / RGB 降噪预设", "✦ Narrowband + Broadband RGB Denoise Presets"))
                nxt_gbs[1].setTitle(tr(lg, "✦ 明度散粒降噪、微结构保护与 RGB 彩噪解耦", "✦ Luma Denoise, Detail Guard + RGB Chroma Clean"))
                nxt_gbs[2].setTitle(tr(lg, "✦ 传感器量子效率先验与热噪点清理", "✦ Sensor QE Noise Profile + RTS Pre-Filter"))
                nxt_gbs[3].setTitle(tr(lg, "✦ 分块无缝融合与硬件加速", "✦ Seamless Hann Tiling + Hardware Engine"))
                np_lbls = nxt_gbs[0].findChildren(QLabel)
                if np_lbls:
                    np_lbls[0].setText(tr(lg, "快速预设:", "Preset:"))
                nf_lbls = nxt_gbs[2].findChildren(QLabel)
                if nf_lbls:
                    nf_lbls[0].setText(tr(lg, "滤镜量子效率模型:", "Filter QE Profile:"))
            self.nxt_panel.auto_preset_btn.setText(tr(lg, "✨ 按滤镜推荐", "✨ Auto-Match"))
            self.nxt_panel.row_denoise.label.setText(tr(lg, "明度/单通道降噪 (Luma Denoise):", "Luma / Mono Denoise:"))
            self.nxt_panel.row_detail.label.setText(tr(lg, "暗部微结构保护 (Detail Guard):", "Faint Detail Preservation:"))
            if hasattr(self.nxt_panel, "row_chroma_denoise"):
                self.nxt_panel.row_chroma_denoise.label.setText(
                    tr(lg, "RGB 彩噪专项抑制 (Chroma Denoise):", "RGB Chroma Mottle Clean:")
                )
            self.nxt_panel.chk_nb_model.setText(tr(
                lg, "窄带弱信号降噪 NarrowbandNet（Ha、OIII、SII）",
                "NarrowbandNet for faint mono Ha, OIII and SII"
            ))
            self.nxt_panel.chk_nb_model.setToolTip(tr(
                lg, "无 FILTER 头时请选择对应窄带或 Narrowband。取消勾选可使用旧版 FieldNet 对比。",
                "For untagged mono data choose the filter or Narrowband. Uncheck to compare with FieldNet."
            ))
            self.nxt_panel.chk_rts_clean.setText(
                tr(
                    lg,
                    "启用 ASI294MM Pro (IMX492) RTS 随机电报暖噪点预清理",
                    "Enable ASI294MM Pro (IMX492) RTS Warm-Pixel Pre-Filter",
                )
            )
            self.nxt_panel.chk_use_gpu.setText(gpu_lbl)

            # Tab 3: Pipeline Page
            self.lbl_wf_title.setText(
                tr(
                    lg,
                    "▶ 一键深空黄金流水线 (1-Click Studio Pipeline)",
                    "▶ 1-Click Astrophotography Golden Pipeline",
                )
            )
            self.lbl_wf_desc.setText(
                tr(
                    lg,
                    "先去星，再对无星图降噪。勾选回叠后，最后加入缩小的星点。",
                    "StarX separates the stars. NoiseX processes the starless image. Optionally add reduced stars last.",
                )
            )
            self.wf_auto_btn.setText(tr(lg, "★ 智能匹配滤镜", "★ Auto-Match"))
            self.chk_pipe_bxt.setText(
                tr(
                    lg,
                    "① BlurXTerminator — 全视场椭圆 PSF 反卷积与星点修圆",
                    "① BlurXTerminator — Spatial Elliptical PSF Deconvolution",
                )
            )
            self.chk_pipe_sxt.setText(
                tr(
                    lg,
                    "② StarX · 分离星点并按设置回叠",
                    "② StarX · Separate and optionally recompose stars",
                )
            )
            self.chk_pipe_nxt.setText(
                tr(
                    lg,
                    "③ NoiseX · 自适应降噪",
                    "③ NoiseX · Adaptive denoising",
                )
            )
            for eb in self._pipe_edit_btns:
                eb.setText(tr(lg, "精调参数 ▸", "Configure ▸"))

            # Tab 4: Batch Page
            self.lbl_batch_title.setText(
                tr(
                    lg,
                    "▤ 批量文件后缀路由工作台 (Suffix-Routed & Universal Batch Mode)",
                    "▤ Suffix-Routed & Universal Multi-File Batch Processor",
                )
            )
            self.lbl_batch_desc.setText(
                tr(
                    lg,
                    "扫描文件夹或多文件批量处理：支持按文件尾部后缀 (*_Ha / *_OIII / *_SII / *_L / *_R / *_G / *_B) 自动分配通道参数，未匹配后缀自动采用「通用均衡默认」。",
                    "Batch-process folders or multiple FITS stacks: routes trailing suffixes (*_Ha / *_OIII / *_SII / *_L / *_R / *_G / *_B) to per-channel profiles, falling back to Universal Balanced.",
                )
            )
            self.batch_in_edit.setPlaceholderText(
                tr(lg, "选择待批处理的 FITS 文件夹或多文件...", "Select input FITS folder or multiple .fit/.fits files...")
            )
            self.btn_batch_pick_dir.setText(tr(lg, "选择目录", "Folder..."))
            self.btn_batch_pick_files.setText(tr(lg, "选多文件", "Files..."))
            self.lbl_batch_out.setText(tr(lg, "输出目录:", "Output Dir:"))
            self.batch_out_edit.setPlaceholderText(
                tr(lg, "默认输出到 <输入目录>/sc_astro_out", "Default: <input_folder>/sc_astro_out")
            )
            self.btn_batch_pick_out.setText(tr(lg, "浏览", "Browse"))
            self.lbl_batch_ext.setText(tr(lg, "文件扩展名:", "Extensions:"))
            self.btn_batch_rescan.setText(tr(lg, "↻ 扫描队列", "↻ Scan Queue"))
            self.chk_batch_by_suffix.setText(
                tr(
                    lg,
                    "按文件后缀自动匹配通道策略 (未匹配走「通用均衡」，关闭则统一用当前参数)",
                    "Auto-route by filename suffix (Unmatched → Universal; OFF → uniform UI)",
                )
            )
            self.lbl_batch_suf.setText(tr(lg, "自定义后缀补充:", "Custom Suffixes:"))
            self.batch_suffix_edit.setPlaceholderText(
                tr(lg, "可选，如: _h=Ha, _o=OIII, _s=SII, _lum=L", "Optional, e.g.: _h=Ha, _o=OIII, _s=SII, _lum=L")
            )
            self.lbl_batch_stages.setText(tr(lg, "执行模块:", "Stages:"))
            self.chk_batch_bxt.setText(tr(lg, "BlurX 反卷积", "BlurX Deconv"))
            self.chk_batch_sxt.setText(tr(lg, "StarX 去星(导星层)", "StarX (+Stars)"))
            self.chk_batch_nxt.setText(tr(lg, "NoiseX 降噪", "NoiseX Denoise"))
            self.batch_table.setHorizontalHeaderLabels(
                ["File Name", "Matched Suffix", "Channel Profile", "Status"]
                if lg == "en"
                else ["文件名", "后缀识别", "应用通道策略", "状态"]
            )
            self._rebuild_batch_table()

            self._update_pipeline_cards()
            self._apply_current_theme()
            self._switch_tab(self.stack.currentIndex())

        @property
        def current_theme(self) -> str:
            return self._theme_cycle[self._theme_idx]

        def _apply_current_theme(self) -> None:
            th = self.current_theme
            self.setStyleSheet(build_nebula_glass_stylesheet(th))
            self.viewport.set_theme(th)
            if self._lang == "en":
                labels = {
                    "obsidian": "✦ Obsidian",
                    "night_red": "● Night Red",
                    "daylight": "☀ Starlight",
                }
            else:
                labels = {
                    "obsidian": "✦ 黑曜石",
                    "night_red": "● 暗夜红",
                    "daylight": "☀ 星光白",
                }
            self.btn_theme.setText(labels.get(th, "✦ Theme"))
            self._refresh_hud_labels()

        def _cycle_theme(self) -> None:
            self._theme_idx = (self._theme_idx + 1) % len(self._theme_cycle)
            self._apply_current_theme()

        def _switch_tab(self, idx: int) -> None:
            idx = max(0, min(4, int(idx)))
            self.stack.setCurrentIndex(idx)
            for i, b in enumerate(self.nav_btns):
                b.setChecked(i == idx)
            lg = self._lang
            if idx == 0:
                self.btn_preview.setText(tr(lg, "✦ 预览 BlurX 拉帘对比", "✦ Preview BlurX ROI"))
                self.btn_apply.setText(tr(lg, "▶ 应用 BlurX 到全图", "▶ Apply BlurX to Image"))
            elif idx == 1:
                if self.sxt_panel.chk_recombine.isChecked():
                    self.btn_preview.setText(tr(lg, "★ 预览缩星回叠", "★ Preview Recomposition"))
                    self.btn_apply.setText(tr(lg, "▶ 应用缩星回叠到全图", "▶ Apply Recomposition"))
                else:
                    self.btn_preview.setText(tr(lg, "★ 预览 StarX 去星对比", "★ Preview StarX ROI"))
                    self.btn_apply.setText(tr(lg, "▶ 应用 StarX 到全图", "▶ Apply StarX to Image"))
            elif idx == 2:
                self.btn_preview.setText(tr(lg, "◆ 预览 NoiseX 降噪对比", "◆ Preview NoiseX ROI"))
                self.btn_apply.setText(tr(lg, "▶ 应用 NoiseX 到全图", "▶ Apply NoiseX to Image"))
            elif idx == 3:
                self.btn_preview.setText(tr(lg, "✦ 预览全流程拉帘对比", "✦ Preview Full Pipeline"))
                self.btn_apply.setText(tr(lg, "▶ 一键执行全流程", "▶ Run Full Pipeline"))
            else:
                self.btn_preview.setText(tr(lg, "↻ 重新扫描目录队列", "↻ Rescan Batch Queue"))
                self.btn_apply.setText(tr(lg, "▶ 开始批量处理队列", "▶ Start Batch Queue"))

        def _refresh_hud_labels(self) -> None:
            use_gpu = self.bxt_panel.chk_use_gpu.isChecked()
            dinfo = get_device_info(use_gpu=use_gpu)
            dev_tag = str(dinfo.get("device", "cpu")).upper()
            dev_name = str(dinfo.get("name", "CPU")).replace("NVIDIA GeForce ", "").strip()
            fp_tag = " FP16" if dinfo.get("fp16") else ""
            if dev_tag in ("MPS", "COREML"):
                self.lbl_device_pill.setText(f"★ {dev_name}{fp_tag}")
            elif dev_tag == "CUDA":
                self.lbl_device_pill.setText(f"✦ {dev_name}{fp_tag}")
            else:
                self.lbl_device_pill.setText(f"• {dev_name}")

            ctx = self.fits_ctx
            if ctx is None:
                self.lbl_filter_pill.setText(tr(self._lang, "未加载 FITS", "NO FITS LOADED"))
                self.lbl_filter_pill.setStyleSheet(
                    "background:#1e293b; color:#94a3b8; border-radius:6px; padding:3px 9px; font-weight:700;"
                )
                self.val_cam.setText(tr(self._lang, "等待图像...", "Awaiting FITS..."))
                self.val_dim.setText("--")
                self.val_gain.setText("--")
                self.val_noise.setText("--")
                self.hist_spark.set_histograms(None, None, theme=self.current_theme)
                return

            disp_band = getattr(ctx, "channel_band", ctx.filter_name) or ctx.filter_name
            fg, bg = filter_accent_colors(disp_band, theme=self.current_theme)
            if disp_band in ("Universal", "Broadband"):
                self.lbl_filter_pill.setText(
                    tr(self._lang, f"● 通用图像 ({ctx.channels}ch)", f"● Universal ({ctx.channels}ch)")
                )
            elif disp_band in ("RGB", "SHO", "HOO"):
                self.lbl_filter_pill.setText(f"● {disp_band} ({ctx.channels}ch)")
            else:
                self.lbl_filter_pill.setText(f"● {disp_band} ({ctx.wavelength_nm:.1f}nm)")
            self.lbl_filter_pill.setStyleSheet(
                f"background:{bg}; color:{fg}; border:1px solid {fg}; border-radius:6px; padding:3px 9px; font-weight:800;"
            )
            self.val_cam.setText(f"{ctx.camera[:15]} (QE {ctx.qe*100:.0f}%)")
            lin_str = "Linear" if ctx.is_linear else "Stretched"
            self.val_dim.setText(f"{ctx.width}×{ctx.height}×{ctx.channels} ({lin_str})")
            hcg_str = "HCG" if ctx.hcg_active else "LCG"
            self.val_gain.setText(f"Gain {ctx.gain} {hcg_str} • Bin{ctx.binning}")
            self.val_noise.setText(f"σ = {ctx.bg_sigma:.5f}")

            h_bef = compute_log_histogram(self.orig_pixels)
            h_aft = compute_log_histogram(self.viewport_pixels) if self.preview_active else None
            self.hist_spark.set_histograms(h_bef, h_aft, theme=self.current_theme)

        def _update_pipeline_cards(self) -> None:
            self.lbl_pipe_bxt.setText(f"  ▸ {self.bxt_panel.summary_text()}")
            self.lbl_pipe_sxt.setText(f"  ▸ {self.sxt_panel.summary_text()}")
            self.lbl_pipe_nxt.setText(f"  ▸ {self.nxt_panel.summary_text()}")

        def _auto_match_single(self, panel: Any) -> None:
            if self.fits_ctx is not None:
                chosen = panel.apply_recommended_for_context(self.fits_ctx)
                self._update_pipeline_cards()
                self.progress_bar.setFormat(
                    tr(self._lang, f"✨ 已智能匹配滤镜预设: {chosen}", f"✨ Auto-matched filter preset: {chosen}")
                )

        def _on_workflow_preset_changed(self, title: str) -> None:
            canon = canonical_preset_key(title)
            wf = mod_suite.SUITE_WORKFLOW_PRESETS.get(canon)
            if not wf:
                return
            self.pipe_chips.sync_active_key(canon)
            self.chk_pipe_bxt.setChecked(bool(wf["run_bxt"]))
            self.chk_pipe_sxt.setChecked(bool(wf["run_sxt"]))
            self.chk_pipe_nxt.setChecked(bool(wf["run_nxt"]))
            self._select_combo_preset(self.bxt_panel.preset_combo, wf["bxt_preset"])
            self._select_combo_preset(self.sxt_panel.preset_combo, wf["sxt_preset"])
            self._select_combo_preset(self.nxt_panel.preset_combo, wf["nxt_preset"])
            self._update_pipeline_cards()

        def _apply_recommended_workflow(self) -> None:
            if self.fits_ctx is not None:
                rec = mod_suite.recommend_suite_workflow_for_context(self.fits_ctx)
                self._select_combo_preset(self.wf_combo, rec)
                self._on_workflow_preset_changed(rec)
                disp = localized_preset_label(rec, self._lang)
                self.progress_bar.setFormat(
                    tr(self._lang, f"✨ 已匹配流水线: {disp}", f"✨ Auto-matched pipeline: {disp}")
                )

        # -----------------------------------------------------------------
        # FITS Loading, Live Siril Auto-Sync (Single Image + Sequence) & Safe Save
        # -----------------------------------------------------------------
        def _siril_has_single_image(self) -> bool:
            if self.siril is None:
                return False
            try:
                return bool(self.siril.is_image_loaded())
            except Exception:
                return False

        def _siril_has_sequence(self) -> bool:
            if self.siril is None or not hasattr(self.siril, "is_sequence_loaded"):
                return False
            try:
                return bool(self.siril.is_sequence_loaded())
            except Exception:
                return False

        def _probe_siril_center_fingerprint(
            self, arr_shape: Optional[Tuple[int, ...]]
        ) -> Optional[Tuple[float, float, float]]:
            if self.siril is None or arr_shape is None or len(arr_shape) not in (2, 3):
                return None
            h, w = int(arr_shape[-2]), int(arr_shape[-1])
            if h <= 0 or w <= 0:
                return None
            rw, rh = min(64, w), min(64, h)
            cx, cy = (w - rw) // 2, (h - rh) // 2
            try:
                patch = self.siril.get_image_pixeldata(shape=[cx, cy, rw, rh])
            except Exception:
                return None
            if patch is None:
                return None
            p32 = np.asarray(patch, dtype=np.float32)
            if p32.size == 0:
                return None
            return (
                round(float(np.mean(p32)), 7),
                round(float(np.std(p32)), 7),
                round(float(np.max(p32)), 7),
            )

        def _probe_siril_signature(self, include_seq_frame: bool = False) -> Tuple[Any, ...]:
            if self.siril is None:
                return ("none",)
            if self._siril_has_single_image():
                fn = ""
                try:
                    fn = str(self.siril.get_image_filename() or "")
                except Exception:
                    fn = ""
                shp = None
                if hasattr(self.siril, "get_image_shape"):
                    try:
                        shp = self.siril.get_image_shape()
                    except Exception:
                        shp = None
                return ("siril", fn, shp)
            if self._siril_has_sequence():
                if include_seq_frame and hasattr(self.siril, "get_seq"):
                    try:
                        seq = self.siril.get_seq()
                        if seq is not None:
                            cur = max(0, int(getattr(seq, "current", 0)))
                            sname = str(getattr(seq, "seqname", "") or "")
                            return (
                                "siril_seq",
                                sname,
                                cur,
                                int(getattr(seq, "rx", 0)),
                                int(getattr(seq, "ry", 0)),
                            )
                    except Exception:
                        pass
                return ("siril_seq_present",)
            return ("none",)

        def _check_siril_auto_sync(self, deep_check: bool = False) -> bool:
            """Automatically sync when the user opens, switches, or edits a FITS image/sequence in Siril."""
            if self.siril is None or self._sync_in_progress:
                return False
            if (self._worker is not None and self._worker.isRunning()) or (
                self._batch_worker is not None and self._batch_worker.isRunning()
            ):
                return False
            if self._roi_preview_dirty:
                return False

            self._sync_in_progress = True
            try:
                sig = self._probe_siril_signature(include_seq_frame=deep_check)
                kind = sig[0]
                if kind == "siril":
                    if self._image_source == "local":
                        # Only override an intentionally opened local FITS when Siril switches to a NEW image
                        if sig != self._siril_sync_sig:
                            return self._reload_from_siril(initial=False, silent_if_empty=True)
                        return False
                    if (
                        self._image_source != "siril"
                        or self.orig_pixels is None
                        or sig != self._siril_sync_sig
                    ):
                        return self._reload_from_siril(initial=(self.orig_pixels is None), silent_if_empty=True)
                    if deep_check and self.orig_pixels is not None:
                        curr_fp = self._probe_siril_center_fingerprint(self.orig_pixels.shape)
                        if (
                            curr_fp is not None
                            and self._siril_center_fp is not None
                            and curr_fp != self._siril_center_fp
                        ):
                            return self._reload_from_siril(initial=False, silent_if_empty=True)
                    return False

                if kind in ("siril_seq", "siril_seq_present"):
                    if self._image_source == "local":
                        if kind == "siril_seq" and sig != self._siril_sync_sig:
                            return self._reload_from_siril(initial=False, silent_if_empty=True)
                        return False
                    if self._image_source != "siril_seq" or self.orig_pixels is None:
                        return self._reload_from_siril(initial=(self.orig_pixels is None), silent_if_empty=True)
                    if kind == "siril_seq" and sig != self._siril_sync_sig:
                        return self._reload_from_siril(initial=False, silent_if_empty=True)
                    return False

                # Siril currently has neither single image nor sequence loaded:
                # Never wipe an already-loaded local FITS; just mark signature so next Siril open auto-syncs!
                if self._image_source in ("siril", "siril_seq"):
                    self._siril_sync_sig = ("none",)
                return False
            except Exception:
                return False
            finally:
                self._sync_in_progress = False

        def _reload_from_siril(self, initial: bool = False, silent_if_empty: bool = False) -> bool:
            if self._worker is not None and self._worker.isRunning():
                return False
            if self.siril is None:
                if not initial and not silent_if_empty:
                    self._open_local_fits_dialog()
                return False
            if not initial and self.preview_active and self._roi_preview_dirty:
                self._restore_original_preview(silent=True)

            pixels = None
            loaded_mode = "none"
            seq_frame_idx: Optional[int] = None
            seq_sig: Optional[Tuple[Any, ...]] = None
            kw_obj: Any = None
            hdr_str: Optional[str] = None
            hdr_obj: Any = None
            fname: Optional[str] = None

            # 1. Primary path: Siril active single image
            has_single = self._siril_has_single_image()
            if has_single:
                try:
                    pixels = self.siril.get_image_pixeldata()
                except Exception:
                    pixels = None
                if pixels is not None and getattr(pixels, "size", 0) > 0:
                    loaded_mode = "siril"
                    try:
                        kw_obj = self.siril.get_image_keywords()
                    except Exception:
                        kw_obj = None
                    try:
                        hdr_str = self.siril.get_image_fits_header(return_as="str")
                    except Exception:
                        hdr_str = None
                    hdr_obj = _parse_fits_header_string(hdr_str)
                    try:
                        fname = self.siril.get_image_filename()
                    except Exception:
                        fname = None

            # 2. Fallback path A: Active Siril sequence frame (`is_image_loaded()==False`, `is_sequence_loaded()==True`)
            if loaded_mode == "none" and self._siril_has_sequence():
                try:
                    seq = self.siril.get_seq() if hasattr(self.siril, "get_seq") else None
                    frame_idx = max(0, int(getattr(seq, "current", 0))) if seq is not None else 0
                    num_frames = int(getattr(seq, "number", 0)) if seq is not None else 0
                    if num_frames > 0:
                        frame_idx = min(frame_idx, num_frames - 1)
                    if hasattr(self.siril, "get_seq_frame_pixeldata"):
                        pixels = self.siril.get_seq_frame_pixeldata(frame_idx)
                    if pixels is not None and getattr(pixels, "size", 0) > 0:
                        loaded_mode = "siril_seq"
                        seq_frame_idx = frame_idx
                        if hasattr(self.siril, "get_seq_frame_header"):
                            try:
                                hdr_str = self.siril.get_seq_frame_header(frame_idx, return_as="str")
                            except Exception:
                                hdr_str = None
                        hdr_obj = _parse_fits_header_string(hdr_str)
                        if hasattr(self.siril, "get_seq_frame_filename"):
                            try:
                                fname = self.siril.get_seq_frame_filename(frame_idx)
                            except Exception:
                                fname = None
                        if not fname and seq is not None:
                            fname = str(getattr(seq, "seqname", "") or f"seq_frame_{frame_idx + 1}.fit")
                        seq_sig = (
                            "siril_seq",
                            str(getattr(seq, "seqname", "") or ""),
                            frame_idx,
                            int(getattr(seq, "rx", 0)),
                            int(getattr(seq, "ry", 0)),
                        )
                except Exception:
                    pixels = None
                    loaded_mode = "none"

            # 3. Fallback path B: Direct `get_image_pixeldata()` probe in case `is_image_loaded()` raised transiently
            if loaded_mode == "none" and not has_single:
                try:
                    probe_px = self.siril.get_image_pixeldata()
                    if probe_px is not None and getattr(probe_px, "size", 0) > 0:
                        pixels = probe_px
                        loaded_mode = "siril"
                        try:
                            kw_obj = self.siril.get_image_keywords()
                        except Exception:
                            kw_obj = None
                        try:
                            hdr_str = self.siril.get_image_fits_header(return_as="str")
                        except Exception:
                            hdr_str = None
                        hdr_obj = _parse_fits_header_string(hdr_str)
                        try:
                            fname = self.siril.get_image_filename()
                        except Exception:
                            fname = None
                except Exception:
                    pass

            if loaded_mode == "none" or pixels is None or getattr(pixels, "size", 0) == 0:
                if silent_if_empty and self.orig_pixels is not None:
                    return False
                self.orig_pixels = None
                self._clear_star_preview()
                self.viewport_pixels = None
                self.fits_ctx = None
                self._image_source = "none"
                self._siril_seq_frame = None
                self._siril_sync_sig = ("none",)
                self._siril_center_fp = None
                self.btn_save_fits.setEnabled(False)
                self.viewport.set_images(None, None)
                self._refresh_hud_labels()
                if not initial and not silent_if_empty:
                    self.progress_bar.setValue(0)
                    self.progress_bar.setFormat(
                        tr(
                            self._lang,
                            "Siril 当前未打开图像 — 请在 Siril 打开 .fit（会自动同步）或点击「打开 .FIT」",
                            "No active image in Siril — open a .fit in Siril (auto-syncs) or click 'Open .FIT'",
                        )
                    )
                return False

            self.keywords = kw_obj
            self.header_str = hdr_str
            self.header_obj = hdr_obj
            self.filename = fname
            self._image_source = loaded_mode
            self._siril_seq_frame = seq_frame_idx
            self._clear_star_preview()
            self.orig_pixels = _normalize_siril_array(pixels).copy()
            self.viewport_pixels = self.orig_pixels.copy()
            self.preview_active = False
            self._roi_preview_dirty = False
            self.btn_reset.setEnabled(False)
            self.btn_save_fits.setEnabled(True)
            self.cached_siril_stars = None

            hdr_dict = dict(self.header_obj) if self.header_obj is not None else None
            self.fits_ctx = analyze_fits_context(
                self.orig_pixels,
                keywords=self.keywords,
                header_dict=hdr_dict,
            )
            default_stars_fp, _ = mod_sxt.compute_siril_stars_filepath(self.siril, self.filename)
            self.sxt_panel.set_default_stars_path_hint(default_stars_fp)

            if loaded_mode == "siril":
                self._siril_sync_sig = self._probe_siril_signature(include_seq_frame=False)
                self._siril_center_fp = self._probe_siril_center_fingerprint(self.orig_pixels.shape)
            else:
                self._siril_sync_sig = seq_sig or ("siril_seq_present",)
                self._siril_center_fp = None

            # Single-file mode prioritizes Universal Balanced generality unless explicit FITS FILTER header exists
            if initial and getattr(self.fits_ctx, "channel_band", "Universal") != "Universal":
                self._apply_recommended_workflow()
                self.bxt_panel.apply_recommended_for_context(self.fits_ctx)
                self._update_pipeline_cards()

            self.viewport.set_images(self.orig_pixels, None)
            self._refresh_hud_labels()
            self.progress_bar.setValue(0)
            disp_name = Path(str(self.filename)).name if self.filename else "Siril FITS"
            if loaded_mode == "siril_seq":
                f_no = (seq_frame_idx or 0) + 1
                self.progress_bar.setFormat(
                    tr(
                        self._lang,
                        f"已自动同步 Siril 序列帧 #{f_no}: {disp_name} • 应用后将保存并载入 Siril",
                        f"Synced Siril sequence frame #{f_no}: {disp_name} • Apply saves & loads into Siril",
                    )
                )
            else:
                self.progress_bar.setFormat(
                    tr(
                        self._lang,
                        f"已自动同步 Siril 图像: {disp_name} • 可点击预览对比或直接应用",
                        f"Synced Siril FITS: {disp_name} • Click 'Preview ROI' or 'Apply'",
                    )
                )
            return True

        def _resolve_default_save_path(self, suffix_tag: str = "sc") -> Path:
            out_dir: Optional[Path] = None
            stem = "sc_astro_image"
            if self.filename and str(self.filename).strip():
                p_fn = Path(str(self.filename).strip())
                clean_stem = p_fn.stem
                while clean_stem.lower().endswith((".fit", ".fits", ".fts")):
                    clean_stem = Path(clean_stem).stem
                if clean_stem:
                    stem = clean_stem
                if p_fn.is_absolute() and p_fn.parent.is_dir():
                    out_dir = p_fn.parent

            if out_dir is None and self.siril is not None:
                try:
                    wd = self.siril.get_siril_wd()
                    if wd and Path(wd).is_dir():
                        out_dir = Path(wd)
                except Exception:
                    pass

            if out_dir is None:
                out_dir = Path.cwd()

            tag = suffix_tag.strip("_")
            if tag and not stem.lower().endswith(f"_{tag.lower()}"):
                out_name = f"{stem}_{tag}.fit"
            else:
                out_name = f"{stem}.fit"
            return out_dir / out_name

        def _build_export_fits_header(self, pixels: np.ndarray, history_note: str = "") -> Any:
            from astropy.io import fits

            hdr = None
            if self.header_obj is not None:
                try:
                    hdr = self.header_obj.copy()
                except Exception:
                    hdr = None
            if hdr is None and self.header_str:
                hdr = _parse_fits_header_string(self.header_str)
            if hdr is None:
                hdr = fits.Header()

            # Remove BSCALE/BZERO when writing float32 so Astropy never applies stale integer scaling
            if pixels.dtype != np.uint16:
                for k_drop in ("BSCALE", "BZERO", "BLANK"):
                    if k_drop in hdr:
                        try:
                            del hdr[k_drop]
                        except Exception:
                            pass

            if history_note:
                try:
                    hdr.add_history(history_note)
                except Exception:
                    pass
            return hdr

        def _save_fits_to_path(
            self,
            out_path: Path,
            pixels: np.ndarray,
            history_note: str = "Processed with SC Astro NebulaGlass Studio",
        ) -> Path:
            from astropy.io import fits

            out_path = Path(out_path)
            if out_path.suffix.lower() not in (".fit", ".fits", ".fts"):
                out_path = out_path.with_suffix(".fit")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            arr = _normalize_siril_array(pixels)
            hdr = self._build_export_fits_header(arr, history_note=history_note)
            fits.writeto(str(out_path), arr, header=hdr, overwrite=True)
            return out_path

        def _try_load_into_siril(self, fits_path: Path) -> bool:
            if self.siril is None or not hasattr(self.siril, "cmd"):
                return False
            try:
                self.siril.cmd("load", _siril_quoted_path(str(fits_path)))
                return self._siril_has_single_image()
            except Exception:
                return False

        def _save_current_fits_dialog(self) -> None:
            if self.orig_pixels is None:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "尚未加载图像", "No FITS Image Loaded"),
                    tr(
                        self._lang,
                        "当前没有可保存的 FITS 图像，请先在 Siril 打开图像或点击「打开 .FIT」。",
                        "No FITS image is loaded to save. Open a FITS image in Siril or click 'Open .FIT'.",
                    ),
                )
                return
            default_fp = self._resolve_default_save_path("sc")
            fp, _ = QFileDialog.getSaveFileName(
                self,
                tr(self._lang, "保存深空 FITS 图像 (.fit)", "Save Deep-Sky FITS Image (.fit)"),
                str(default_fp),
                "FITS Astronomical Images (*.fit *.fits *.fts);;All Files (*)",
            )
            if not fp:
                return
            try:
                saved = self._save_fits_to_path(
                    Path(fp),
                    self.orig_pixels,
                    history_note="Saved from SC Astro NebulaGlass Studio",
                )
                self._last_saved_path = str(saved)
                loaded_msg_zh = ""
                loaded_msg_en = ""
                if self.siril is not None and not self._siril_has_single_image():
                    if self._try_load_into_siril(saved):
                        self._image_source = "siril"
                        self.filename = str(saved)
                        self._siril_sync_sig = self._probe_siril_signature(include_seq_frame=False)
                        self._siril_center_fp = self._probe_siril_center_fingerprint(self.orig_pixels.shape)
                        loaded_msg_zh = " 并已同步载入 Siril"
                        loaded_msg_en = " & loaded into Siril"
                self.progress_bar.setValue(100)
                self.progress_bar.setFormat(
                    tr(
                        self._lang,
                        f"💾 已保存 FITS: {saved.name}{loaded_msg_zh}",
                        f"💾 Saved FITS: {saved.name}{loaded_msg_en}",
                    )
                )
                if self.siril is not None:
                    try:
                        self.siril.log(f"[SC Astro] Saved FITS image: {saved}")
                    except Exception:
                        pass
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    tr(self._lang, "保存 FITS 失败", "Failed to Save FITS"),
                    tr(
                        self._lang,
                        f"无法保存 FITS 文件到:\n{fp}\n\n错误详情:\n{exc}",
                        f"Could not save FITS file to:\n{fp}\n\nDetails:\n{exc}",
                    ),
                )

        def _open_local_fits_dialog(self) -> None:
            start_dir = str(Path.home())
            if self.siril is not None:
                try:
                    wd = self.siril.get_siril_wd()
                    if wd and Path(wd).is_dir():
                        start_dir = str(wd)
                except Exception:
                    pass
            fp, _ = QFileDialog.getOpenFileName(
                self,
                tr(self._lang, "打开深空 FITS 图像 (.fit / .fits)", "Open Deep-Sky FITS Image (.fit / .fits)"),
                start_dir,
                "FITS Astronomical Images (*.fit *.fits *.fts);;All Files (*)",
            )
            if fp:
                self._load_standalone_fits(fp)

        def _load_standalone_fits(self, fp: str) -> None:
            pixels, header, meta = mod_bxt.load_fits_file(fp)
            self.filename = fp
            self.header_obj = header
            try:
                self.header_str = header.tostring(sep="\n") if header is not None else None
            except Exception:
                self.header_str = None
            self.keywords = None
            self._standalone_meta = meta
            self._image_source = "local"
            self._siril_seq_frame = None
            self._clear_star_preview()
            self.orig_pixels = _normalize_siril_array(pixels).copy()
            self.viewport_pixels = self.orig_pixels.copy()
            self.preview_active = False
            self._roi_preview_dirty = False
            self.btn_reset.setEnabled(False)
            self.btn_save_fits.setEnabled(True)
            self.cached_siril_stars = None
            self.fits_ctx = analyze_fits_context(self.orig_pixels, header_dict=dict(header))
            out_stars = str(Path(fp).parent / f"stars_{Path(fp).stem}.fit")
            self.sxt_panel.set_default_stars_path_hint(out_stars)
            if getattr(self.fits_ctx, "channel_band", "Universal") != "Universal":
                self._apply_recommended_workflow()
                self.bxt_panel.apply_recommended_for_context(self.fits_ctx)
                self._update_pipeline_cards()

            # If connected to Siril and Siril has nothing loaded yet, load it into Siril automatically!
            loaded_into_siril = False
            if (
                self.siril is not None
                and not self._siril_has_single_image()
                and not self._siril_has_sequence()
            ):
                if self._try_load_into_siril(Path(fp)):
                    loaded_into_siril = True
                    self._image_source = "siril"
                    self._siril_sync_sig = self._probe_siril_signature(include_seq_frame=False)
                    self._siril_center_fp = self._probe_siril_center_fingerprint(self.orig_pixels.shape)
            if not loaded_into_siril and self.siril is not None:
                # Snapshot Siril's current state so the 1.5s poll respects this local file until Siril opens a new image
                self._siril_sync_sig = self._probe_siril_signature(include_seq_frame=False)
                self._siril_center_fp = None

            self.viewport.set_images(self.orig_pixels, None)
            self._refresh_hud_labels()
            self.progress_bar.setValue(0)
            if loaded_into_siril:
                self.progress_bar.setFormat(
                    tr(
                        self._lang,
                        f"已打开并同步到 Siril: {Path(fp).name}",
                        f"Opened & synced into Siril: {Path(fp).name}",
                    )
                )
            else:
                self.progress_bar.setFormat(
                    tr(
                        self._lang,
                        f"已加载本地 FITS: {Path(fp).name} (应用后自动保存新 .fit 文件)",
                        f"Loaded local FITS: {Path(fp).name} (Apply auto-saves output .fit)",
                    )
                )

        # -----------------------------------------------------------------
        # ROI Split-Screen Preview & Full-Frame Siril Execution
        # -----------------------------------------------------------------
        def _active_stages(self) -> List[str]:
            idx = self.stack.currentIndex()
            if idx == 0:
                return ["bxt"]
            if idx == 1:
                return ["sxt"]
            if idx == 2:
                return ["nxt"]
            out = []
            if self.chk_pipe_bxt.isChecked():
                out.append("bxt")
            if self.chk_pipe_sxt.isChecked():
                out.append("sxt")
            if self.chk_pipe_nxt.isChecked():
                out.append("nxt")
            return out

        def _preview_key(self):
            stages = self._active_stages()
            sp = replace(self.sxt_panel.get_params(), recombine=False, shrink_strength=0, generate_stars=False)
            return (stages, sp, self.nxt_panel.get_params() if "nxt" in stages else None,
                    self.bxt_panel.get_params() if "bxt" in stages else None)

        def _star_controls_changed(self):
            if self.stack.currentIndex() == 1:
                self._switch_tab(1)
            if self._star_preview is not None and self.preview_active:
                self._shrink_timer.start(45)

        def _redraw_stars(self):
            if not self._star_preview or not self._roi_preview_dirty or not self.btn_apply.isEnabled():
                return
            key, sky, stars, factor, fmt = self._star_preview
            if key != self._preview_key():
                self.progress_bar.setFormat(tr(self._lang, "处理参数已改变，请重新预览。",
                                                 "Processing settings changed. Run preview again."))
                return
            sp = self.sxt_panel.get_params()
            result = compose(sky, stars, factor, sp.shrink_strength, sp.unscreen_stars) if sp.recombine else sky
            trimmed = _restore_image_format(result, *fmt)
            x, y, w, h = self._roi_paste_box
            self.viewport_pixels[..., y:y+h, x:x+w] = trimmed
            title = (tr(self._lang, "缩星回叠", "Recompose")+f" {sp.shrink_strength:.0%}"
                     if sp.recombine else tr(self._lang, "无星图", "Starless"))
            self.viewport.set_images(self.orig_pixels[..., y:y+h, x:x+w], trimmed, stage_caption=title)
            self.progress_bar.setFormat(title + f"  •  {w} × {h}")
            self._sync_preview_timer.start(300)

        def _sync_star_preview(self):
            if (self._star_preview and self._roi_preview_dirty and self.btn_apply.isEnabled()
                    and self.siril is not None and self._image_source == "siril"
                    and self._siril_has_single_image()
                    and self._probe_siril_signature(include_seq_frame=False) == self._siril_sync_sig):
                try:
                    with self.siril.image_lock():
                        self.siril.set_image_pixeldata(_normalize_siril_array(self.viewport_pixels))
                except Exception as exc:
                    self.progress_bar.setFormat(str(exc))

        def _clear_star_preview(self):
            self._star_preview = None
            self._shrink_timer.stop()
            self._sync_preview_timer.stop()

        def _set_busy(self, busy: bool) -> None:
            self.btn_preview.setEnabled(not busy)
            self.btn_apply.setEnabled(not busy)
            self.btn_reset.setEnabled((not busy) and self.preview_active)
            self.btn_cancel.setEnabled(busy)
            self.btn_reload.setEnabled(not busy)
            self.btn_open_fits.setEnabled(not busy)
            self.btn_save_fits.setEnabled((not busy) and (self.orig_pixels is not None))
            self.stack.setEnabled(not busy)

        def _on_preview_clicked(self) -> None:
            if self.stack.currentIndex() == 4:
                self._rebuild_batch_table()
                return
            if self.siril is not None:
                if self.orig_pixels is None:
                    self._reload_from_siril(initial=True, silent_if_empty=True)
                elif self._image_source in ("siril", "siril_seq") and not self._roi_preview_dirty:
                    self._check_siril_auto_sync(deep_check=True)
            if self.orig_pixels is None:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "尚未加载图像", "No FITS Image Loaded"),
                    tr(
                        self._lang,
                        "请先在 Siril 中打开一幅 .fit 图像或点击「打开 .FIT」。",
                        "Please open a .fit image in Siril first or click 'Open .FIT'.",
                    ),
                )
                return
            stages = self._active_stages()
            if not stages:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "未选择模块", "No Processing Stage Selected"),
                    tr(
                        self._lang,
                        "请至少勾选一个处理阶段 (BlurX / StarX / NoiseX)。",
                        "Please select at least one stage (BlurX / StarX / NoiseX).",
                    ),
                )
                return

            ref_view = self.viewport_pixels if self.viewport_pixels is not None else self.orig_pixels
            if (
                self.siril is not None
                and self._image_source == "siril"
                and self._siril_has_single_image()
            ):
                x0, y0, w, h, _ = mod_bxt.resolve_siril_roi_coords(self.siril, ref_view)
            else:
                # Center 512x512 ROI for fast standalone / sequence preview
                ih = ref_view.shape[-2]
                iw = ref_view.shape[-1]
                w, h = min(512, iw), min(512, ih)
                x0, y0 = (iw - w) // 2, (ih - h) // 2

            self._clear_star_preview()
            pad = 608 if "sxt" in stages else (144 if "nxt" in stages else 64)
            # Align network pooling and sampling with the full image origin.
            ox, oy = (x0 % 16, y0 % 16) if "bxt" not in stages else (0, 0)
            padded_crop, trim_box = mod_bxt.extract_padded_roi(
                self.orig_pixels, x0-ox, y0-oy, w+ox, h+oy, pad=pad)
            ix, iy, ex, ey = trim_box
            trim_box = (ix+ox, iy+oy, ex, ey)

            self._exec_kind = "roi"
            self._roi_paste_box = (x0, y0, w, h)
            self._roi_trim_box = trim_box
            self._set_busy(True)
            tag = " → ".join(s_name.upper() for s_name in stages)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(
                tr(
                    self._lang,
                    f"正在计算选区拉帘预览 [{tag}] ({w}×{h})...",
                    f"Computing split-curtain ROI preview [{tag}] ({w}×{h})...",
                )
            )

            requested = self.sxt_panel.get_params()
            plan, star = plan_field_stages(stages, requested, preview=True)
            self._requested_preview_key = self._preview_key()
            self._worker = StudioPipelineWorker(
                stages=plan,
                image=padded_crop,
                fits_ctx=self.fits_ctx,
                bxt_params=self.bxt_panel.get_params(),
                sxt_params=star,
                requested_star=requested,
                field_reference=self.orig_pixels if "bxt" not in plan else None,
                nxt_params=self.nxt_panel.get_params(),
                is_roi=True,
                parent=self,
            )
            self._worker.progress.connect(self._on_worker_progress)
            self._worker.finished_ok.connect(self._on_worker_finished)
            self._worker.cancelled.connect(self._on_worker_cancelled)
            self._worker.failed.connect(self._on_worker_failed)
            self._worker.start()

        def _restore_original_preview(self, silent: bool = False) -> None:
            self._clear_star_preview()
            if self.orig_pixels is None:
                return
            if (
                self.siril is not None
                and self._image_source == "siril"
                and self._roi_preview_dirty
                and self._siril_has_single_image()
                and self._probe_siril_signature(include_seq_frame=False) == self._siril_sync_sig
            ):
                try:
                    with self.siril.image_lock():
                        self.siril.set_image_pixeldata(_normalize_siril_array(self.orig_pixels))
                except Exception:
                    pass
            self.viewport_pixels = self.orig_pixels.copy()
            self.preview_active = False
            self._roi_preview_dirty = False
            self.btn_reset.setEnabled(False)
            self.viewport.set_images(self.orig_pixels, None)
            self._refresh_hud_labels()
            if not silent:
                self.progress_bar.setValue(0)
                self.progress_bar.setFormat(
                    tr(self._lang, "已恢复预览前原始图像", "Original image restored")
                )

        def _on_apply_clicked(self) -> None:
            if self.stack.currentIndex() == 4:
                self._start_batch_queue()
                return
            if self.siril is not None:
                if self.orig_pixels is None:
                    self._reload_from_siril(initial=True, silent_if_empty=True)
                elif self._image_source in ("siril", "siril_seq") and not self._roi_preview_dirty:
                    self._check_siril_auto_sync(deep_check=True)
            if self.orig_pixels is None:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "尚未加载图像", "No FITS Image Loaded"),
                    tr(
                        self._lang,
                        "请先在 Siril 中打开一幅 .fit 图像或点击「打开 .FIT」。",
                        "Please open a .fit image in Siril first or click 'Open .FIT'.",
                    ),
                )
                return
            stages = self._active_stages()
            if not stages:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "未选择模块", "No Processing Stage Selected"),
                    tr(
                        self._lang,
                        "请至少勾选一个处理阶段 (BlurX / StarX / NoiseX)。",
                        "Please select at least one stage (BlurX / StarX / NoiseX).",
                    ),
                )
                return

            if self._roi_preview_dirty and self.siril is not None:
                self._restore_original_preview(silent=True)
                if self._image_source == "siril" and self._check_siril_auto_sync():
                    self.progress_bar.setFormat(tr(self._lang, "图像已切换，请在新图上预览。",
                                                   "Image changed. Preview the new image first."))
                    return

            self._exec_kind = "pipeline_step"
            self._clear_star_preview()
            self._pending_layer = None
            self._requested_star = self.sxt_panel.get_params()
            self._pipeline_queue, self._pipeline_star = plan_field_stages(stages, self._requested_star)
            self._pipeline_stages_run = []
            self._pipeline_total = len(self._pipeline_queue)
            self._pipeline_step_idx = 0
            self._pipeline_t0 = time.perf_counter()
            self._last_commit_mode = "none"
            self._before_pipeline_snapshot = self.orig_pixels.copy()
            self._set_busy(True)
            self._launch_next_stage()

        def _launch_next_stage(self) -> None:
            if not self._pipeline_queue or self.orig_pixels is None:
                dt = time.perf_counter() - self._pipeline_t0
                self._set_busy(False)
                self.preview_active = True
                self._roi_preview_dirty = False
                self.btn_reset.setEnabled(False)
                self.viewport.set_images(
                    self._before_pipeline_snapshot,
                    self.orig_pixels,
                    stage_caption=tr(self._lang, "全图已完成", "Full Image"),
                )
                self._refresh_hud_labels()
                self.progress_bar.setValue(100)
                if self.siril is not None:
                    try:
                        self.siril.reset_progress()
                    except Exception:
                        pass

                saved_name = Path(self._last_saved_path).name if self._last_saved_path else ""
                if self._last_commit_mode == "siril_live" and self.siril is not None:
                    try:
                        self.siril.log(
                            tr(
                                self._lang,
                                f"[SC Astro] 全图处理完成 ({dt:.2f}s) — 已写回 Siril 并建立 Ctrl+Z 撤销点。",
                                f"[SC Astro] Full-image processing complete ({dt:.2f}s) — committed to Siril with Ctrl+Z undo state.",
                            ),
                            mod_bxt.s.LogColor.GREEN if getattr(mod_bxt, "s", None) is not None else None,
                        )
                    except Exception:
                        try:
                            self.siril.log(f"[SC Astro] Processing complete ({dt:.2f}s) — committed to Siril.")
                        except Exception:
                            pass
                    if self.chk_auto_close.isChecked():
                        self.progress_bar.setFormat(
                            tr(
                                self._lang,
                                f"✦ 全图处理完成 ({dt:.2f}s) • 已写入 Siril (Ctrl+Z 可撤销)，窗口自动关闭中...",
                                f"✦ Full-image complete ({dt:.2f}s) • Committed to Siril (Ctrl+Z undo ready), closing window...",
                            )
                        )
                        QTimer.singleShot(450, self.close)
                    else:
                        self.progress_bar.setFormat(
                            tr(
                                self._lang,
                                f"✦ 全图处理完成 ({dt:.2f}s) • 已写入 Siril 并建立 Ctrl+Z 撤销点",
                                f"✦ Full-image complete ({dt:.2f}s) • Committed to Siril (Ctrl+Z undo ready)",
                            )
                        )
                elif self._last_commit_mode == "disk_and_siril_load":
                    if self.siril is not None:
                        try:
                            self.siril.log(
                                f"[SC Astro] Full-image complete ({dt:.2f}s) — saved '{self._last_saved_path}' and loaded into Siril.",
                                mod_bxt.s.LogColor.GREEN if getattr(mod_bxt, "s", None) is not None else None,
                            )
                        except Exception:
                            pass
                    self.progress_bar.setFormat(
                        tr(
                            self._lang,
                            f"✦ 完成 ({dt:.2f}s) • 已保存 {saved_name} 并载入 Siril (可点「保存 .FIT」另存)",
                            f"✦ Complete ({dt:.2f}s) • Saved {saved_name} & loaded into Siril (use 'Save .FIT' to export)",
                        )
                    )
                elif self._last_saved_path:
                    if self.siril is not None:
                        try:
                            self.siril.log(
                                f"[SC Astro] Full-image complete ({dt:.2f}s) — saved output FITS: {self._last_saved_path}"
                            )
                        except Exception:
                            pass
                    self.progress_bar.setFormat(
                        tr(
                            self._lang,
                            f"✦ 全图处理完成 ({dt:.2f}s) • 已自动保存至 {saved_name} (可点「保存 .FIT」另存)",
                            f"✦ Complete ({dt:.2f}s) • Auto-saved to {saved_name} (click 'Save .FIT' to Save As)",
                        )
                    )
                else:
                    self.progress_bar.setFormat(
                        tr(
                            self._lang,
                            f"✦ 全图处理完成 ({dt:.2f}s) • 可点击「保存 .FIT」导出或拖动拉帘对比",
                            f"✦ Full-image complete ({dt:.2f}s) • Click 'Save .FIT' to export or drag curtain to compare",
                        )
                    )
                return

            st = self._pipeline_queue.pop(0)
            self._current_stage = st
            bxt_p = self.bxt_panel.get_params()
            stars = None
            if (
                st == "bxt"
                and bxt_p.auto_psf
                and self.siril is not None
                and self._image_source == "siril"
                and self._siril_has_single_image()
            ):
                try:
                    if self.cached_siril_stars is None:
                        self.cached_siril_stars = self.siril.get_image_stars()
                    stars = self.cached_siril_stars
                except Exception:
                    stars = None

            self._worker = StudioPipelineWorker(
                stages=[st],
                image=self.orig_pixels.copy(),
                fits_ctx=self.fits_ctx,
                bxt_params=bxt_p,
                sxt_params=self._pipeline_star,
                requested_star=self._requested_star,
                saved_layer=self._pending_layer if st == "compose" else None,
                nxt_params=self.nxt_panel.get_params(),
                siril_stars=stars,
                is_roi=False,
                stage_offset=self._pipeline_step_idx,
                total_stages=self._pipeline_total,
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
                self.progress_bar.setFormat(tr(self._lang, "正在安全中止任务...", "Cancelling task safely..."))
            if self._batch_worker is not None and self._batch_worker.isRunning():
                self._batch_worker.request_cancel()
                self.btn_cancel.setEnabled(False)
                self.progress_bar.setFormat(tr(self._lang, "正在安全中止批量队列...", "Cancelling batch queue..."))

        def _start_batch_queue(self) -> None:
            if not self._batch_jobs:
                self._rebuild_batch_table()
            if not self._batch_jobs:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "批量队列为空", "Batch Queue Empty"),
                    tr(
                        self._lang,
                        "请先选择包含 .fit / .fits 文件的输入目录或多个文件。",
                        "Please select an input directory or multiple .fit / .fits files first.",
                    ),
                )
                return
            stages = []
            if self.chk_batch_bxt.isChecked():
                stages.append("bxt")
            if self.chk_batch_sxt.isChecked():
                stages.append("sxt")
            if self.chk_batch_nxt.isChecked():
                stages.append("nxt")
            if not stages:
                QMessageBox.warning(
                    self,
                    tr(self._lang, "未选择模块", "No Stage Selected"),
                    tr(
                        self._lang,
                        "请至少勾选一个批处理执行模块 (BlurX / StarX / NoiseX)。",
                        "Please enable at least one batch processing stage (BlurX / StarX / NoiseX).",
                    ),
                )
                return
            star = self.sxt_panel.get_params()
            for r_i, jb in enumerate(self._batch_jobs):
                jb.stages = tuple(stages)
                # Apply current output controls without resetting per-file filter overrides.
                jb.sxt_params = replace(jb.sxt_params, recombine=star.recombine,
                                        shrink_strength=star.shrink_strength,
                                        generate_stars=star.generate_stars)
                jb.stars_output_path = (jb.output_path.parent / f"stars_{jb.input_path.name}"
                                        if "sxt" in stages and star.generate_stars else None)
                it = self.batch_table.item(r_i, 3)
                if it is not None:
                    it.setText(tr(self._lang, "排队中", "Queued"))

            self._set_busy(True)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(
                tr(
                    self._lang,
                    f"开始批量处理 ({len(self._batch_jobs)} 个文件)...",
                    f"Starting batch processing ({len(self._batch_jobs)} files)...",
                )
            )

            self._batch_worker = BatchQueueWorker(self._batch_jobs, parent=self)
            self._batch_worker.progress.connect(self._on_batch_progress)
            self._batch_worker.file_done.connect(self._on_batch_file_done)
            self._batch_worker.finished_all.connect(self._on_batch_finished_all)
            self._batch_worker.cancelled.connect(self._on_worker_cancelled)
            self._batch_worker.failed.connect(self._on_worker_failed)
            self._batch_worker.start()

        def _on_batch_progress(self, job_idx: int, _total: int, msg: str, frac: float) -> None:
            pct = int(round(np.clip(frac, 0.0, 1.0) * 100))
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"{pct}% — {msg}")
            it = self.batch_table.item(job_idx, 3)
            if it is not None:
                it.setText(tr(self._lang, "处理中...", "Running..."))

        def _on_batch_file_done(
            self,
            job_idx: int,
            job_obj: object,
            before_arr: object,
            after_arr: object,
            dt: float,
        ) -> None:
            jb: BatchJobItem = job_obj  # type: ignore[assignment]
            it = self.batch_table.item(job_idx, 3)
            if it is not None:
                it.setText(tr(self._lang, f"✓ 完成 ({dt:.1f}s)", f"✓ Done ({dt:.1f}s)"))
            self.viewport.set_images(
                np.asarray(before_arr),
                np.asarray(after_arr),
                stage_caption=f"{jb.input_path.name} [{jb.channel_key}]",
            )

        def _on_batch_finished_all(self, results: list, total_dt: float) -> None:
            self._set_busy(False)
            self.progress_bar.setValue(100)
            out_dir = self._batch_jobs[0].output_path.parent if self._batch_jobs else Path(".")
            self.progress_bar.setFormat(
                tr(
                    self._lang,
                    f"✦ 批量处理完成 ({len(results)} 个文件 • {total_dt:.2f}s) → 已输出至 {out_dir}",
                    f"✦ Batch complete ({len(results)} files • {total_dt:.2f}s) → Saved to {out_dir}",
                )
            )

        def _on_worker_progress(self, msg: str, frac: float) -> None:
            pct = int(round(np.clip(frac, 0.0, 1.0) * 100))
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"{pct}% — {msg}")
            if self.siril is not None:
                now = time.perf_counter()
                if now - self._last_siril_prog_t >= 0.05 or pct in (0, 100):
                    self._last_siril_prog_t = now
                    try:
                        self.siril.update_progress(msg, float(np.clip(frac, 0.0, 1.0)))
                    except Exception:
                        pass

        def _on_worker_cancelled(self) -> None:
            self._pending_layer = None
            self._pipeline_queue.clear()
            self._set_busy(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(tr(self._lang, "⏹ 已取消处理", "⏹ Processing Cancelled"))
            if self.siril is not None:
                try:
                    self.siril.reset_progress()
                except Exception:
                    pass

        def _on_worker_failed(self, err_msg: str, tb_str: str) -> None:
            self._pending_layer = None
            self._pipeline_queue.clear()
            self._set_busy(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(
                tr(self._lang, f"❌ 运行出错: {err_msg}", f"❌ Error: {err_msg}")
            )
            if self.siril is not None:
                try:
                    self.siril.reset_progress()
                except Exception:
                    pass
            QMessageBox.critical(
                self,
                tr(self._lang, "NebulaGlass AI 运行错误", "NebulaGlass AI Runtime Error"),
                f"{err_msg}\n\n{tb_str[:900]}",
            )

        def _on_worker_finished(self, result_arr: object, stars_arr: object, _info: dict, dt: float) -> None:
            try:
                res_np = _normalize_siril_array(np.asarray(result_arr))

                if self._exec_kind == "roi":
                    self._set_busy(False)
                    if self.orig_pixels is None or self._roi_paste_box is None or self._roi_trim_box is None:
                        return
                    if (self.siril is not None and self._image_source == "siril"
                            and self._probe_siril_signature(include_seq_frame=False) != self._siril_sync_sig):
                        self._reload_from_siril(initial=False, silent_if_empty=True)
                        return
                    x0, y0, w, h = self._roi_paste_box
                    ix0, iy0, ix1, iy1 = self._roi_trim_box
                    trimmed = np.ascontiguousarray(res_np[..., iy0:iy1, ix0:ix1])
                    if "preview_layers" in _info:
                        sky, stars, factor, fmt = _info.pop("preview_layers")
                        self._star_preview = (self._requested_preview_key,
                                              sky[:, iy0:iy1, ix0:ix1].copy(),
                                              stars[:, iy0:iy1, ix0:ix1].copy(),
                                              factor[iy0:iy1, ix0:ix1].copy(), fmt)
                    preview_buf = self.orig_pixels.copy()
                    preview_buf[..., y0 : y0 + h, x0 : x0 + w] = trimmed

                    if (
                        self.siril is not None
                        and self._image_source == "siril"
                        and self._siril_has_single_image()
                    ):
                        try:
                            with self.siril.image_lock():
                                self.siril.set_image_pixeldata(_normalize_siril_array(preview_buf))
                            self.siril.reset_progress()
                        except Exception:
                            pass

                    self.viewport_pixels = preview_buf
                    self.preview_active = True
                    self._roi_preview_dirty = True
                    self.btn_reset.setEnabled(True)

                    # Show zoomed ROI directly in the interactive Before/After split-screen canvas!
                    orig_roi = np.ascontiguousarray(self.orig_pixels[..., y0 : y0 + h, x0 : x0 + w])
                    stages_tag = "+".join(st.upper() for st in self._active_stages())
                    if _info.get("recombine"):
                        stages_tag += tr(self._lang, " 回叠", " Recompose") + f" {_info['shrink_strength']:.0%}"
                    self.viewport.set_images(orig_roi, trimmed, stage_caption=f"{stages_tag} {w}×{h}")
                    self._refresh_hud_labels()
                    self.progress_bar.setValue(100)
                    self.progress_bar.setFormat(
                        tr(
                            self._lang,
                            f"✦ 选区预览完成 ({dt:.2f}s • {w}×{h}) • 请在右侧视口左右拖动分隔线对比前后细节！",
                            f"✦ ROI Preview Ready ({dt:.2f}s • {w}×{h}) • Drag split curtain to compare!",
                        )
                    )
                    return

                # Full-frame pipeline step commit (live Siril in-place OR crash-free disk save + Siril load)
                st = self._current_stage
                self._pipeline_stages_run.append(st)
                if st == "sxt" and "compose" in self._pipeline_queue:
                    self._pending_layer = stars_arr
                elif st == "compose":
                    self._pending_layer = None
                undo_map = {
                    "compose": "SC Astro Recompose",
                    "bxt": mod_suite.UNDO_BXT_SUITE,
                    "sxt": mod_suite.UNDO_SXT_SUITE,
                    "nxt": mod_suite.UNDO_NXT_SUITE,
                }
                committed_live = False
                if (
                    self.siril is not None
                    and self._image_source == "siril"
                    and self._siril_has_single_image()
                ):
                    try:
                        with self.siril.image_lock():
                            self.siril.undo_save_state(undo_map.get(st, "SC Astro Studio"))
                            self.siril.set_image_pixeldata(res_np)
                        committed_live = True
                        self._last_commit_mode = "siril_live"
                    except Exception as exc:
                        committed_live = False
                        try:
                            self.siril.log(
                                f"[SC Astro] Live Siril commit skipped ({exc}); auto-saving processed FITS instead."
                            )
                        except Exception:
                            pass

                # Save extracted StarX star layer in ALL modes (live Siril, sequence, or local FITS)
                if st == "sxt" and self.sxt_panel.get_params().generate_stars and stars_arr is not None:
                    try:
                        custom_fp = self.sxt_panel.custom_stars_path()
                        if custom_fp and custom_fp.strip():
                            stars_fp = custom_fp.strip()
                        elif not committed_live and self.filename and Path(str(self.filename)).is_absolute():
                            p_in = Path(str(self.filename))
                            stars_fp = str(p_in.parent / f"stars_{p_in.stem}.fit")
                        else:
                            stars_fp, _ = mod_sxt.compute_siril_stars_filepath(
                                self.siril, self.filename, custom_fp
                            )
                        mod_sxt.save_siril_star_layer(
                            self.siril if committed_live else None,
                            _normalize_siril_array(np.asarray(stars_arr)),
                            header_str=self.header_str,
                            stars_filepath=stars_fp,
                            unscreen_stars=self.sxt_panel.get_params().unscreen_stars,
                            recombined=self._requested_star.recombine,
                        )
                    except Exception as exc:
                        QMessageBox.warning(self, tr(self._lang, "星点层保存失败", "Star layer export failed"), str(exc))

                self.orig_pixels = res_np.copy()
                self.viewport_pixels = res_np.copy()
                self.cached_siril_stars = None
                self.btn_save_fits.setEnabled(True)

                hdr_dict = dict(self.header_obj) if self.header_obj is not None else None
                self.fits_ctx = analyze_fits_context(
                    self.orig_pixels,
                    keywords=self.keywords,
                    header_dict=hdr_dict,
                )

                if committed_live:
                    self._siril_sync_sig = self._probe_siril_signature(include_seq_frame=False)
                    self._siril_center_fp = self._probe_siril_center_fingerprint(self.orig_pixels.shape)
                elif not self._pipeline_queue:
                    # Final stage finished outside live single-image Siril buffer:
                    # Persist processed FITS safely to disk & load into Siril canvas if Siril is available!
                    stage_suffix_map = {"bxt": "blurx", "sxt": "starless", "nxt": "noisex"}
                    if st == "compose" or (st == "sxt" and self._pipeline_star.recombine):
                        s_tag = "recombined"
                    elif len(self._pipeline_stages_run) == 1:
                        s_tag = stage_suffix_map.get(self._pipeline_stages_run[0], "sc_astro")
                    else:
                        s_tag = "sc_astro"
                    out_fp = self._resolve_default_save_path(s_tag)
                    history = f"SC Astro ({'+'.join(x.upper() for x in self._pipeline_stages_run)})"
                    if "sxt" in self._pipeline_stages_run:
                        history += (f" recompose={self._requested_star.recombine}"
                                    f" shrink={self._pipeline_star.shrink_strength}")
                    saved_fp = self._save_fits_to_path(
                        out_fp,
                        res_np,
                        history_note=history,
                    )
                    self._last_saved_path = str(saved_fp)
                    loaded_back = False
                    if self.siril is not None and (
                        self._image_source == "siril_seq" or not self._siril_has_single_image()
                    ):
                        loaded_back = self._try_load_into_siril(saved_fp)
                    if loaded_back:
                        self._image_source = "siril"
                        self.filename = str(saved_fp)
                        self._siril_sync_sig = self._probe_siril_signature(include_seq_frame=False)
                        self._siril_center_fp = self._probe_siril_center_fingerprint(self.orig_pixels.shape)
                        self._last_commit_mode = "disk_and_siril_load"
                    else:
                        self._last_commit_mode = "disk_only"

                self._pipeline_step_idx += 1
                self._launch_next_stage()
            except Exception as exc:
                self._on_worker_failed(f"结果回写阶段发生异常: {exc}", traceback.format_exc())

        def attach_single_instance_server(self, server: QLocalServer, server_name: str) -> None:
            """Bind IPC server so subsequent Siril launches never stack duplicate SC Astro windows."""
            server.setParent(self)
            self._ipc_server = server
            self._ipc_server_name = server_name
            server.newConnection.connect(self._on_ipc_client_connected)

        def _on_ipc_client_connected(self) -> None:
            try:
                srv = self._ipc_server
                if srv is None:
                    return
                while srv.hasPendingConnections():
                    sock = srv.nextPendingConnection()
                    if sock is None:
                        continue
                    sock.waitForReadyRead(200)
                    cmd = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip()
                    is_busy = bool(
                    (self._worker is not None and self._worker.isRunning())
                    or (self._batch_worker is not None and self._batch_worker.isRunning())
                )
                    if cmd == "YIELD_OR_RAISE":
                        if is_busy:
                            sock.write(b"BUSY")
                            sock.flush()
                            sock.waitForBytesWritten(200)
                            sock.disconnectFromServer()
                            self.showNormal()
                            self.raise_()
                            self.activateWindow()
                        else:
                            sock.write(b"CLOSING")
                            sock.flush()
                            sock.waitForBytesWritten(200)
                            sock.disconnectFromServer()
                            try:
                                srv.close()
                                if self._ipc_server_name:
                                    QLocalServer.removeServer(self._ipc_server_name)
                            except Exception:
                                pass
                            self._ipc_server = None
                            QTimer.singleShot(0, self.close)
                            return
                    else:
                        sock.disconnectFromServer()
            except Exception:
                pass

        def changeEvent(self, event: Any) -> None:  # noqa: N802
            super().changeEvent(event)
            if (
                event is not None
                and event.type() == QEvent.Type.WindowActivate
                and self.siril is not None
            ):
                QTimer.singleShot(80, lambda: self._check_siril_auto_sync(deep_check=True))

        def closeEvent(self, event: Any) -> None:  # noqa: N802
            self._clear_star_preview()
            if hasattr(self, "_sync_timer") and self._sync_timer is not None:
                self._sync_timer.stop()
            self._pipeline_queue.clear()
            if self._worker is not None and self._worker.isRunning():
                self._worker.request_cancel()
                self._worker.wait(3000)
            if self._batch_worker is not None and self._batch_worker.isRunning():
                self._batch_worker.request_cancel()
                self._batch_worker.wait(3000)
            if self._roi_preview_dirty and self.siril is not None and self.orig_pixels is not None:
                self._restore_original_preview(silent=True)
            if self._ipc_server is not None:
                try:
                    self._ipc_server.close()
                    if self._ipc_server_name:
                        QLocalServer.removeServer(self._ipc_server_name)
                except Exception:
                    pass
                self._ipc_server = None
            if self.siril is not None:
                try:
                    self.siril.reset_progress()
                except Exception:
                    pass
            global _ACTIVE_STUDIO_WINDOW
            if _ACTIVE_STUDIO_WINDOW is self:
                _ACTIVE_STUDIO_WINDOW = None
            super().closeEvent(event)

    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication(sys.argv)
        created_app = True
    app.setStyle("Fusion")

    # Single-instance guard across Siril script launches (prevents stacking multiple windows!)
    ipc_server: Optional[QLocalServer] = None
    if single_instance and not screenshot_out_path:
        probe = QLocalSocket()
        probe.connectToServer(ipc_server_name)
        if probe.waitForConnected(250):
            probe.write(b"YIELD_OR_RAISE")
            probe.flush()
            probe.waitForReadyRead(600)
            reply = bytes(probe.readAll()).decode("utf-8", errors="ignore").strip()
            probe.disconnectFromServer()
            if reply == "BUSY":
                if siril_iface is not None:
                    try:
                        siril_iface.log(
                            "[SC Astro] 已有 SC Astro 窗口正在执行推理，已将其置顶显示（防止多开冲突）。"
                        )
                    except Exception:
                        pass
                return 0
            # Existing idle window replied CLOSING; wait briefly for it to release server & Siril pipe
            for _ in range(30):
                time.sleep(0.05)
                chk = QLocalSocket()
                chk.connectToServer(ipc_server_name)
                still_up = chk.waitForConnected(60)
                if still_up:
                    chk.disconnectFromServer()
                else:
                    break
        else:
            # Clean up any stale socket left by an earlier crash
            QLocalServer.removeServer(ipc_server_name)

        srv = QLocalServer()
        if not srv.listen(ipc_server_name):
            QLocalServer.removeServer(ipc_server_name)
            srv.listen(ipc_server_name)
        if srv.isListening():
            ipc_server = srv

    # Guarantee crisp CJK, symbol & UI typography even when rendered under headless QT_QPA_PLATFORM=offscreen
    if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        from PyQt6.QtGui import QFontDatabase
        for _fp in (
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\seguisym.ttf",
            r"C:\Windows\Fonts\seguiemj.ttf",
            r"C:\Windows\Fonts\consola.ttf",
        ):
            if os.path.isfile(_fp):
                QFontDatabase.addApplicationFont(_fp)

    active_lang = resolve_initial_language(lang, siril_iface)
    global _ACTIVE_STUDIO_WINDOW
    win = NebulaGlassStudioWindow(siril=siril_iface, start_tab=initial_tab, initial_lang=active_lang)
    _ACTIVE_STUDIO_WINDOW = win
    if ipc_server is not None:
        win.attach_single_instance_server(ipc_server, ipc_server_name)
    if initial_theme in ("obsidian", "night_red", "daylight"):
        win._theme_idx = win._theme_cycle.index(initial_theme)
        win._apply_current_theme()
    win.show()
    win.raise_()
    win.activateWindow()

    if screenshot_out_path:
        from PyQt6.QtCore import QEventLoop

        snap_loop = None if created_app else QEventLoop()

        def _capture_and_quit() -> None:
            # Populate a live Before/After split preview using the active tab's real neural pipeline!
            if win.orig_pixels is not None:
                ih = win.orig_pixels.shape[-2]
                iw = win.orig_pixels.shape[-1]
                rw, rh = min(480, iw), min(480, ih)
                rx0, ry0 = (iw - rw) // 2, (ih - rh) // 2
                crop = (
                    win.orig_pixels[ry0 : ry0 + rh, rx0 : rx0 + rw]
                    if win.orig_pixels.ndim == 2
                    else win.orig_pixels[:, ry0 : ry0 + rh, rx0 : rx0 + rw]
                )
                active = win._active_stages() or ["bxt"]
                aft = crop.copy()
                t_s = time.perf_counter()
                requested = win.sxt_panel.get_params()
                plan, sp = plan_field_stages(active, requested)
                for st_name in plan:
                    if st_name == "bxt":
                        aft, _ = run_blurx(aft, win.bxt_panel.get_params(), fits_ctx=win.fits_ctx)
                    elif st_name == "sxt":
                        aft, layer, _ = run_starx(
                            aft,
                            replace(sp, generate_stars="compose" in plan),
                            fits_ctx=win.fits_ctx,
                        )
                    elif st_name == "compose":
                        aft, _ = recompose_image(aft, layer, requested)
                    elif st_name == "nxt":
                        aft, _ = run_noisex(aft, win.nxt_panel.get_params(), fits_ctx=win.fits_ctx)
                dt_s = time.perf_counter() - t_s
                cap_tag = "→".join(x.upper() for x in active)
                win.preview_active = True
                win.btn_reset.setEnabled(True)
                win.viewport_pixels = aft
                win.viewport.set_images(crop, aft, stage_caption=cap_tag)
                win._refresh_hud_labels()
                win.progress_bar.setValue(100)
                win.progress_bar.setFormat(
                    tr(
                        win._lang,
                        f"✦ 选区预览完成 ({dt_s:.2f}s • {cap_tag}) • 请在右侧视口左右拖动分隔线对比前后细节！",
                        f"✦ ROI Preview Ready ({dt_s:.2f}s • {cap_tag}) • Drag split curtain to compare!",
                    )
                )
                app.processEvents()
            pix = win.grab()
            Path(screenshot_out_path).parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(screenshot_out_path))
            win.close()
            if created_app:
                app.quit()
            elif snap_loop is not None:
                snap_loop.quit()

        QTimer.singleShot(auto_close_ms or 350, _capture_and_quit)
        if snap_loop is not None:
            snap_loop.exec()
            return 0
    elif auto_close_ms is not None:
        QTimer.singleShot(int(auto_close_ms), win.close)

    return int(app.exec()) if created_app else 0
