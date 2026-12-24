# -*- coding: utf-8 -*-
"""
SC Astro Internationalization (i18n) Engine — Full English (EN) & Chinese (ZH) Support
======================================================================================
Provides:
  - Automatic locale & Siril language detection (defaulting to English on international systems)
  - Persistent user language preference (`models/.sc_astro_prefs.json`)
  - Complete bilingual translation tables for SC Astro Studio, embedded tool panels,
    preset dropdowns, 11-channel deconvolution reference matrix, and Batch queue table.
"""

from __future__ import annotations

import json
import locale
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _prefs_file_path() -> Path:
    pkg_root = Path(__file__).resolve().parent.parent
    models_dir = pkg_root / "models"
    if models_dir.is_dir():
        return models_dir / ".sc_astro_prefs.json"
    return Path.home() / ".sc_astro_prefs.json"


def load_saved_language() -> Optional[str]:
    fp = _prefs_file_path()
    candidates = [fp, fp.with_name(".sc_astra_prefs.json")]
    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                lang = str(data.get("lang", "")).strip().lower()
                if lang in ("en", "zh"):
                    return lang
            except Exception:
                pass
    return None


def save_language_preference(lang: str) -> None:
    norm = "en" if str(lang).lower().startswith("en") else "zh"
    fp = _prefs_file_path()
    try:
        payload: Dict[str, Any] = {}
        if fp.is_file():
            try:
                payload = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                payload = {}
        payload["lang"] = norm
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def resolve_initial_language(explicit_lang: Optional[str] = None, siril_iface: Any = None) -> str:
    """
    Resolve active UI language (`"en"` or `"zh"`):
      1. Explicit argument (`"en"` / `"zh"`)
      2. `SC_ASTRA_LANG` environment variable
      3. Saved user preference (`.sc_astra_prefs.json`)
      4. Siril configured UI language (`core.lang`)
      5. OS locale (`zh*` -> `"zh"`, all other locales -> `"en"`)
    """
    if explicit_lang and str(explicit_lang).strip().lower() in ("en", "zh"):
        return str(explicit_lang).strip().lower()

    env_lang = (os.environ.get("SC_ASTRO_LANG") or os.environ.get("SC_ASTRA_LANG") or "").strip().lower()
    if env_lang.startswith("en"):
        return "en"
    if env_lang.startswith("zh") or env_lang.startswith("cn"):
        return "zh"

    saved = load_saved_language()
    if saved in ("en", "zh"):
        return saved

    if siril_iface is not None:
        try:
            s_lang = str(siril_iface.get_siril_config("core", "lang") or "").strip().lower()
            if s_lang:
                return "zh" if s_lang.startswith("zh") else "en"
        except Exception:
            pass

    try:
        loc_tuple = locale.getlocale()
        loc_str = " ".join(str(x) for x in loc_tuple if x).lower()
        if "zh" in loc_str or "chinese" in loc_str or "china" in loc_str:
            return "zh"
    except Exception:
        pass
    return "en"


def tr(lang: str, zh: str, en: str) -> str:
    return en if lang == "en" else zh


# Canonical preset title (ZH/bilingual key) <-> Pure English display title
PRESET_KEY_TO_EN: Dict[str, str] = {
    # Custom label
    "自定义参数 (Custom Parameters)": "Custom Parameters",
    # BlurX Presets (11)
    "通用均衡默认 (Universal Balanced — 窄带/宽带通用)": "Universal Balanced (All-Purpose Default)",
    "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)": "Ha 656nm Crisp Pillars (High-Contrast)",
    "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)": "OIII 501nm Tighten Stars & Suppress Halos",
    "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)": "SII 672nm Low-SNR Faint Background Safe",
    "宽带 L 明度主力精修 (Luminance High-Detail)": "Broadband L — Luminance High-Detail",
    "宽带 R 红通道单帧堆栈 (Red 650nm Balanced)": "Broadband R — Red 640nm Balanced",
    "宽带 G 绿通道星径基准 (Green 530nm Reference)": "Broadband G — Green 532nm PSF Reference",
    "宽带 B 蓝通道缩星消蓝边 (Blue 450nm Fringe Control)": "Broadband B — Blue 450nm Fringe Control",
    "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)": "Broadband RGB — Galaxy Dust Lanes (Star Align)",
    "宽带 RGB 合成图 — 反射/暗分子云 (RGB Reflection / IFN)": "Broadband RGB — Reflection Nebula / IFN",
    "仅修正像差/彗差/LRGB彩通消色边 (Correct Only)": "Correct Only — Coma & LRGB Chromatic Align",
    "默认窄带均衡 (Default Narrowband Balanced)": "Default Narrowband Balanced (SHO / HOO)",
    # StarX Presets (9: 6-Channel Ha/OIII/SII/R/G/B + RGB/L + Universal + Stretched)
    "线性窄带无损去星 (Linear Narrowband + Save Stars)": "Universal Linear Starless + Save Stars",
    "Ha 656nm 亮星云脊净星+消偏心鬼影 (Ha Bright Curtain & Ghost)": "Ha 656nm — Bright Curtain & Ghost-Halo Clean",
    "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)": "OIII 501nm — Double Dielectric Halo Clean",
    "SII 672nm 弱信噪底噪基座保护 (SII Tight-Pedestal Safe)": "SII 672nm — Tight-Pedestal Low-SNR Safe",
    "宽带 R 红通道去红巨星晕+护星系核 (Broadband R Red 640nm)": "Broadband R 640nm — Red Giant Halo & Galaxy Guard",
    "宽带 G 绿通道高密银河星场剥离 (Broadband G Green 532nm)": "Broadband G 532nm — Dense Milky Way Star Cloud",
    "宽带 B 蓝通道肥星色散晕强剥离 (Broadband B Blue 450nm)": "Broadband B 450nm — Chromatic Bloat & OB-Halo Clean",
    "宽带 RGB / L 合成图三通道协同去星 (RGB / L Coherent)": "Broadband RGB / L — Polychromatic Coherent Starless",
    "已拉伸图像反滤色去星 (Stretched Unscreen Stars)": "Stretched Image Unscreen Star Removal",
    # NoiseX Presets (11)
    "通用均衡默认降噪 (Universal Balanced Denoise)": "Universal Balanced Denoise (Mono & Color Default)",
    "ASI294MM Gain120 Ha 标准降噪": "Ha 656nm Standard Physics Denoise (Gain 120)",
    "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)": "OIII / SII Faint Outer Shell Preservation",
    "宽带 L 明度高保真降噪 (Luminance Sharp Detail)": "Broadband L — Luminance High-Detail Denoise",
    "宽带 R / G 单通道均衡降噪 (Mono Red / Green)": "Broadband R / G — Mono Red & Green Balanced",
    "宽带 B 蓝通道天光净底 (Mono Blue Skyglow Clean)": "Broadband B — Mono Blue Skyglow Suppression",
    "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)": "Broadband RGB — Luma Detail + Chroma Mottle Clean",
    "宽带 RGB / OSC 深度消彩斑 (OSC / IFN Deep Chroma)": "Broadband RGB / OSC — Deep Color-Blotch Removal",
    "宽带 RGB 仅除彩噪保明度颗粒 (RGB Chroma-Only)": "Broadband RGB — Chroma-Only Denoise (100% Luma)",
    "SHO/HOO 合成图降噪": "SHO / HOO 3-Channel Palette Denoise",
    "轻柔细节优先 (Gentle Detail First)": "Universal Gentle Detail-First Denoise",
    # Suite Workflow Presets (8)
    "通用全场景均衡流水线 (Universal Balanced: BXT → NXT 保星)": "Universal Balanced Keep-Stars (BXT → NXT)",
    "通用全场景去星流水线 (Universal Starless: BXT → SXT → NXT)": "Universal Starless Full Pipeline (BXT → SXT → NXT)",
    "ASI294MM 线性单通道黄金全流程 (Ha/SII: BXT → SXT → NXT)": "Narrowband Ha Golden Pipeline (BXT → SXT → NXT)",
    "ASI294MM OIII 强光晕消光晕+去星+弱壳保护全流程 (OIII Full)": "Narrowband OIII Halo-Clean Full (BXT → SXT → NXT)",
    "ASI294MM SII 极弱信噪比保护全流程 (SII Low-SNR Full)": "Narrowband SII Low-SNR Safe Full (BXT → SXT → NXT)",
    "SHO / HOO 线性合成图一键精修流水线 (Composite Full)": "SHO / HOO Linear Composite Full (BXT → SXT → NXT)",
    "宽带 RGB / L明度 星系保星精修流水线 (Broadband Galaxy: BXT → NXT)": "Broadband RGB / L Galaxy Keep-Stars (BXT → NXT)",
    "宽带 RGB 反射/暗分子云全流程 (Broadband Nebula: BXT → SXT → NXT)": "Broadband RGB Reflection / IFN Full (BXT → SXT → NXT)",
    "保留星点仅锐化+降噪 (Keep Stars: BXT → NXT)": "Keep Stars Sharpen + Denoise (BXT → NXT)",
}

PRESET_EN_TO_KEY: Dict[str, str] = {v: k for k, v in PRESET_KEY_TO_EN.items()}


def canonical_preset_key(text: str) -> str:
    """Map either English display label or canonical preset key back to canonical dictionary key."""
    return PRESET_EN_TO_KEY.get(text, text)


def localized_preset_label(key: str, lang: str) -> str:
    if lang == "en":
        return PRESET_KEY_TO_EN.get(key, key)
    return key


# 11-Row Deconvolution Reference Matrix in English:
# (band_key, ch_label_en, v_star, v_halo, v_neb, note_en, canonical_preset_key)
CHANNEL_REFERENCE_GUIDE_EN: List[Tuple[str, str, str, str, str, str, str]] = [
    ("Universal", "Universal", "0.22", " 0.00", "0.65", "Safe baseline for any mono/color FITS", "通用均衡默认 (Universal Balanced — 窄带/宽带通用)"),
    ("Ha", "Ha (656nm)", "0.32", "-0.05", "0.90", "Crisp Bok globules & pillars + ring guard", "ASI294MM Ha 高对比锐化 (Ha Crisp Pillars)"),
    ("OIII", "OIII (501nm)", "0.45", "-0.35", "0.65", "Tighten bloated stars & filter halos", "ASI294MM OIII 缩星消光晕 (OIII Halo Tighten)"),
    ("SII", "SII (672nm)", "0.20", " 0.00", "0.55", "Low-QE / low-SNR faint background safe", "ASI294MM SII 弱信噪保护 (SII Low-SNR Safe)"),
    ("L", "L Luminance", "0.25", " 0.00", "0.75", "Primary LRGB spatial resolution layer", "宽带 L 明度主力精修 (Luminance High-Detail)"),
    ("R", "R Red (640nm)", "0.20", " 0.00", "0.65", "Steady seeing + galaxy HII dust lanes", "宽带 R 红通道单帧堆栈 (Red 650nm Balanced)"),
    ("G", "G Green (532nm)", "0.20", " 0.00", "0.60", "Achromatic reference star-FWHM band", "宽带 G 绿通道星径基准 (Green 530nm Reference)"),
    ("B", "B Blue (450nm)", "0.28", "-0.10", "0.45", "Extra tighten for blue fringes + sky", "宽带 B 蓝通道缩星消蓝边 (Blue 450nm Fringe Control)"),
    ("RGB", "RGB Galaxy", "0.20", "-0.05", "0.68", "3-ch FWHM align + preserve star color", "宽带 RGB 合成图 — 星系尘埃带 (RGB Galaxy + Star Align)"),
    ("RGB", "RGB Refl / IFN", "0.18", " 0.00", "0.48", "Smooth scattering dust without grain", "宽带 RGB 合成图 — 反射/暗分子云 (RGB Reflection / IFN)"),
    ("RGB", "LRGB Chroma", "Correct", " 0.00", "0.00", "Correct Only: align PSF, 0 chroma noise", "仅修正像差/彗差/LRGB彩通消色边 (Correct Only)"),
]

# 10-Row NoiseX Per-Channel Denoising Reference Matrix in English:
# (band_key, ch_label_en, v_denoise, v_detail, v_chroma, note_en, canonical_preset_key)
NOISEX_CHANNEL_REFERENCE_GUIDE_EN: List[Tuple[str, str, str, str, str, str, str]] = [
    ("Universal", "Universal", "0.82", "0.24", "0.68", "Safe baseline for any mono/color FITS", "通用均衡默认降噪 (Universal Balanced Denoise)"),
    ("Ha", "Ha (656nm)", "0.88", "0.22", "0.00", "Clean dark sky + crisp pillar rims", "ASI294MM Gain120 Ha 标准降噪"),
    ("OIII", "OIII / SII", "0.92", "0.28", "0.00", "Deep sky clean + faint outer shell guard", "ASI294MM OIII/SII 极弱暗部保护 (Faint Shell Preserve)"),
    ("L", "L Luminance", "0.76", "0.32", "0.00", "Preserve LRGB spatial dust resolution", "宽带 L 明度高保真降噪 (Luminance Sharp Detail)"),
    ("G", "Mono R / G", "0.84", "0.24", "0.00", "High-QE broadband mono red/green clean", "宽带 R / G 单通道均衡降噪 (Mono Red / Green)"),
    ("B", "B Blue (450nm)", "0.90", "0.20", "0.00", "Suppress Rayleigh blue skyglow noise", "宽带 B 蓝通道天光净底 (Mono Blue Skyglow Clean)"),
    ("RGB", "RGB Composite", "0.80", "0.28", "0.85", "Y/Cb/Cr split: sharp luma + clean mottle", "宽带 RGB 合成图 — 明度保锐+强除彩噪 (RGB Luma + Chroma)"),
    ("RGB", "OSC / IFN RGB", "0.86", "0.26", "0.92", "Eliminate Bayer/Drizzle color blotches", "宽带 RGB / OSC 深度消彩斑 (OSC / IFN Deep Chroma)"),
    ("RGB", "Chroma-Only", "0.00", "0.35", "0.90", "100% raw luma grain, erase color mottle", "宽带 RGB 仅除彩噪保明度颗粒 (RGB Chroma-Only)"),
    ("SHO", "SHO / HOO", "0.85", "0.20", "0.35", "3-ch narrowband palette sky & hue clean", "SHO/HOO 合成图降噪"),
]

# 9-Row StarX Per-Channel Star Removal Reference Matrix in English:
# (band_key, ch_label_en, v_halo, v_guard, mode_str, note_en, canonical_preset_key)
STARX_CHANNEL_REFERENCE_GUIDE_EN: List[Tuple[str, str, str, str, str, str, str]] = [
    ("Universal", "Universal", "0.85", "0.22", "Linear", "Full-512px seamless starless baseline", "线性窄带无损去星 (Linear Narrowband + Save Stars)"),
    ("Ha", "Ha (656nm)", "0.90", "0.12", "Linear", "Clean bright PDR shelves + eccentric ghosts", "Ha 656nm 亮星云脊净星+消偏心鬼影 (Ha Bright Curtain & Ghost)"),
    ("OIII", "OIII (501nm)", "1.00", "0.28", "Linear", "Erase double filter halos + guard PN shells", "OIII 大光晕强力剥离 (Large Halo + HII Knot Protect)"),
    ("SII", "SII (672nm)", "0.82", "0.20", "Linear", "Tight low-SNR pedestal safe + shock wisps", "SII 672nm 弱信噪底噪基座保护 (SII Tight-Pedestal Safe)"),
    ("R", "R Red (640nm)", "0.80", "0.34", "Linear", "Strip red-giant wings + guard galaxy HII", "宽带 R 红通道去红巨星晕+护星系核 (Broadband R Red 640nm)"),
    ("G", "G Green (532nm)", "0.74", "0.22", "Linear", "Dense Milky Way star-cloud separation", "宽带 G 绿通道高密银河星场剥离 (Broadband G Green 532nm)"),
    ("B", "B Blue (450nm)", "0.95", "0.24", "Linear", "Strip 450nm bloat & Rayleigh OB aureoles", "宽带 B 蓝通道肥星色散晕强剥离 (Broadband B Blue 450nm)"),
    ("RGB", "RGB / L", "0.88", "0.30", "Linear", "3-ch coherent blue-ring clean + IFN dust", "宽带 RGB / L 合成图三通道协同去星 (RGB / L Coherent)"),
    ("SHO", "Stretched", "0.85", "0.25", "Unscreen", "Unscreen math for GHS/histogram stretched", "已拉伸图像反滤色去星 (Stretched Unscreen Stars)"),
]
