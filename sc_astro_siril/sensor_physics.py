"""Sony IMX492 (ZWO ASI294MM Pro) & Narrowband (Ha / OIII / SII) Sensor Physics.

Models monochrome cooled CMOS quantum efficiency, HCG/LCG read noise transitions,
dark current, Random Telegraph Signal (RTS) bistable warm pixels, sub-pixel
stack registration spatial noise correlation, and robust high-pass local noise
estimation for narrowband astrophotography.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


def _resolve_default_imx492_json_path() -> Path:
    """Resolve Siril SPCC monochrome Sony_IMX492.json across Windows, macOS, and Linux."""
    home = Path.home()
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", str(home / "AppData/Local")))
        / "siril-spcc-database"
        / "mono_sensors"
        / "Sony_IMX492.json",
        home / "Library/Application Support/org.siril.Siril/siril/siril-spcc-database/mono_sensors/Sony_IMX492.json",
        home / "Library/Application Support/org.siril.Siril/siril-spcc-database/mono_sensors/Sony_IMX492.json",
        home / "Library/Application Support/org.free-astro.Siril/siril/siril-spcc-database/mono_sensors/Sony_IMX492.json",
        home / "Library/Application Support/siril/siril-spcc-database/mono_sensors/Sony_IMX492.json",
        Path("/Applications/Siril.app/Contents/Resources/share/siril-spcc-database/mono_sensors/Sony_IMX492.json"),
        home / ".local/share/siril-spcc-database/mono_sensors/Sony_IMX492.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


DEFAULT_IMX492_JSON_PATH = _resolve_default_imx492_json_path()

# Exact OEM Sony IMX492 Quantum Efficiency curve scanned from Sony datasheet
# (82 wavelength samples in nm, matching Siril SPCC Sony_IMX492.json verbatim):
#   QE(OIII = 500.70 nm) ≈ 0.8891
#   QE(Ha   = 656.28 nm) ≈ 0.7863 (3nm-7nm bandpass effective ~0.785)
#   QE(SII  = 672.40 nm) ≈ 0.7541
_OEM_IMX492_WAVELENGTH_NM = np.array(
    [
        380.0, 405.72438666464257, 412.9215602386637, 420.46145636382874,
        428.0013524889938, 435.5412486141588, 443.08114473932386, 450.62104086448886,
        458.1609369896539, 465.7008331148189, 473.240729239984, 480.78062536514904,
        488.32052149031404, 495.8604176154791, 503.40031374064415, 510.94020986580915,
        518.4801059909742, 526.0200021161393, 533.5598982413043, 541.0997943664693,
        548.6396904916344, 556.1795866167994, 563.7194827419644, 571.2593788671295,
        578.7992749922945, 586.3391711174595, 593.8790672426246, 601.4189633677895,
        608.9588594929546, 616.4987556181197, 624.0386517432846, 631.5785478684497,
        639.1184439936148, 645.9728950164921, 652.8273460393693, 660.3672421645344,
        667.9071382896994, 675.4470344148644, 682.6442079888857, 689.8413815629068,
        696.3531100346403, 702.1793934040859, 709.0338444269632, 716.2310180009845,
        723.4281915750056, 730.9680877001706, 738.5079838253357, 746.0478799505007,
        753.5877760756657, 761.1276722008308, 768.6675683259958, 776.2074644511608,
        783.747360576326, 791.287256701491, 798.827152826656, 806.3670489518211,
        813.906945076986, 821.4468412021511, 828.9867373273162, 836.5266334524811,
        844.0665295776462, 851.6064257028113, 859.1463218279763, 866.6862179531413,
        874.2261140783063, 881.7660102034713, 889.3059063286364, 896.8458024538014,
        904.3856985789664, 911.9255947041315, 919.4654908292965, 927.0053869544615,
        934.5452830796266, 941.7424566536478, 948.9396302276689, 956.479526352834,
        964.019422477999, 971.559318603164, 979.0992147283291, 986.6391108534941,
        994.1790069786591, 999.662567796961,
    ],
    dtype=np.float64,
)

_OEM_IMX492_QE_VALUES = np.array(
    [
        0.55, 0.671224455561805, 0.6961385860619158, 0.7241536169247013,
        0.7485331094312475, 0.7679939323969992, 0.786064696579483, 0.8006068500044403,
        0.8150420758306848, 0.8305465776440585, 0.8423086135024799, 0.8528944457750591,
        0.8661534680154614, 0.8821926078223997, 0.8929922952924048, 0.8958793404576537,
        0.8988733132216156, 0.9057166795392425, 0.9087106523032044, 0.902294996380429,
        0.8924576572988402, 0.8891429017387397, 0.8952377748653761, 0.9050751139469649,
        0.906465172730233, 0.8993010236164671, 0.8854004357837874, 0.8760977346957632,
        0.8729968343330884, 0.8755630967021986, 0.8714998479511076, 0.8609140156785282,
        0.8397423511333697, 0.8187726609413357, 0.7932288456932488, 0.7781520542747269,
        0.75997436249353, 0.7501370234119412, 0.7294465330609909, 0.7062967079396434,
        0.6834275677649171, 0.6537120910614886, 0.6334790132161436, 0.610767591249519,
        0.591884177316817, 0.5821537658339411, 0.5688947435935388, 0.5579881285248208,
        0.5462260926663994, 0.5274068352929251, 0.509763781505293, 0.4937246416983547,
        0.47586773271329674, 0.4616463620844783, 0.449563543429918, 0.4355560279985252,
        0.4225108609555488, 0.4103211147022756, 0.4034777483846488, 0.39043258134167225,
        0.3682985684080975, 0.3538633425818529, 0.34766154185650355, 0.33611336119550805,
        0.31258928947866527, 0.29344924930905225, 0.2888513625643965, 0.28339805503003745,
        0.2674658428218122, 0.24297942271655304, 0.22929269008129904, 0.22715413810704066,
        0.22138004777654285, 0.20238970624512798, 0.17465268713899607, 0.15508493657453126,
        0.1510216878234404, 0.15155632581700484, 0.14000814515600934, 0.11894340820956384,
        0.09381542251202712, 0.08147597762055603,
    ],
    dtype=np.float64,
)

FILTER_CODES: dict[str, float] = {
    "Broadband": 0.0,
    "Universal": 0.0,
    "L": 0.00,
    "G": 0.08,
    "RGB": 0.12,
    "R": 0.18,
    "Ha": 0.25,
    "B": 0.32,
    "OIII": 0.50,
    "HOO": 0.65,
    "SII": 0.75,
    "SHO": 0.85,
}

FILTER_WAVELENGTHS_NM: dict[str, float] = {
    "Ha": 656.28,
    "OIII": 500.7,
    "SII": 672.4,
    "SHO": 550.0,
    "HOO": 550.0,
    "Broadband": 550.0,
}

CHANNEL_WAVELENGTHS_NM: dict[str, float] = {
    "Ha": 656.28,
    "OIII": 500.7,
    "SII": 672.4,
    "SHO": 550.0,
    "HOO": 550.0,
    "L": 550.0,
    "R": 640.0,
    "G": 532.0,
    "B": 450.0,
    "RGB": 550.0,
    "Broadband": 550.0,
}

_FALLBACK_FILTER_QE: dict[str, float] = {
    "OIII": 0.889,
    "Ha": 0.785,
    "SII": 0.754,
}

_CACHED_QE_CURVE: Optional[Tuple[np.ndarray, np.ndarray]] = None


def load_imx492_qe_curve(
    json_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load Sony IMX492 QE curve `(wavelengths_nm, qe_values)` from SPCC JSON or OEM fallback."""
    global _CACHED_QE_CURVE
    if json_path is None and _CACHED_QE_CURVE is not None:
        return _CACHED_QE_CURVE

    target_path = DEFAULT_IMX492_JSON_PATH if json_path is None else Path(json_path)
    if target_path.is_file():
        try:
            with target_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            entry = payload[0] if isinstance(payload, list) and payload else payload
            wl = np.asarray(entry["wavelength"]["value"], dtype=np.float64)
            qe = np.asarray(entry["values"]["value"], dtype=np.float64)
            if wl.ndim == 1 and qe.ndim == 1 and wl.size == qe.size and wl.size >= 8:
                order = np.argsort(wl)
                curve = (wl[order], np.clip(qe[order], 0.01, 1.0))
                if json_path is None:
                    _CACHED_QE_CURVE = curve
                return curve
        except Exception:
            pass

    curve = (_OEM_IMX492_WAVELENGTH_NM.copy(), _OEM_IMX492_QE_VALUES.copy())
    if json_path is None:
        _CACHED_QE_CURVE = curve
    return curve


def get_imx492_qe(wavelength_nm: float, filter_name: Optional[str] = None) -> float:
    """Interpolate Sony IMX492 Quantum Efficiency at `wavelength_nm`."""
    wl, qe = load_imx492_qe_curve()
    if wl.size > 0:
        val = float(np.interp(float(wavelength_nm), wl, qe))
        return float(np.clip(val, 0.05, 1.0))
    if filter_name and filter_name in _FALLBACK_FILTER_QE:
        return _FALLBACK_FILTER_QE[filter_name]
    return 0.85


def normalize_filter_name(raw_filter: Optional[str], channels: int = 1) -> str:
    """Normalize diverse FITS FILTER header tokens to canonical filter identifiers."""
    if not raw_filter:
        return "Broadband"

    s = str(raw_filter).strip()
    if not s:
        return "Broadband"

    compact = (
        s.upper()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
        .replace(".", "")
    )

    # Check multi-band palettes first
    if "SHO" in compact or "HUBBLE" in compact:
        return "SHO"
    if (
        "HOO" in compact
        or "BICOLOR" in compact
        or "LEXTREME" in compact
        or "LULTIMATE" in compact
        or "LPARA" in compact
        or "ALP" in compact and "T" in compact
        or "DUALBAND" in compact
        or "HAOIII" in compact
    ):
        return "HOO"

    # Hydrogen-alpha (656.28 nm)
    if (
        compact.startswith("HA")
        or "HALPHA" in compact
        or "656" in compact
        or compact == "H"
    ):
        return "Ha"

    # Doubly-ionized Oxygen [OIII] (500.7 nm)
    if (
        "OIII" in compact
        or compact.startswith("O3")
        or "OXYGEN" in compact
        or "5007" in compact
        or "501NM" in compact
    ):
        return "OIII"

    # Singly-ionized Sulfur [SII] (672.4 nm)
    if (
        "SII" in compact
        or compact.startswith("S2")
        or "SULFUR" in compact
        or "SULPHUR" in compact
        or "672" in compact
    ):
        return "SII"

    return "Broadband"


def detect_specific_channel(
    raw_filter: Optional[str] = None,
    channels: int = 1,
) -> str:
    """
    Identify specific optical band (`Ha`, `OIII`, `SII`, `SHO`, `HOO`, `L`, `R`, `G`, `B`,
    `RGB`, `Universal`) strictly from explicit FITS `FILTER` header tokens (never guessing
    from single-file names so single-file mode stays universal and predictable).
    """
    nb = normalize_filter_name(raw_filter, channels=channels)
    if nb != "Broadband":
        return nb

    if raw_filter and str(raw_filter).strip():
        rf_clean = re.sub(r"[^A-Za-z0-9]+", " ", str(raw_filter).strip()).upper().split()
        for t in rf_clean:
            if t in ("RGB", "LRGB", "OSC", "COLOR"):
                return "RGB"
            if t in ("L", "LUM", "LUMINANCE", "CLEAR", "IRCUT", "UVIR", "CLS"):
                return "RGB" if channels == 3 else "L"
            if t in ("R", "RED"):
                return "RGB" if channels == 3 else "R"
            if t in ("G", "GREEN", "GRN"):
                return "RGB" if channels == 3 else "G"
            if t in ("B", "BLUE", "BLU"):
                return "RGB" if channels == 3 else "B"

    return "Universal"


# Neutral trailing post-processing tags allowed AFTER an explicit `_[channel]` suffix in batch mode
_NEUTRAL_BATCH_TAILS = frozenset(
    {
        "DBE",
        "BGE",
        "STACK",
        "STACKED",
        "MASTER",
        "LINEAR",
        "CROP",
        "CROPPED",
        "ALIGNED",
        "REG",
        "REGISTERED",
        "CAL",
        "CALIBRATED",
    }
)

DEFAULT_BATCH_SUFFIX_MAP: dict[str, str] = {
    "HA": "Ha",
    "HALPHA": "Ha",
    "656": "Ha",
    "656NM": "Ha",
    "OIII": "OIII",
    "O3": "OIII",
    "501": "OIII",
    "501NM": "OIII",
    "SII": "SII",
    "S2": "SII",
    "672": "SII",
    "672NM": "SII",
    "SHO": "SHO",
    "HOO": "HOO",
    "L": "L",
    "LUM": "L",
    "LUMINANCE": "L",
    "R": "R",
    "RED": "R",
    "G": "G",
    "GREEN": "G",
    "B": "B",
    "BLUE": "B",
    "RGB": "RGB",
}


def parse_custom_suffix_map(spec: Optional[str]) -> dict[str, str]:
    """
    Parse user suffix rules like `'_h=Ha, _o=OIII, _s=SII, _clr=L'` into `{TOKEN_UPPER: Channel}`.
    """
    out: dict[str, str] = {}
    if not spec or not spec.strip():
        return out
    canonical = {
        "UNIVERSAL": "Universal",
        "DEFAULT": "Universal",
        "HA": "Ha",
        "OIII": "OIII",
        "SII": "SII",
        "SHO": "SHO",
        "HOO": "HOO",
        "L": "L",
        "R": "R",
        "G": "G",
        "B": "B",
        "RGB": "RGB",
    }
    for item in re.split(r"[,;]+", spec.strip()):
        if "=" not in item:
            continue
        k_raw, v_raw = item.split("=", 1)
        k = k_raw.strip().lstrip("_-.").upper()
        v = canonical.get(v_raw.strip().upper())
        if k and v:
            out[k] = v
    return out


def match_channel_by_filename_suffix(
    filepath: str,
    custom_suffix_map: Optional[dict[str, str]] = None,
) -> Tuple[str, str]:
    """
    Batch-mode trailing suffix router:
      - Inspects ONLY explicit trailing suffix tokens after `_`, `-`, or `.` (never the target
        prefix at index 0, so catalog names like `B33.fit`, `L1551.fit`, `M31.fit` stay `Universal`!).
      - Example matches:
          `M16_Ha.fit`       -> `("Ha", "*_Ha")`
          `NGC6888_OIII.fit` -> `("OIII", "*_OIII")`
          `M31_B.fits`       -> `("B", "*_B")`
          `M16_Ha_DBE.fit`   -> `("Ha", "*_Ha_DBE")`
          `B33.fit`          -> `("Universal", "通用默认")`
          `B33_DBE.fit`      -> `("Universal", "通用默认")`
    """
    name = Path(str(filepath)).name
    stem = name
    for _ in range(3):
        low = stem.lower()
        if low.endswith((".fit", ".fits", ".fts", ".gz")):
            stem = Path(stem).stem
        else:
            break

    parts = [p for p in re.split(r"[_\-\.\s]+", stem) if p]
    # Must have at least `<target>_<suffix>` (len >= 2); index 0 is the target name, never a suffix!
    if len(parts) < 2:
        return "Universal", "通用默认"

    lut = dict(DEFAULT_BATCH_SUFFIX_MAP)
    if custom_suffix_map:
        for k, v in custom_suffix_map.items():
            lut[k.strip().lstrip("_-.").upper()] = v

    # Check the very last token first (e.g. `M16_Ha` -> `Ha`, `M31_B` -> `B`)
    last_tok = parts[-1].upper()
    if last_tok in lut:
        return lut[last_tok], f"*_{parts[-1]}"

    # If the very last token is a neutral processing tag (e.g. `_DBE`, `_stack`) AND len >= 3,
    # check the token immediately before it (index >= 1, so index 0 target prefix is still protected!)
    if last_tok in _NEUTRAL_BATCH_TAILS and len(parts) >= 3:
        prev_tok = parts[-2].upper()
        if prev_tok in lut:
            return lut[prev_tok], f"*_{parts[-2]}_{parts[-1]}"

    return "Universal", "通用默认"


def estimate_asi294mm_read_noise(gain: int, binning: int = 2) -> float:
    """Return ZWO ASI294MM Pro read noise (e- RMS) modeling the Gain=120 HCG step.

    Anchor points:
      - Gain < 120 (LCG mode): ~3.8 e-
      - Gain == 120 (HCG unity): ~1.8 e-
      - Gain >= 200 (high-gain HCG): ~1.3 e-
    """
    g = int(gain)
    if g < 120:
        return 3.8
    if g >= 200:
        return 1.3
    # Smooth HCG curve between Gain 120 (1.8 e-) and Gain 200 (1.3 e-)
    t = (g - 120.0) / 80.0
    return float(1.8 - 0.5 * t)


@dataclass
class FITSContext:
    """Parsed astronomical sensor, filter, acquisition, and noise context."""

    camera: str
    is_asi294mm: bool
    filter_name: str
    filter_code: float
    wavelength_nm: float
    qe: float
    binning: int
    pixel_size_um: float
    gain: int
    hcg_active: bool
    read_noise_e: float
    ccd_temp_c: float
    exposure_s: float
    stack_count: int
    is_linear: bool
    channels: int
    height: int
    width: int
    bg_median: float
    bg_sigma: float
    channel_band: str = "Broadband"


def _extract_meta_field(
    keywords: Any,
    header_dict: Optional[Mapping[str, Any]],
    kw_attrs: Tuple[str, ...],
    hdr_keys: Tuple[str, ...],
) -> Any:
    """Extract a metadata field from either `sirilpy.FKeywords` or a FITS header dict."""
    if header_dict is not None:
        for key in hdr_keys:
            if key in header_dict and header_dict[key] is not None:
                val = header_dict[key]
                if isinstance(val, str) and not val.strip():
                    continue
                return val
            key_low = key.lower()
            if key_low in header_dict and header_dict[key_low] is not None:
                val = header_dict[key_low]
                if isinstance(val, str) and not val.strip():
                    continue
                return val

    if keywords is not None and not isinstance(keywords, Mapping):
        for attr in kw_attrs:
            if hasattr(keywords, attr):
                val = getattr(keywords, attr)
                if val is None:
                    continue
                if isinstance(val, str) and not val.strip():
                    continue
                return val

    return None


def _to_norm_float32_view(pixels: np.ndarray) -> Tuple[np.ndarray, int, int, int]:
    """Normalize input array to `[0, 1]` float32 `(C, H, W)` view for context statistics."""
    arr = np.asarray(pixels)
    if arr.ndim == 2:
        c, h, w = 1, arr.shape[0], arr.shape[1]
        chw = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        if arr.shape[0] in (1, 3):
            c, h, w = arr.shape
            chw = arr
        elif arr.shape[2] in (1, 3):
            h, w, c = arr.shape
            chw = np.moveaxis(arr, -1, 0)
        else:
            c, h, w = arr.shape
            chw = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image array, got shape {arr.shape}")

    if arr.dtype == np.uint16:
        chw_f = chw.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        chw_f = chw.astype(np.float32) / 255.0
    else:
        chw_f = np.clip(chw.astype(np.float32, copy=False), 0.0, 1.0)
    return chw_f, int(c), int(h), int(w)


def analyze_fits_context(
    pixels: np.ndarray,
    keywords: Any = None,
    header_dict: Optional[dict] = None,
    filename_hint: Optional[str] = None,
) -> FITSContext:
    """Analyze pixel statistics & FITS headers (`sirilpy.FKeywords` or `dict`/`fits.Header`)."""
    if isinstance(keywords, Mapping) and header_dict is None:
        header_dict = keywords  # type: ignore[assignment]
        keywords = None

    chw_f, channels, height, width = _to_norm_float32_view(pixels)

    # Fast strided subsampling (~200k samples max) for instant header+pixel inspection
    total_px = height * width
    stride = max(int(np.sqrt(total_px / 131072.0)), 1)
    sample = chw_f[:, ::stride, ::stride].reshape(-1)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        sample = np.zeros(16, dtype=np.float32)

    p50, p75, p85, p90, p99 = np.percentile(sample, [50.0, 75.0, 85.0, 90.0, 99.0])
    bg_median = float(p50)

    raw_mad = float(np.median(np.abs(sample - bg_median)))
    raw_sigma = 1.4826 * raw_mad
    if raw_sigma > 0.0:
        bg_mask = sample <= (bg_median + 4.0 * raw_sigma)
        if np.count_nonzero(bg_mask) >= 32:
            bg_sub = sample[bg_mask]
            bg_sub_med = float(np.median(bg_sub))
            bg_sigma = float(1.4826 * np.median(np.abs(bg_sub - bg_sub_med)))
        else:
            bg_sigma = raw_sigma
    else:
        bg_sigma = 0.0

    # Linear FITS check: unstretched linear stacks have sky median < 0.085 and
    # right-skewed tail ratio (p99 - p50) >> (p75 - p50) or compact sky histogram (p90 < 0.20)
    iqr_upper = max(float(p75 - p50), 1e-7)
    tail_span = float(p99 - p50)
    dyn_ratio = tail_span / iqr_upper
    is_linear = bool(
        bg_median < 0.085 and (p90 < 0.20 or dyn_ratio > 2.2 or p85 < 0.16)
    )

    # Camera identification
    raw_cam = _extract_meta_field(
        keywords, header_dict, ("instrume",), ("INSTRUME", "CAMERA", "DETECTOR")
    )
    camera = str(raw_cam).strip() if raw_cam is not None else "Unknown Mono"
    cam_upper = camera.upper()
    is_asi294mm = bool("294" in cam_upper or "IMX492" in cam_upper)

    # Filter & wavelength & IMX492 QE (strictly header-driven for single files; no filename guessing)
    raw_filt = _extract_meta_field(
        keywords, header_dict, ("filter",), ("FILTER", "FILT", "FILTER1")
    )
    raw_filt_str = str(raw_filt) if raw_filt is not None else None
    filter_name = normalize_filter_name(raw_filt_str, channels=channels)
    channel_band = detect_specific_channel(raw_filt_str, channels=channels)
    filter_code = float(FILTER_CODES[filter_name])
    wavelength_nm = float(CHANNEL_WAVELENGTHS_NM.get(channel_band, FILTER_WAVELENGTHS_NM[filter_name]))
    qe = float(get_imx492_qe(wavelength_nm, filter_name=filter_name))

    # Binning & pixel size (ASI294MM Pro: Bin1=2.315um 47MP, Bin2=4.63um 11.7MP)
    raw_bin = _extract_meta_field(
        keywords, header_dict, ("binning_x", "binning_y"), ("XBINNING", "BINNING", "YBINNING")
    )
    raw_pix = _extract_meta_field(
        keywords, header_dict, ("pixel_size_x", "pixel_size_y"), ("XPIXSZ", "PIXSIZE", "PIXSIZE1")
    )

    pix_val: Optional[float] = None
    if raw_pix is not None:
        try:
            pv = float(raw_pix)
            if 0.5 <= pv <= 50.0:
                pix_val = pv
        except (TypeError, ValueError):
            pass

    bin_val: Optional[int] = None
    if raw_bin is not None:
        try:
            bv = int(round(float(raw_bin)))
            if 1 <= bv <= 8:
                bin_val = bv
        except (TypeError, ValueError):
            pass

    if bin_val is None:
        if pix_val is not None and pix_val < 3.0:
            bin_val = 1
        else:
            bin_val = 2

    if pix_val is None:
        pixel_size_um = 2.315 if bin_val == 1 else 4.63
    else:
        pixel_size_um = float(pix_val)

    # Gain & HCG & Read noise
    raw_gain = _extract_meta_field(keywords, header_dict, ("gain",), ("GAIN", "CCDGAIN"))
    gain = 120
    if raw_gain is not None:
        try:
            gv = int(round(float(raw_gain)))
            # Note: Siril FKeywords uses negative sentinel (e.g. -1) when GAIN is absent
            if 0 <= gv <= 1000:
                gain = gv
        except (TypeError, ValueError):
            pass
    hcg_active = bool(gain >= 120)
    read_noise_e = float(estimate_asi294mm_read_noise(gain, binning=bin_val))

    # Sensor temperature (°C)
    raw_temp = _extract_meta_field(
        keywords, header_dict, ("ccd_temp", "set_temp"), ("CCD-TEMP", "SET-TEMP", "CCDTEMP")
    )
    ccd_temp_c = -10.0
    if raw_temp is not None:
        try:
            tv = float(raw_temp)
            if -100.0 <= tv <= 60.0:
                ccd_temp_c = tv
        except (TypeError, ValueError):
            pass

    # Sub-exposure duration (seconds)
    raw_exp = _extract_meta_field(
        keywords, header_dict, ("exposure", "livetime"), ("EXPTIME", "EXPOSURE")
    )
    exposure_s = 300.0
    if raw_exp is not None:
        try:
            ev = float(raw_exp)
            if ev > 0.0:
                exposure_s = ev
        except (TypeError, ValueError):
            pass

    # Stack frame count
    raw_cnt = _extract_meta_field(
        keywords, header_dict, ("stackcnt",), ("STACKCNT", "NCOMBINE")
    )
    stack_count = 1
    if raw_cnt is not None:
        try:
            cv = int(round(float(raw_cnt)))
            if cv >= 1:
                stack_count = cv
        except (TypeError, ValueError):
            pass

    return FITSContext(
        camera=camera,
        is_asi294mm=is_asi294mm,
        filter_name=filter_name,
        filter_code=filter_code,
        wavelength_nm=wavelength_nm,
        qe=qe,
        binning=bin_val,
        pixel_size_um=pixel_size_um,
        gain=gain,
        hcg_active=hcg_active,
        read_noise_e=read_noise_e,
        ccd_temp_c=ccd_temp_c,
        exposure_s=exposure_s,
        stack_count=stack_count,
        is_linear=is_linear,
        channels=channels,
        height=height,
        width=width,
        bg_median=bg_median,
        bg_sigma=bg_sigma,
        channel_band=channel_band,
    )


def estimate_local_noise_map(
    plane2d: np.ndarray,
    grid_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate smooth `(sigma_map, snr_gate)` on a 2D float32 plane in `[0, 1]`.

    Uses block-wise robust MAD (`1.4826 * median(|hp - med|)`) on a high-pass
    difference (`plane2d - gaussian_filter(plane2d, sigma=2.5)`) so steep
    narrowband emission gradients do not inflate local noise estimates, then
    smoothly bilinearly upsamples the block grid to `(H, W)`.
    """
    plane = np.asarray(plane2d, dtype=np.float32)
    if plane.ndim != 2:
        raise ValueError(f"estimate_local_noise_map expects 2D (H, W), got {plane.shape}")

    h, w = plane.shape
    g = max(int(grid_size), 8)

    # High-pass residual rejects smooth nebula gradients while retaining >96% of
    # both white noise and sub-pixel-registered correlated stack noise.
    hp = plane - gaussian_filter(plane, sigma=2.5, mode="reflect")

    n_bh = max((h + g - 1) // g, 1)
    n_bw = max((w + g - 1) // g, 1)
    pad_h = n_bh * g - h
    pad_w = n_bw * g - w
    if pad_h > 0 or pad_w > 0:
        hp_pad = np.pad(hp, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        hp_pad = hp

    # Vectorized 2D block reshape -> (n_bh, n_bw, g * g)
    blocks = (
        hp_pad.reshape(n_bh, g, n_bw, g)
        .transpose(0, 2, 1, 3)
        .reshape(n_bh, n_bw, g * g)
    )
    blk_med = np.median(blocks, axis=2, keepdims=True)
    blk_mad = np.median(np.abs(blocks - blk_med), axis=2)
    # 0.968 calibrates for the sigma=2.5 Gaussian high-pass subtraction variance factor
    sigma_grid = (1.4826 / 0.968) * blk_mad

    # Suppress isolated single-block spikes caused by saturated star cores
    if n_bh >= 3 and n_bw >= 3:
        sigma_grid = median_filter(sigma_grid, size=3, mode="nearest")
    sigma_grid = gaussian_filter(sigma_grid, sigma=0.65, mode="nearest")

    # Smooth separable bilinear upsampling from block centers to pixel coordinates
    if n_bh == 1 and n_bw == 1:
        sigma_map = np.full((h, w), float(sigma_grid[0, 0]), dtype=np.float32)
    else:
        y_coords = (np.arange(h, dtype=np.float32) + 0.5) / g - 0.5
        x_coords = (np.arange(w, dtype=np.float32) + 0.5) / g - 0.5
        y_clamped = np.clip(y_coords, 0.0, max(n_bh - 1, 0))
        x_clamped = np.clip(x_coords, 0.0, max(n_bw - 1, 0))

        y0 = np.floor(y_clamped).astype(np.int32)
        x0 = np.floor(x_clamped).astype(np.int32)
        y1 = np.minimum(y0 + 1, n_bh - 1)
        x1 = np.minimum(x0 + 1, n_bw - 1)
        wy = (y_clamped - y0)[:, np.newaxis]
        wx = (x_clamped - x0)[np.newaxis, :]

        top = (1.0 - wx) * sigma_grid[y0[:, None], x0[None, :]] + wx * sigma_grid[y0[:, None], x1[None, :]]
        bot = (1.0 - wx) * sigma_grid[y1[:, None], x0[None, :]] + wx * sigma_grid[y1[:, None], x1[None, :]]
        sigma_map = ((1.0 - wy) * top + wy * bot).astype(np.float32)

    sigma_map = np.clip(sigma_map, 0.0, 1.0).astype(np.float32)

    # Background median & lightly denoised signal numerator so isolated noise peaks
    # in empty sky stay gated near 0 while genuine >=1.5px astronomical structures open to 1
    stride = max(int(np.sqrt((h * w) / 65536.0)), 1)
    bg_med = float(np.median(plane[::stride, ::stride]))
    signal_est = gaussian_filter(plane, sigma=1.1, mode="reflect")
    snr_gate = np.clip(
        (signal_est - bg_med) / (3.0 * sigma_map + 1e-6),
        0.0,
        1.0,
    ).astype(np.float32)

    return sigma_map, snr_gate


def clean_rts_warm_pixels(
    plane2d: np.ndarray,
    threshold_sigma: float = 6.5,
) -> np.ndarray:
    """Remove isolated 1-2px ASI294MM Pro RTS telegraph warm speckles without touching stars.

    A candidate warm pixel must exceed the local 5x5 median background by
    `threshold_sigma * sigma_map` while having <= 1 elevated neighbor in its
    3x3 ring (verified via the 3rd-brightest of the 8 ring neighbors). True
    pinpoint stars always illuminate >= 4 ring neighbors and are 100% preserved.
    """
    arr = np.asarray(plane2d)
    orig_dtype = arr.dtype
    if arr.ndim != 2:
        raise ValueError(f"clean_rts_warm_pixels expects 2D (H, W), got {arr.shape}")

    if orig_dtype == np.uint16:
        plane = arr.astype(np.float32) / 65535.0
    else:
        plane = arr.astype(np.float32, copy=True)

    sigma_map, _ = estimate_local_noise_map(plane, grid_size=32)
    sigma_floor = np.maximum(sigma_map, 1e-5)

    # 5x5 median (25 pixels) is immune to 1-2px RTS telegraph clumps
    bg_local = median_filter(plane, size=5, mode="reflect")

    # Gather the 8 neighbors in the 3x3 ring around every pixel
    padded = np.pad(plane, 1, mode="reflect")
    ring8 = np.stack(
        [
            padded[0:-2, 0:-2],
            padded[0:-2, 1:-1],
            padded[0:-2, 2:],
            padded[1:-1, 0:-2],
            padded[1:-1, 2:],
            padded[2:, 0:-2],
            padded[2:, 1:-1],
            padded[2:, 2:],
        ],
        axis=0,
    )
    # Partition index 3 (median neighbor) and index 5 (3rd brightest of 8 neighbors)
    part = np.partition(ring8, kth=(3, 5), axis=0)
    ring_clean_med = part[3]
    ring_3rd_brightest = part[5]

    excess = plane - bg_local
    is_hot_spike = excess > (float(threshold_sigma) * sigma_floor)
    # For a true star (even FWHM ~ 1.3px), >= 4 ring neighbors carry PSF wing energy.
    # For an isolated 1px or 2px RTS clump, at most 1 neighbor is hot, so the 3rd
    # brightest neighbor sits near local background.
    ring_is_quiet = (ring_3rd_brightest - bg_local) < np.maximum(
        2.6 * sigma_floor,
        0.045 * np.maximum(excess, 0.0),
    )

    rts_mask = is_hot_spike & ring_is_quiet
    if np.any(rts_mask):
        cleaned = plane.copy()
        cleaned[rts_mask] = ring_clean_med[rts_mask]
    else:
        cleaned = plane

    if orig_dtype == np.uint16:
        return np.clip(np.rint(cleaned * 65535.0), 0, 65535).astype(np.uint16)
    return cleaned.astype(np.float32, copy=False)


def simulate_asi294mm_stack(
    clean2d: np.ndarray,
    filter_name: str = "OIII",
    binning: int = 2,
    gain: int = 120,
    sub_exposure_s: float = 300.0,
    n_subs: int = 20,
    sky_e_per_sub: float = 12.0,
    signal_peak_e: float = 800.0,
    rts_hot_prob: float = 0.0012,
    registration_corr_px: float = 0.65,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """Simulate a realistic ZWO ASI294MM Pro narrowband registered stack.

    Models:
      1. Wavelength-specific Sony IMX492 Quantum Efficiency (`OIII=0.889`, `Ha=0.785`, `SII=0.754`)
      2. Poisson photon shot noise (target emission + sky background)
      3. Cooled `-10°C` IMX492 dark current (`0.0022 e-/s/px` at Bin2)
      4. Gain-dependent HCG/LCG read noise (`1.8 e-` @ Gain 120, `1.3 e-` @ Gain >=200, `3.8 e-` @ Gain <120)
      5. Sub-pixel registration (`Lanczos` / Gaussian `sigma=registration_corr_px`) spatial noise correlation
      6. Residual 1-2px Random Telegraph Signal (RTS) bistable warm-pixel clumps

    Returns:
      `(noisy_plane2d, true_sigma)` where `noisy_plane2d` is `float32` in `[0, 1]`
      and `true_sigma` is the true background noise standard deviation in `[0, 1]` units.
    """
    if rng is None:
        rng = np.random.default_rng()

    clean = np.clip(np.asarray(clean2d, dtype=np.float32), 0.0, 1.0)
    if clean.ndim != 2:
        raise ValueError(f"simulate_asi294mm_stack expects 2D (H, W), got {clean.shape}")

    norm_filt = normalize_filter_name(filter_name)
    wl_nm = FILTER_WAVELENGTHS_NM[norm_filt]
    qe = get_imx492_qe(wl_nm, filter_name=norm_filt)

    n_frames = max(int(n_subs), 1)
    peak_inc_photons = max(float(signal_peak_e), 1.0)
    # Detected signal & sky photo-electrons per sub-frame scaled by IMX492 QE(lambda)
    sig_e_sub = clean.astype(np.float64) * peak_inc_photons * qe
    sky_e_sub = max(float(sky_e_per_sub), 0.0) * qe
    # IMX492 dark current at -10°C: 0.0022 e-/s/px in 4.63um Bin2 mode
    dark_rate_e_s = 0.0022 * ((max(int(binning), 1) / 2.0) ** 2)
    dark_e_sub = dark_rate_e_s * max(float(sub_exposure_s), 0.0)

    read_noise_e = estimate_asi294mm_read_noise(gain=gain, binning=binning)

    # Total electron expectation across the stack
    lam_total = n_frames * (sig_e_sub + sky_e_sub + dark_e_sub)
    # Exact Poisson sampling for moderate counts; Gaussian approx for huge counts (>1e7)
    if float(np.max(lam_total)) < 1.0e7:
        poisson_e = rng.poisson(lam_total).astype(np.float64)
    else:
        poisson_e = lam_total + rng.normal(0.0, np.sqrt(np.maximum(lam_total, 0.0)))

    read_e = rng.normal(
        0.0,
        np.sqrt(float(n_frames)) * read_noise_e,
        size=clean.shape,
    )

    # Zero-mean noise field in normalized [0, 1] image scale
    full_scale_e = max(n_frames * peak_inc_photons * qe, 1e-3)
    noise_norm = (poisson_e + read_e - lam_total) / full_scale_e

    # Analytical white-noise background sigma (where clean == bg_min)
    bg_min = float(np.percentile(clean, 10.0))
    bg_var_e = n_frames * (
        bg_min * peak_inc_photons * qe + sky_e_sub + dark_e_sub + read_noise_e**2
    )
    sigma_white = float(np.sqrt(max(bg_var_e, 0.0)) / full_scale_e)

    # Sub-pixel stack registration spatial correlation (Lanczos / Gaussian resampling)
    corr_px = float(max(registration_corr_px, 0.0))
    if corr_px > 0.02:
        # Blend crisp + Gaussian-correlated components matching Lanczos-3 sub-pixel resampling
        smooth_noise = gaussian_filter(noise_norm, sigma=corr_px, mode="reflect")
        # Measure empirical attenuation factor on unit stationary field or exact blend
        mixed = 0.35 * noise_norm + 0.65 * smooth_noise
        # Scale so correlated noise matches realistic Lanczos-3 stacked noise retention (~0.84x white)
        unit_probe = rng.standard_normal((128, 128))
        probe_mix = 0.35 * unit_probe + 0.65 * gaussian_filter(unit_probe, sigma=corr_px, mode="reflect")
        probe_std = max(float(np.std(probe_mix)), 1e-6)
        lanczos_retention = float(np.clip(1.0 / np.sqrt(1.0 + 0.42 * (corr_px**2)), 0.55, 1.0))
        scale_factor = lanczos_retention / probe_std
        noise_corr = mixed * scale_factor
        true_sigma = float(sigma_white * lanczos_retention)
    else:
        noise_corr = noise_norm
        true_sigma = sigma_white

    noisy = clean.astype(np.float64) + noise_corr

    # Sony IMX492 Random Telegraph Signal (RTS) 1-2px residual warm-pixel speckles
    hot_p = float(max(rts_hot_prob, 0.0))
    if hot_p > 0.0:
        rts_seeds = rng.random(clean.shape) < hot_p
        n_hot = int(np.count_nonzero(rts_seeds))
        if n_hot > 0:
            # Bistable telegraph amplitudes spanning 5x .. 18x background sigma
            amps = np.maximum(true_sigma, 1.5e-3) * rng.uniform(5.5, 18.0, size=n_hot)
            rts_layer = np.zeros_like(noisy)
            rts_layer[rts_seeds] = amps

            # ~35% of RTS warm speckles spread into an adjacent 2nd pixel from small dither/registration
            clump_mask = rts_seeds & (rng.random(clean.shape) < 0.35)
            if np.any(clump_mask):
                clump_vals = rts_layer * clump_mask.astype(np.float64) * 0.58
                rts_layer[:, 1:] = np.maximum(rts_layer[:, 1:], clump_vals[:, :-1])
            noisy = noisy + rts_layer

    noisy_f32 = np.clip(noisy, 0.0, 1.0).astype(np.float32)
    return noisy_f32, float(true_sigma)
