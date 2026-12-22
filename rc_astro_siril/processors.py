"""High-Level Inference Processors for BlurX, NoiseX, and StarX in Siril 1.4.6.

Handles:
  - Automatic `uint16 <-> float32` and `2D (H, W) <-> 3D (C, H, W)` conversion
  - Invertible MTF linear/non-linear normalization (`mtf_stretch` / `mtf_unstretch`)
  - PyTorch CUDA FP16 (`torch.amp.autocast('cuda', dtype=torch.float16)`), PyTorch CPU,
    ONNX Runtime fallback, and analytical physics fallback when weights are not yet trained
  - In-memory `_MODEL_CACHE` keyed by file modification timestamp for instant Siril ROI previews
  - Astrophysical domain guards: dark-ringing panda-eye suppression, stellar vs non-stellar
    SNR-gated sharpening, ASI294MM RTS warm-pixel cleaning, frequency-separated detail
    reinjection, HII emission knot protection, and linear/unscreen star layer generation.
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# Ensure PyTorch MPS gracefully falls back to CPU on any edge op on macOS Apple Silicon
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from scipy.ndimage import (
    convolve,
    gaussian_filter,
    grey_opening,
    maximum_filter,
    median_filter,
    percentile_filter,
    zoom,
)

from .mtf_tiling import mtf_stretch, mtf_stretch_linked_rgb, mtf_unstretch, tiled_inference
from .psf_estimator import (
    PSFField,
    estimate_psf_field,
    normalize_fwhm,
    render_elliptical_moffat_kernel,
)
from .sensor_physics import (
    FILTER_CODES,
    FITSContext,
    analyze_fits_context,
    clean_rts_warm_pixels,
    estimate_local_noise_map,
    normalize_filter_name,
)

logger = logging.getLogger("rc_astro_siril")

_MODEL_CACHE: Dict[Tuple[Any, ...], Any] = {}
_LOG2_12 = float(np.log2(12.0))
_APPLE_CHIP_CACHE: Optional[str] = None
_MPS_FP16_AUTOCAST_OK: Optional[bool] = None


def get_models_dir() -> Path:
    """Return cross-platform directory holding trained `.pt` / `.onnx` weights."""
    env_dir = os.environ.get("RC_ASTRO_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    pkg_models = Path(__file__).resolve().parent.parent / "models"
    if pkg_models.exists():
        return pkg_models
    win_fallback = Path(r"E:\myAstraAddon\models")
    if sys.platform == "win32" and win_fallback.exists():
        return win_fallback
    return pkg_models


def _detect_apple_silicon_name() -> str:
    """Detect exact Apple Silicon M-series chip name (M1/M2/M3/M4 Pro/Max/Ultra) on macOS."""
    global _APPLE_CHIP_CACHE
    if _APPLE_CHIP_CACHE is not None:
        return _APPLE_CHIP_CACHE

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            ).decode("utf-8", errors="replace").strip()
            if out:
                _APPLE_CHIP_CACHE = out
                return out
        except Exception:
            pass
        if platform.machine().lower() in ("arm64", "aarch64"):
            _APPLE_CHIP_CACHE = "Apple Silicon M-Series"
            return _APPLE_CHIP_CACHE

    _APPLE_CHIP_CACHE = "Apple Metal GPU"
    return _APPLE_CHIP_CACHE


def _is_torch_mps_available(torch_mod: Any) -> bool:
    """Safely check whether PyTorch Metal Performance Shaders (MPS) is built and active."""
    if torch_mod is None:
        return False
    try:
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        return bool(mps_backend is not None and mps_backend.is_built() and mps_backend.is_available())
    except Exception:
        return False


def _check_mps_fp16_autocast(torch_mod: Any) -> bool:
    """Probe once whether the installed PyTorch build supports `autocast('mps', float16)`."""
    global _MPS_FP16_AUTOCAST_OK
    if _MPS_FP16_AUTOCAST_OK is not None:
        return _MPS_FP16_AUTOCAST_OK
    try:
        x = torch_mod.zeros((1, 1, 8, 8), device="mps", dtype=torch_mod.float32)
        with torch_mod.amp.autocast(device_type="mps", dtype=torch_mod.float16):
            y = x + 1.0
        _MPS_FP16_AUTOCAST_OK = bool(y.shape == (1, 1, 8, 8))
    except Exception:
        _MPS_FP16_AUTOCAST_OK = False
    return _MPS_FP16_AUTOCAST_OK


def clear_model_cache() -> None:
    """Clear in-memory cached PyTorch and ONNX Runtime sessions."""
    _MODEL_CACHE.clear()


def _try_import_torch() -> Any:
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


def _try_import_ort() -> Any:
    try:
        import onnxruntime as ort  # type: ignore

        return ort
    except Exception:
        return None


def get_device_info(use_gpu: bool = True) -> dict:
    """Probe available neural inference hardware (`cuda`, Apple Silicon `mps`/`coreml`, `dml`, or `cpu`)."""
    torch = _try_import_torch()
    if torch is not None:
        if use_gpu and bool(torch.cuda.is_available()):
            dev_name = str(torch.cuda.get_device_name(0))
            return {
                "device": "cuda",
                "name": dev_name,
                "backend": "torch",
                "fp16": True,
            }
        if use_gpu and _is_torch_mps_available(torch):
            chip = _detect_apple_silicon_name()
            mps_fp16 = _check_mps_fp16_autocast(torch)
            return {
                "device": "mps",
                "name": f"{chip} (Metal MPS)",
                "backend": "torch",
                "fp16": mps_fp16,
            }
        if not use_gpu:
            return {
                "device": "cpu",
                "name": "CPU (PyTorch)",
                "backend": "torch",
                "fp16": False,
            }

    ort = _try_import_ort()
    if ort is not None:
        providers = list(ort.get_available_providers())
        if use_gpu and "CUDAExecutionProvider" in providers:
            return {
                "device": "cuda",
                "name": "CUDA (ONNX Runtime)",
                "backend": "onnx",
                "fp16": False,
            }
        if use_gpu and "CoreMLExecutionProvider" in providers:
            chip = _detect_apple_silicon_name()
            return {
                "device": "coreml",
                "name": f"{chip} (CoreML GPU + Neural Engine)",
                "backend": "onnx",
                "fp16": True,
            }
        if use_gpu and "DmlExecutionProvider" in providers:
            return {
                "device": "dml",
                "name": "DirectML GPU (ONNX Runtime)",
                "backend": "onnx",
                "fp16": False,
            }
        if torch is None:
            return {
                "device": "cpu",
                "name": "CPU (ONNX Runtime)",
                "backend": "onnx",
                "fp16": False,
            }

    if torch is not None:
        return {
            "device": "cpu",
            "name": "CPU (PyTorch)",
            "backend": "torch",
            "fp16": False,
        }

    return {
        "device": "cpu",
        "name": "CPU (NumPy/SciPy Analytical)",
        "backend": "cpu",
        "fp16": False,
    }


@dataclass
class BlurXParams:
    """User & CLI configuration parameters for Narrowband & Broadband LRGB BlurXTerminator."""

    correct_only: bool = False
    sharpen_stars: float = 0.25         # 0.00 .. 0.70
    adjust_halos: float = 0.00          # -0.50 .. +0.50
    auto_psf: bool = True
    manual_psf_fwhm: float = 3.2        # 1.0 .. 10.0 px
    sharpen_nonstellar: float = 0.75    # 0.00 .. 1.00
    dark_ringing_guard: bool = True
    rgb_align_psf: bool = True          # Align R/G/B target star FWHM to sharpest channel to remove color fringes
    tile_size: int = 512
    overlap: int = 96
    use_gpu: bool = True


@dataclass
class NoiseXParams:
    """User & CLI configuration parameters for Narrowband & Broadband RGB NoiseXTerminator."""

    denoise: float = 0.90               # 0.00 .. 1.00 (Luminance / per-channel shot-noise suppression)
    detail: float = 0.15                # 0.00 .. 1.00 (SNR-gated fine structure & natural grain retention)
    chroma_denoise: float = 0.65        # 0.00 .. 1.00 (3-ch RGB opponent Cb/Cr color-mottle suppression)
    filter_override: str = "Auto"       # "Auto", "Universal", "Ha", "OIII", "SII", "L", "R", "G", "B", "RGB", "SHO", "HOO", "Broadband"
    hot_pixel_rts_clean: bool = True    # ASI294MM Pro RTS & RGB single-channel warm-pixel pre-filter
    tile_size: int = 512
    overlap: int = 96
    use_gpu: bool = True


@dataclass
class StarXParams:
    """User & CLI configuration parameters for Narrowband StarXTerminator."""

    generate_stars: bool = True
    unscreen_stars: bool = False        # False = linear I - N; True = (I - N) / max(1 - N, 1e-4)
    large_overlap: bool = True          # True = 128px overlap + OIII halo macro-context
    protect_hii_knots: float = 0.50     # 0.0 .. 1.0 narrowband HII knot protection sensitivity
    tile_size: int = 512
    use_gpu: bool = True


# =============================================================================
# Input / Output Normalization Helpers
# =============================================================================


def _prepare_image_chw(
    image: np.ndarray,
) -> Tuple[np.ndarray, bool, np.dtype, bool]:
    """Normalize input array (`2D (H, W)` or `3D (C, H, W)`, `float32`/`uint16`) to `(C, H, W)` float32 `[0, 1]`.

    Returns `(chw_f32, is_2d, orig_dtype, was_hwc)`.
    """
    arr = np.asarray(image)
    orig_dtype = arr.dtype
    is_2d = arr.ndim == 2
    was_hwc = False

    if is_2d:
        chw = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        if arr.shape[0] in (1, 3):
            chw = arr
        elif arr.shape[2] in (1, 3) and arr.shape[0] > 4:
            chw = np.moveaxis(arr, -1, 0)
            was_hwc = True
        else:
            chw = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) array, got shape {arr.shape}")

    if orig_dtype == np.uint16:
        chw_f32 = np.clip(chw.astype(np.float32) / 65535.0, 0.0, 1.0)
    elif orig_dtype == np.uint8:
        chw_f32 = np.clip(chw.astype(np.float32) / 255.0, 0.0, 1.0)
    else:
        chw_f32 = np.clip(chw.astype(np.float32, copy=True), 0.0, 1.0)

    return chw_f32, is_2d, orig_dtype, was_hwc


def _restore_image_format(
    chw_f32: np.ndarray,
    is_2d: bool,
    orig_dtype: np.dtype,
    was_hwc: bool,
) -> np.ndarray:
    """Restore `(C, H, W)` float32 `[0, 1]` back to caller's exact shape and dtype."""
    clipped = np.clip(chw_f32, 0.0, 1.0)
    if is_2d:
        shaped = clipped[0]
    elif was_hwc:
        shaped = np.moveaxis(clipped, 0, -1)
    else:
        shaped = clipped

    if orig_dtype == np.uint16:
        return np.clip(np.rint(shaped * 65535.0), 0, 65535).astype(np.uint16)
    if orig_dtype == np.uint8:
        return np.clip(np.rint(shaped * 255.0), 0, 255).astype(np.uint8)
    if orig_dtype == np.float64:
        return shaped.astype(np.float64)
    return shaped.astype(np.float32, copy=False)


# =============================================================================
# Model Loading (.pt -> .onnx -> Analytical Physics Fallback)
# =============================================================================


def _build_torch_architecture(model_key: str) -> Any:
    from .architectures import BlurXNet, NoiseXNet, StarXNet

    if model_key == "blurx":
        return BlurXNet(in_ch=7, out_ch=1, width=32)
    if model_key == "noisex":
        return NoiseXNet(in_ch=4, out_ch=1, width=40)
    if model_key == "starx":
        return StarXNet(in_ch=2, out_ch=1, width=36)
    raise ValueError(f"Unknown model_key: {model_key}")


def _extract_state_dict(ckpt: Any) -> dict:
    """Unwrap flexible checkpoint dicts (`state_dict`, `model_state_dict`, `model`) and strip prefixes."""
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model", "net", "weights"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break

    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(ckpt)}")

    cleaned = {}
    for k, v in ckpt.items():
        nk = str(k)
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod.") :]
        cleaned[nk] = v
    return cleaned


def _get_neural_runner(
    model_key: str,
    stem_name: str,
    use_gpu: bool,
    fallback_fn: Callable[[np.ndarray], np.ndarray],
) -> Tuple[Callable[[np.ndarray], np.ndarray], dict]:
    """Resolve cached PyTorch `.pt`, ONNX `.onnx`, or analytical fallback runner."""
    models_dir = get_models_dir()
    pt_path = models_dir / f"{stem_name}.pt"
    onnx_path = models_dir / f"{stem_name}.onnx"
    dev_info = get_device_info(use_gpu=use_gpu)

    torch = _try_import_torch()
    if torch is not None and pt_path.is_file():
        mtime = pt_path.stat().st_mtime_ns
        if use_gpu and bool(torch.cuda.is_available()):
            target_dev = "cuda"
            use_fp16 = True
        elif use_gpu and _is_torch_mps_available(torch):
            target_dev = "mps"
            use_fp16 = _check_mps_fp16_autocast(torch)
        else:
            target_dev = "cpu"
            use_fp16 = False

        cache_key = ("torch", model_key, str(pt_path), mtime, target_dev, use_fp16)

        if cache_key not in _MODEL_CACHE:
            try:
                # Always load onto CPU Unified Memory first, then transfer cleanly to cuda/mps/cpu
                ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
                if isinstance(ckpt, torch.nn.Module):
                    net = ckpt.to(target_dev)
                else:
                    net = _build_torch_architecture(model_key)
                    net.load_state_dict(_extract_state_dict(ckpt), strict=True)
                    net = net.to(target_dev)
                net.eval()
            except Exception:
                net = torch.jit.load(str(pt_path), map_location="cpu").to(target_dev)
                net.eval()

            _MODEL_CACHE[cache_key] = net
            logger.info("Loaded trained PyTorch weights: %s on %s (fp16=%s)", pt_path.name, target_dev, use_fp16)

        net = _MODEL_CACHE[cache_key]

        def _torch_infer(batch_nchw: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                xt = torch.from_numpy(np.ascontiguousarray(batch_nchw, dtype=np.float32)).to(
                    target_dev, non_blocking=(target_dev == "cuda")
                )
                if use_fp16 and target_dev in ("cuda", "mps"):
                    try:
                        with torch.amp.autocast(device_type=target_dev, dtype=torch.float16):
                            yt = net(xt)
                    except Exception:
                        yt = net(xt)
                else:
                    yt = net(xt)
                return yt.float().cpu().numpy()

        meta = {
            "backend": "torch",
            "weights_loaded": True,
            "weights_path": str(pt_path),
            "device": dev_info,
        }
        return _torch_infer, meta

    ort = _try_import_ort()
    if ort is not None and onnx_path.is_file():
        mtime = onnx_path.stat().st_mtime_ns
        avail = list(ort.get_available_providers())
        provider_tag = "CPUExecutionProvider"
        if use_gpu and "CUDAExecutionProvider" in avail:
            providers: list[Any] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            provider_tag = "CUDAExecutionProvider"
        elif use_gpu and "CoreMLExecutionProvider" in avail:
            providers = [
                ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}),
                "CPUExecutionProvider",
            ]
            provider_tag = "CoreMLExecutionProvider"
        elif use_gpu and "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            provider_tag = "DmlExecutionProvider"
        else:
            providers = ["CPUExecutionProvider"]

        cache_key = ("onnx", model_key, str(onnx_path), mtime, provider_tag)
        if cache_key not in _MODEL_CACHE:
            try:
                sess = ort.InferenceSession(str(onnx_path), providers=providers)
            except Exception:
                # Fallback in case older ORT rejects CoreML options dict
                plain_prov = [p[0] if isinstance(p, tuple) else p for p in providers]
                sess = ort.InferenceSession(str(onnx_path), providers=plain_prov)
            _MODEL_CACHE[cache_key] = sess
            logger.info("Loaded trained ONNX weights: %s (%s)", onnx_path.name, provider_tag)

        sess = _MODEL_CACHE[cache_key]
        in_meta = sess.get_inputs()[0]
        in_name = in_meta.name
        static_b1 = isinstance(in_meta.shape[0], int) and in_meta.shape[0] == 1

        def _onnx_infer(batch_nchw: np.ndarray) -> np.ndarray:
            x_arr = np.ascontiguousarray(batch_nchw, dtype=np.float32)
            if static_b1 and x_arr.shape[0] > 1:
                outs = [sess.run(None, {in_name: x_arr[i : i + 1]})[0] for i in range(x_arr.shape[0])]
                return np.concatenate(outs, axis=0).astype(np.float32)
            return np.asarray(sess.run(None, {in_name: x_arr})[0], dtype=np.float32)

        meta = {
            "backend": "onnx",
            "weights_loaded": True,
            "weights_path": str(onnx_path),
            "device": dev_info,
        }
        return _onnx_infer, meta

    warn_msg = (
        f"Trained neural weights not found at '{pt_path}' or '{onnx_path}'; "
        f"using physics-guided analytical fallback for '{model_key}'."
    )
    logger.warning(warn_msg)
    meta = {
        "backend": "analytical_fallback",
        "weights_loaded": False,
        "weights_path": None,
        "device": dev_info,
        "warning": warn_msg,
    }
    return fallback_fn, meta


# =============================================================================
# Physics-Guided Analytical Fallbacks (only active when model files don't exist yet)
# =============================================================================


def _analytical_blurx_batch(batch_nchw: np.ndarray) -> np.ndarray:
    """Anisotropic PSF-conditioned damped Richardson-Lucy fallback for 7-channel tiles."""
    bsz, _, h, w = batch_nchw.shape
    out = np.empty((bsz, 1, h, w), dtype=np.float32)

    for b in range(bsz):
        img = np.clip(batch_nchw[b, 0].astype(np.float64), 1e-5, 1.0)
        f_maj = float(2.0 ** (float(np.median(batch_nchw[b, 1])) * _LOG2_12))
        f_min = float(2.0 ** (float(np.median(batch_nchw[b, 2])) * _LOG2_12))
        c2 = float(np.median(batch_nchw[b, 3]))
        s2 = float(np.median(batch_nchw[b, 4]))
        f_tgt = float(2.0 ** (float(np.median(batch_nchw[b, 5])) * _LOG2_12))
        halo_adj = float(np.median(batch_nchw[b, 6]))

        theta = 0.5 * np.arctan2(s2, c2)
        # Differential blur FWHM needed to map target_fwhm -> current (f_maj, f_min)
        df_maj = float(np.sqrt(max(f_maj * f_maj - f_tgt * f_tgt, 0.25)))
        df_min = float(np.sqrt(max(f_min * f_min - f_tgt * f_tgt, 0.16)))

        ksz = int(np.clip(2 * int(np.ceil(1.6 * df_maj)) + 1, 5, 21))
        psf_k = render_elliptical_moffat_kernel(
            size=ksz,
            fwhm_major=max(df_maj, 0.9),
            fwhm_minor=max(df_min, 0.8),
            theta_rad=theta,
            beta=3.0,
        ).astype(np.float64)
        psf_k_T = psf_k[::-1, ::-1].copy()

        est = img.copy()
        for _ in range(5):
            reconv = np.maximum(convolve(est, psf_k, mode="reflect"), 1e-5)
            ratio = np.clip(img / reconv, 0.4, 2.5)
            corr = convolve(ratio, psf_k_T, mode="reflect")
            # Damped RL update prevents noise amplification
            est = np.clip(est * (1.0 + 0.65 * (corr - 1.0)), 1e-5, 1.0)

        if abs(halo_adj) > 1e-3:
            halo_band = gaussian_filter(est, sigma=3.0, mode="reflect") - gaussian_filter(
                est, sigma=12.0, mode="reflect"
            )
            est = np.clip(est + 0.45 * halo_adj * np.maximum(halo_band, 0.0), 0.0, 1.0)

        out[b, 0] = np.clip(est, 0.0, 1.0).astype(np.float32)
    return out


def _analytical_noisex_batch(batch_nchw: np.ndarray) -> np.ndarray:
    """Multi-scale noise-gated à-trous wavelet soft-thresholding fallback for 4-channel tiles."""
    bsz, _, h, w = batch_nchw.shape
    out = np.empty((bsz, 1, h, w), dtype=np.float32)

    for b in range(bsz):
        img = batch_nchw[b, 0].astype(np.float32)
        sigma = np.maximum(batch_nchw[b, 1].astype(np.float32), 1e-4)
        snr_gate = np.clip(batch_nchw[b, 2].astype(np.float32), 0.0, 1.0)

        c0 = img
        c1 = gaussian_filter(c0, sigma=1.0, mode="reflect")
        c2 = gaussian_filter(c1, sigma=2.0, mode="reflect")
        c3 = gaussian_filter(c2, sigma=4.0, mode="reflect")

        w1 = c0 - c1
        w2 = c1 - c2
        w3 = c2 - c3

        # Protect high-SNR edges while shrinking low-SNR noise coefficients
        edge_keep = 0.35 + 0.65 * (1.0 - snr_gate)
        t1 = 2.4 * sigma * edge_keep
        t2 = 1.3 * sigma * edge_keep
        t3 = 0.6 * sigma * edge_keep

        w1_d = np.sign(w1) * np.maximum(np.abs(w1) - t1, 0.0)
        w2_d = np.sign(w2) * np.maximum(np.abs(w2) - t2, 0.0)
        w3_d = np.sign(w3) * np.maximum(np.abs(w3) - t3, 0.0)

        out[b, 0] = np.clip(c3 + w3_d + w2_d + w1_d, 0.0, 1.0)
    return out


def _analytical_starx_batch(batch_nchw: np.ndarray) -> np.ndarray:
    """Multi-scale morphological opening + smooth nebula reconstruction fallback for 2-channel tiles."""
    bsz, _, h, w = batch_nchw.shape
    out = np.empty((bsz, 1, h, w), dtype=np.float32)

    for b in range(bsz):
        img = batch_nchw[b, 0].astype(np.float32)
        macro_bg = batch_nchw[b, 1].astype(np.float32)

        opened_small = grey_opening(img, size=(7, 7))
        opened_med = grey_opening(gaussian_filter(opened_small, sigma=1.0, mode="reflect"), size=(15, 15))
        neb_base = 0.55 * gaussian_filter(opened_small, sigma=1.4, mode="reflect") + 0.45 * gaussian_filter(
            opened_med, sigma=2.8, mode="reflect"
        )

        # Blend toward macro background inside broad bright star halos
        star_diff = np.maximum(img - neb_base, 0.0)
        core_halo = gaussian_filter(maximum_filter(star_diff, size=9), sigma=5.5, mode="reflect")
        halo_w = np.clip((core_halo - 0.12) / 0.35, 0.0, 0.65)
        neb_est = (1.0 - halo_w) * neb_base + halo_w * np.minimum(neb_base, macro_bg + 0.03)

        out[b, 0] = np.clip(np.minimum(neb_est, img), 0.0, 1.0)
    return out


# =============================================================================
# Domain Helpers (Background Floor, Macro Low-Pass, Stellar Mask)
# =============================================================================


def _compute_macro_lowpass_64px(plane_st: np.ndarray) -> np.ndarray:
    """Fast 64px-sigma macro background low-pass filter on `(H, W)` float32."""
    h, w = plane_st.shape
    if min(h, w) <= 128:
        return np.clip(gaussian_filter(plane_st, sigma=32.0, mode="reflect"), 0.0, 1.0).astype(np.float32)

    # 4x downsample -> sigma=16 Gaussian (= 64px full-res equivalent) -> bilinear upsample
    ds_h = max(h // 4, 8)
    ds_w = max(w // 4, 8)
    small = zoom(plane_st, (ds_h / float(h), ds_w / float(w)), order=1)
    small_blur = gaussian_filter(small, sigma=16.0, mode="reflect")
    full = zoom(small_blur, (float(h) / small_blur.shape[0], float(w) / small_blur.shape[1]), order=1)
    if full.shape != (h, w):
        # Guard against +/-1px rounding in zoom
        res = np.empty((h, w), dtype=np.float32)
        ch_h = min(h, full.shape[0])
        ch_w = min(w, full.shape[1])
        res[:ch_h, :ch_w] = full[:ch_h, :ch_w]
        if ch_h < h:
            res[ch_h:, :ch_w] = res[ch_h - 1 : ch_h, :ch_w]
        if ch_w < w:
            res[:, ch_w:] = res[:, ch_w - 1 : ch_w]
        full = res
    return np.clip(full, 0.0, 1.0).astype(np.float32)


def _compute_local_p10_floor(plane_st: np.ndarray) -> np.ndarray:
    """Compute local 15x15 10th-percentile background floor for dark-ringing suppression."""
    h, w = plane_st.shape
    if h * w <= 512 * 512:
        return percentile_filter(plane_st, percentile=10, size=15, mode="reflect").astype(np.float32)

    # Fast 2x strided 8x8 (= 16x16 full-res) 10th-percentile filter upsampled smoothly
    sub = plane_st[::2, ::2]
    p10_sub = percentile_filter(sub, percentile=10, size=8, mode="reflect")
    p10_sub = gaussian_filter(p10_sub, sigma=0.75, mode="reflect")

    sh, sw = p10_sub.shape
    yc = np.clip((np.arange(h, dtype=np.float32) * 0.5), 0.0, max(sh - 1, 0))
    xc = np.clip((np.arange(w, dtype=np.float32) * 0.5), 0.0, max(sw - 1, 0))
    y0 = np.floor(yc).astype(np.int32)
    x0 = np.floor(xc).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (yc - y0)[:, np.newaxis]
    wx = (xc - x0)[np.newaxis, :]

    top = (1.0 - wx) * p10_sub[y0[:, None], x0[None, :]] + wx * p10_sub[y0[:, None], x1[None, :]]
    bot = (1.0 - wx) * p10_sub[y1[:, None], x0[None, :]] + wx * p10_sub[y1[:, None], x1[None, :]]
    return ((1.0 - wy) * top + wy * bot).astype(np.float32)


def _channel_filter_codes(
    base_filter: str,
    channels: int,
    channel_band: str = "Universal",
) -> list[Tuple[str, float]]:
    """Resolve per-channel canonical filter name & `FILTER_CODES` float encoding.

    For 3-channel RGB stacks, assigns wavelength-specific R (640nm), G (532nm), and
    B (450nm skyglow) sensor QE conditioning codes to planes 0, 1, and 2 respectively.
    """
    tok = str(base_filter or "").strip().upper()
    band = str(channel_band or "Universal").strip().upper()

    if channels == 3:
        norm = normalize_filter_name(base_filter, channels=3)
        if norm == "SHO":
            return [("SII", FILTER_CODES["SII"]), ("Ha", FILTER_CODES["Ha"]), ("OIII", FILTER_CODES["OIII"])]
        if norm == "HOO":
            return [("Ha", FILTER_CODES["Ha"]), ("OIII", FILTER_CODES["OIII"]), ("OIII", FILTER_CODES["OIII"])]
        return [
            ("R", FILTER_CODES["R"]),
            ("G", FILTER_CODES["G"]),
            ("B", FILTER_CODES["B"]),
        ]

    if tok in ("L", "LUM", "LUMINANCE"):
        return [("L", FILTER_CODES["L"]) for _ in range(channels)]
    if tok in ("R", "RED"):
        return [("R", FILTER_CODES["R"]) for _ in range(channels)]
    if tok in ("G", "GREEN"):
        return [("G", FILTER_CODES["G"]) for _ in range(channels)]
    if tok in ("B", "BLUE"):
        return [("B", FILTER_CODES["B"]) for _ in range(channels)]
    if tok in ("AUTO", "UNIVERSAL", "BROADBAND", "") and band in ("L", "R", "G", "B"):
        return [(band, FILTER_CODES[band]) for _ in range(channels)]

    norm = normalize_filter_name(base_filter, channels=channels)
    code = FILTER_CODES.get(norm, 0.0)
    return [(norm, float(code)) for _ in range(channels)]


def _suppress_rgb_chroma_mottle(
    rgb_chw: np.ndarray,
    chroma_denoise: float,
) -> Tuple[np.ndarray, float, float]:
    """Luminance-invariant Rec.709 Y/Cb/Cr opponent chrominance denoiser for 3-channel RGB FITS.

    Eliminates green/magenta/blue background color blotches (OSC Bayer & Drizzle mottle) and
    single-channel color speckles while strictly preserving 100% of Rec.709 Luminance `Y`
    spatial sharpness, SPCC neutral background balance, and B-V stellar colors.
    """
    c_str = float(np.clip(chroma_denoise, 0.0, 1.0))
    if rgb_chw.ndim != 3 or rgb_chw.shape[0] != 3 or c_str <= 1e-4:
        return rgb_chw, 0.0, 0.0

    rgb_p, linked_state = mtf_stretch_linked_rgb(rgb_chw, target_median=0.20)
    lum_y = (0.2126 * rgb_p[0] + 0.7152 * rgb_p[1] + 0.0722 * rgb_p[2]).astype(np.float32)
    cb = (rgb_p[2] - lum_y).astype(np.float32)
    cr = (rgb_p[0] - lum_y).astype(np.float32)

    hp_cb = cb - gaussian_filter(cb, sigma=2.0, mode="reflect")
    hp_cr = cr - gaussian_filter(cr, sigma=2.0, mode="reflect")
    chroma_sig_before = float(
        0.5 * (1.4826 * np.median(np.abs(hp_cb)) + 1.4826 * np.median(np.abs(hp_cr)))
    )

    sigma_y, snr_gate_y = estimate_local_noise_map(lum_y, grid_size=32)
    # Pinpoint star & sharp HII edge gate: keeps Planckian B-V star colors 100% saturated
    hp_y = lum_y - gaussian_filter(lum_y, sigma=2.2, mode="reflect")
    star_core = np.clip((hp_y - 2.2 * sigma_y) / np.maximum(3.5 * sigma_y, 1e-4), 0.0, 1.0)
    star_protect = np.clip(maximum_filter(star_core, size=3), 0.0, 1.0).astype(np.float32)

    # 1. Despeckle isolated >2.5-sigma single-channel RGB color outliers outside star cores
    cb_med = median_filter(cb, size=3, mode="reflect")
    cr_med = median_filter(cr, size=3, mode="reflect")
    sig_floor = np.maximum(sigma_y, 1e-4)
    cb_clean = np.where((np.abs(cb - cb_med) > 2.5 * sig_floor) & (star_protect < 0.25), cb_med, cb)
    cr_clean = np.where((np.abs(cr - cr_med) > 2.5 * sig_floor) & (star_protect < 0.25), cr_med, cr)

    # 2. Multi-scale opponent chrominance mottle filter (1.8px fine speckles + 4.8px mottle blotches)
    cb_smooth = 0.42 * gaussian_filter(cb_clean, sigma=1.8, mode="reflect") + 0.58 * gaussian_filter(
        cb_clean, sigma=4.8, mode="reflect"
    )
    cr_smooth = 0.42 * gaussian_filter(cr_clean, sigma=1.8, mode="reflect") + 0.58 * gaussian_filter(
        cr_clean, sigma=4.8, mode="reflect"
    )

    w_chroma = c_str * (1.0 - 0.62 * snr_gate_y) * (1.0 - star_protect)
    cb_out = cb + w_chroma * (cb_smooth - cb)
    cr_out = cr + w_chroma * (cr_smooth - cr)

    # 3. Exact luminance-invariant inverse (0.2126*r_p + 0.7152*g_p + 0.0722*b_p == lum_y)
    r_p = lum_y + cr_out
    b_p = lum_y + cb_out
    g_p = (lum_y - 0.2126 * r_p - 0.0722 * b_p) / 0.7152
    rgb_p_out = np.clip(np.stack([r_p, g_p, b_p], axis=0), 0.0, 1.0).astype(np.float32)

    hp_cb_a = (rgb_p_out[2] - lum_y) - gaussian_filter(rgb_p_out[2] - lum_y, sigma=2.0, mode="reflect")
    hp_cr_a = (rgb_p_out[0] - lum_y) - gaussian_filter(rgb_p_out[0] - lum_y, sigma=2.0, mode="reflect")
    chroma_sig_after = float(
        0.5 * (1.4826 * np.median(np.abs(hp_cb_a)) + 1.4826 * np.median(np.abs(hp_cr_a)))
    )

    rgb_lin_out = np.clip(mtf_unstretch(rgb_p_out, linked_state), 0.0, 1.0).astype(np.float32)
    return rgb_lin_out, chroma_sig_before, chroma_sig_after


# =============================================================================
# Public High-Level Processors: run_blurx, run_noisex, run_starx
# =============================================================================


def run_blurx(
    image: np.ndarray,
    params: BlurXParams = BlurXParams(),
    fits_ctx: Optional[FITSContext] = None,
    siril_stars: Optional[list] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, dict]:
    """Run spatially-varying PSF-aware Narrowband BlurXTerminator deconvolution."""
    t0 = time.perf_counter()
    chw_f32, is_2d, orig_dtype, was_hwc = _prepare_image_chw(image)
    c_count, h, w = chw_f32.shape

    if fits_ctx is None:
        fits_ctx = analyze_fits_context(chw_f32[0] if is_2d else chw_f32)

    infer_fn, runner_meta = _get_neural_runner(
        model_key="blurx",
        stem_name="blurx_nb_v1",
        use_gpu=params.use_gpu,
        fallback_fn=_analytical_blurx_batch,
    )

    sharpen_stars = float(np.clip(params.sharpen_stars, 0.0, 0.70))
    sharpen_nonstellar = float(np.clip(params.sharpen_nonstellar, 0.0, 1.0))
    halo_adj_val = float(np.clip(params.adjust_halos, -0.50, 0.50))
    manual_fwhm = None if params.auto_psf else float(np.clip(params.manual_psf_fwhm, 1.0, 10.0))

    # Per-channel PSF estimation captures wavelength-specific OIII bloat vs tight Ha
    # as well as Broadband RGB chromatic focus shift & atmospheric dispersion
    is_nb_composite = c_count == 3 and fits_ctx.filter_name in ("SHO", "HOO")
    shared_psf: Optional[PSFField] = None
    if c_count == 3 and not is_nb_composite and not params.auto_psf:
        shared_psf = estimate_psf_field(chw_f32, siril_stars=siril_stars, manual_psf_fwhm=manual_fwhm)

    psfs: list[PSFField] = []
    for c in range(c_count):
        if shared_psf is not None:
            psfs.append(shared_psf)
        else:
            use_stars = siril_stars if (c_count == 1 or c == 1) else None
            psfs.append(estimate_psf_field(chw_f32[c], siril_stars=use_stars, manual_psf_fwhm=manual_fwhm))

    # Polychromatic RGB Star-FWHM Alignment: converge R, G, and bloated B stars to a
    # common sharpest reference diameter so blue/purple chromatic fringes vanish while
    # preserving true Planckian B-V star colors!
    do_rgb_psf_align = bool(c_count == 3 and not is_nb_composite and params.rgb_align_psf)
    rgb_common_minor: Optional[np.ndarray] = None
    if do_rgb_psf_align:
        rgb_common_minor = np.minimum(
            np.minimum(psfs[0].fwhm_minor, psfs[1].fwhm_minor),
            psfs[2].fwhm_minor,
        ).astype(np.float32)

    out_chw = np.empty_like(chw_f32, dtype=np.float32)
    psf_summaries = []

    for c in range(c_count):
        if cancel_cb is not None and bool(cancel_cb()):
            raise InterruptedError("BlurX processing cancelled by user.")

        plane = chw_f32[c]
        psf = psfs[c]
        ref_minor = rgb_common_minor if rgb_common_minor is not None else psf.fwhm_minor

        if params.correct_only:
            target_fwhm = ref_minor.copy()
        else:
            target_fwhm = np.clip(
                ref_minor * (1.0 - 0.72 * sharpen_stars),
                1.05,
                12.0,
            ).astype(np.float32)

        plane_st, mtf_state = mtf_stretch(plane, target_median=0.20)
        sigma_map, snr_gate = estimate_local_noise_map(plane_st, grid_size=32)

        inp_7chw = np.stack(
            [
                plane_st,
                np.asarray(normalize_fwhm(psf.fwhm_major), dtype=np.float32),
                np.asarray(normalize_fwhm(psf.fwhm_minor), dtype=np.float32),
                psf.cos2theta,
                psf.sin2theta,
                np.asarray(normalize_fwhm(target_fwhm), dtype=np.float32),
                np.full((h, w), halo_adj_val, dtype=np.float32),
            ],
            axis=0,
        )

        def _ch_prog(msg: str, frac: float) -> None:
            if progress_cb is not None:
                overall = (c + frac) / float(c_count)
                progress_cb(msg, overall)

        stage_lbl = f"BlurX Ch{c + 1}/{c_count}" if c_count > 1 else "BlurX Deconvolution"
        deconv_st = tiled_inference(
            planes_chw=inp_7chw,
            infer_fn=infer_fn,
            tile_size=params.tile_size,
            overlap=params.overlap,
            batch_size=4 if runner_meta["device"]["device"] in ("cuda", "mps", "coreml", "dml") else 2,
            progress_cb=_ch_prog,
            cancel_cb=cancel_cb,
            stage_label=stage_lbl,
        )[0]

        # Separate stellar vs non-stellar blending with strict SNR noise gate
        local_bg = gaussian_filter(plane_st, sigma=4.5, mode="reflect")
        star_excess = np.maximum(plane_st - local_bg, 0.0)
        star_seed = np.clip(
            (star_excess - 3.2 * sigma_map) / (4.5 * sigma_map + 0.025),
            0.0,
            1.0,
        )
        stellar_mask = np.clip(
            gaussian_filter(maximum_filter(star_seed, size=5), sigma=2.2, mode="reflect") * 1.25,
            0.0,
            1.0,
        ).astype(np.float32)

        has_aberration = psf.median_ellipticity > 0.04
        if params.correct_only:
            w_star = 1.0
            w_nonstellar = np.zeros_like(snr_gate)
        else:
            if sharpen_stars <= 1e-4 and abs(halo_adj_val) <= 1e-4 and not has_aberration:
                w_star = 0.0
            else:
                w_star = 1.0
            w_nonstellar = (sharpen_nonstellar * snr_gate).astype(np.float32)

        blend = stellar_mask * w_star + (1.0 - stellar_mask) * w_nonstellar
        blended_st = plane_st + blend * (deconv_st - plane_st)

        # Dark-ringing ("panda-eye") guard on bright Ha/OIII nebulosity around deconvolved stars
        if params.dark_ringing_guard:
            ring_zone = np.clip(
                gaussian_filter(maximum_filter(stellar_mask, size=9), sigma=3.0, mode="reflect") * 1.3,
                0.0,
                1.0,
            )
            bg_p10 = _compute_local_p10_floor(plane_st)
            # Never force naturally dark pixels upward; only prevent deconvolution overshoot
            # from digging below the local 15x15 10th-percentile nebula floor around stars
            safe_floor = np.minimum(plane_st, bg_p10)
            guarded = np.maximum(blended_st, safe_floor)
            blended_st = (1.0 - ring_zone) * blended_st + ring_zone * guarded

        out_chw[c] = np.clip(
            mtf_unstretch(np.clip(blended_st, 0.0, 1.0).astype(np.float32), mtf_state),
            0.0,
            1.0,
        )
        psf_summaries.append(
            {
                "median_fwhm": psf.median_fwhm,
                "median_ellipticity": psf.median_ellipticity,
                "num_stars": psf.num_stars,
                "target_fwhm_median": float(np.median(target_fwhm)),
            }
        )

    restored = _restore_image_format(out_chw, is_2d=is_2d, orig_dtype=orig_dtype, was_hwc=was_hwc)
    elapsed = float(time.perf_counter() - t0)
    info = {
        "tool": "BlurXTerminator",
        "elapsed_s": elapsed,
        "backend": runner_meta["backend"],
        "weights_loaded": runner_meta["weights_loaded"],
        "weights_path": runner_meta["weights_path"],
        "device": runner_meta["device"],
        "median_fwhm_before": float(np.mean([s["median_fwhm"] for s in psf_summaries])),
        "rgb_psf_aligned": do_rgb_psf_align,
        "median_ellipticity_before": float(np.mean([s["median_ellipticity"] for s in psf_summaries])),
        "target_fwhm_median": float(np.mean([s["target_fwhm_median"] for s in psf_summaries])),
        "num_stars": int(max(s["num_stars"] for s in psf_summaries)),
        "per_channel_psf": psf_summaries,
        "fits_context": fits_ctx,
    }
    if "warning" in runner_meta:
        info["warning"] = runner_meta["warning"]
    return restored, info


def run_noisex(
    image: np.ndarray,
    params: NoiseXParams = NoiseXParams(),
    fits_ctx: Optional[FITSContext] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, dict]:
    """Run Sony IMX492 physics-conditioned Narrowband NoiseXTerminator denoising."""
    t0 = time.perf_counter()
    chw_f32, is_2d, orig_dtype, was_hwc = _prepare_image_chw(image)
    c_count, h, w = chw_f32.shape

    if fits_ctx is None:
        fits_ctx = analyze_fits_context(chw_f32[0] if is_2d else chw_f32)

    infer_fn, runner_meta = _get_neural_runner(
        model_key="noisex",
        stem_name="noisex_nb_v1",
        use_gpu=params.use_gpu,
        fallback_fn=_analytical_noisex_batch,
    )

    denoise_str = float(np.clip(params.denoise, 0.0, 1.0))
    detail_str = float(np.clip(params.detail, 0.0, 1.0))
    chroma_str = float(np.clip(params.chroma_denoise, 0.0, 1.0))

    raw_override = str(params.filter_override or "Auto").strip()
    ctx_band = str(getattr(fits_ctx, "channel_band", fits_ctx.filter_name) or fits_ctx.filter_name)
    base_filt = fits_ctx.filter_name if raw_override.lower() in ("auto", "universal") else raw_override
    ch_filters = _channel_filter_codes(base_filt, channels=c_count, channel_band=ctx_band)

    out_chw = np.empty_like(chw_f32, dtype=np.float32)
    sigmas_before = []
    sigmas_after = []

    for c in range(c_count):
        if cancel_cb is not None and bool(cancel_cb()):
            raise InterruptedError("NoiseX processing cancelled by user.")

        plane = chw_f32[c]
        if params.hot_pixel_rts_clean:
            plane = clean_rts_warm_pixels(plane, threshold_sigma=6.5)

        plane_st, mtf_state = mtf_stretch(plane, target_median=0.20)
        sigma_map, snr_gate = estimate_local_noise_map(plane_st, grid_size=32)
        sigmas_before.append(float(np.median(sigma_map)))

        if denoise_str <= 1e-4:
            # Pure Chroma-Only mode when denoise == 0 on 3-ch RGB: skip neural luma smoothing!
            final_st = plane_st.copy()
        else:
            _, f_code = ch_filters[c]
            filter_map = np.full((h, w), f_code, dtype=np.float32)
            inp_4chw = np.stack([plane_st, sigma_map, snr_gate, filter_map], axis=0)

            def _ch_prog(msg: str, frac: float) -> None:
                if progress_cb is not None:
                    overall = (c + frac) / float(c_count)
                    progress_cb(msg, overall)

            ch_tag = ch_filters[c][0]
            stage_lbl = f"NoiseX {ch_tag} ({c + 1}/{c_count})" if c_count > 1 else "NoiseX Denoising"
            denoised_st = tiled_inference(
                planes_chw=inp_4chw,
                infer_fn=infer_fn,
                tile_size=params.tile_size,
                overlap=params.overlap,
                batch_size=4 if runner_meta["device"]["device"] in ("cuda", "mps", "coreml", "dml") else 2,
                progress_cb=_ch_prog,
                cancel_cb=cancel_cb,
                stage_label=stage_lbl,
            )[0]

            removed_st = plane_st - denoised_st
            base_st = plane_st - denoise_str * removed_st

            # Frequency-separated Detail reinjection: preserves crisp Ha/L/RGB dust rims & shock
            # filaments on high-SNR structures + subtle outlier-clamped astronomical micro-grain
            # while keeping empty sky background fully denoised according to params.denoise
            if detail_str > 1e-4:
                fine_band = denoised_st - gaussian_filter(denoised_st, sigma=1.25, mode="reflect")
                mid_band = gaussian_filter(denoised_st, sigma=1.25, mode="reflect") - gaussian_filter(
                    denoised_st, sigma=2.8, mode="reflect"
                )
                struct_detail = snr_gate * (0.65 * fine_band + 0.35 * mid_band)
                safe_grain = np.clip(removed_st, -1.4 * sigma_map, 1.4 * sigma_map)
                grain_reinject = (0.12 + 0.88 * snr_gate) * safe_grain
                final_st = np.clip(
                    base_st + detail_str * (0.55 * struct_detail + 0.45 * denoise_str * grain_reinject),
                    0.0,
                    1.0,
                ).astype(np.float32)
            else:
                final_st = np.clip(base_st, 0.0, 1.0).astype(np.float32)

        sigma_post, _ = estimate_local_noise_map(final_st, grid_size=32)
        sigmas_after.append(float(np.median(sigma_post)))

        out_chw[c] = np.clip(mtf_unstretch(final_st, mtf_state), 0.0, 1.0)

    chroma_sig_bef = 0.0
    chroma_sig_aft = 0.0
    rgb_chroma_applied = False
    if c_count == 3 and chroma_str > 1e-4:
        out_chw, chroma_sig_bef, chroma_sig_aft = _suppress_rgb_chroma_mottle(out_chw, chroma_str)
        rgb_chroma_applied = True

    restored = _restore_image_format(out_chw, is_2d=is_2d, orig_dtype=orig_dtype, was_hwc=was_hwc)
    elapsed = float(time.perf_counter() - t0)
    info = {
        "tool": "NoiseXTerminator",
        "elapsed_s": elapsed,
        "backend": runner_meta["backend"],
        "weights_loaded": runner_meta["weights_loaded"],
        "weights_path": runner_meta["weights_path"],
        "device": runner_meta["device"],
        "filter_used": raw_override if raw_override.lower() not in ("auto", "") else ctx_band,
        "channel_filters": ch_filters,
        "rts_cleaned": bool(params.hot_pixel_rts_clean),
        "rgb_chroma_denoised": rgb_chroma_applied,
        "chroma_denoise": chroma_str if c_count == 3 else 0.0,
        "chroma_sigma_before": chroma_sig_bef,
        "chroma_sigma_after": chroma_sig_aft,
        "sigma_stretched_before": float(np.mean(sigmas_before)),
        "sigma_stretched_after": float(np.mean(sigmas_after)),
        "fits_context": fits_ctx,
    }
    if "warning" in runner_meta:
        info["warning"] = runner_meta["warning"]
    return restored, info


def run_starx(
    image: np.ndarray,
    params: StarXParams = StarXParams(),
    fits_ctx: Optional[FITSContext] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Run multi-scale dilated Narrowband StarXTerminator star & OIII halo separation."""
    t0 = time.perf_counter()
    chw_f32, is_2d, orig_dtype, was_hwc = _prepare_image_chw(image)
    c_count, h, w = chw_f32.shape

    if fits_ctx is None:
        fits_ctx = analyze_fits_context(chw_f32[0] if is_2d else chw_f32)

    infer_fn, runner_meta = _get_neural_runner(
        model_key="starx",
        stem_name="starx_nb_v1",
        use_gpu=params.use_gpu,
        fallback_fn=_analytical_starx_batch,
    )

    overlap = 128 if params.large_overlap else 64
    hii_prot = float(np.clip(params.protect_hii_knots, 0.0, 1.0))

    starless_chw = np.empty_like(chw_f32, dtype=np.float32)

    for c in range(c_count):
        if cancel_cb is not None and bool(cancel_cb()):
            raise InterruptedError("StarX processing cancelled by user.")

        orig_c = chw_f32[c]
        plane_st, mtf_state = mtf_stretch(orig_c, target_median=0.20)
        macro_bg = _compute_macro_lowpass_64px(plane_st)
        inp_2chw = np.stack([plane_st, macro_bg], axis=0)

        def _ch_prog(msg: str, frac: float) -> None:
            if progress_cb is not None:
                overall = (c + frac) / float(c_count)
                progress_cb(msg, overall)

        stage_lbl = f"StarX Ch{c + 1}/{c_count}" if c_count > 1 else "StarX Star Removal"
        pred_starless_st = tiled_inference(
            planes_chw=inp_2chw,
            infer_fn=infer_fn,
            tile_size=params.tile_size,
            overlap=overlap,
            batch_size=4 if runner_meta["device"]["device"] in ("cuda", "mps", "coreml", "dml") else 2,
            progress_cb=_ch_prog,
            cancel_cb=cancel_cb,
            stage_label=stage_lbl,
        )[0]

        star_removed_st = np.maximum(plane_st - np.clip(pred_starless_st, 0.0, 1.0), 0.0)
        sigma_st, _ = estimate_local_noise_map(plane_st, grid_size=32)

        # Narrowband HII emission knot protection:
        # True stars (even saturated/FWHM~4px) have compact concentrated radial peaks;
        # genuinely extended non-stellar HII emission regions have broad (>10px) connected
        # support where 7x7 morphological opening remains high relative to 21x21 background.
        if hii_prot > 1e-4:
            broad_struct = grey_opening(gaussian_filter(plane_st, sigma=1.2, mode="reflect"), size=(11, 11))
            macro_local = grey_opening(broad_struct, size=(27, 27))
            extended_excess = np.maximum(broad_struct - macro_local, 0.0)
            # Only protect genuinely broad (>11px) non-stellar emission plateaus, never 1-5px star cores
            knot_prob = np.clip((extended_excess - 3.0 * sigma_st) / (0.12 + 1e-4), 0.0, 1.0)
            knot_prob = gaussian_filter(knot_prob, sigma=3.5, mode="reflect")
            star_removed_st = star_removed_st * (1.0 - 0.55 * hii_prot * knot_prob)

        raw_starless_st = np.clip(plane_st - star_removed_st, 0.0, 1.0).astype(np.float32)

        # Star-footprint pockmark & bullseye ring healer:
        # Inside removed star footprints, eliminate dark donut moats or 1-2px residual central pips
        # by blending high-frequency footprint anomalies into a smooth local nebula surface + natural sky grain.
        footprint_seed = np.clip((star_removed_st - 2.2 * sigma_st) / (4.0 * sigma_st + 0.02), 0.0, 1.0)
        footprint_mask = np.clip(
            gaussian_filter(maximum_filter(footprint_seed, size=5), sigma=2.0, mode="reflect") * 1.15,
            0.0,
            1.0,
        ).astype(np.float32)

        if float(np.max(footprint_mask)) > 0.05:
            # Smooth local nebula interpolation across star cores (rejects both dark moats and central pips)
            neb_opened = grey_opening(raw_starless_st, size=(5, 5))
            neb_p55 = percentile_filter(raw_starless_st, percentile=60, size=13, mode="reflect")
            smooth_neb = gaussian_filter(0.35 * neb_opened + 0.65 * neb_p55, sigma=2.2, mode="reflect")
            # Match local astronomical sky micro-grain inside healed star cores so texture is seamless
            rng_grain = np.random.default_rng(int(h * 1009 + w * 37 + c * 97))
            micro_grain = gaussian_filter(
                rng_grain.normal(0.0, 1.0, size=(h, w)).astype(np.float32),
                sigma=0.55,
                mode="reflect",
            )
            micro_grain = micro_grain / max(float(np.std(micro_grain)), 1e-5) * (0.75 * sigma_st)
            healed_neb = np.clip(smooth_neb + micro_grain, 0.0, 1.0)
            final_starless_st = (1.0 - footprint_mask) * raw_starless_st + footprint_mask * np.minimum(
                healed_neb, plane_st
            )
        else:
            final_starless_st = raw_starless_st

        final_starless_st = np.clip(final_starless_st, 0.0, 1.0).astype(np.float32)
        unstretched_c = np.clip(mtf_unstretch(final_starless_st, mtf_state), 0.0, 1.0)
        # Enforce strict flux conservation: starless plane never exceeds original input
        starless_chw[c] = np.minimum(unstretched_c, orig_c)

    stars_out: Optional[np.ndarray] = None
    if params.generate_stars:
        if params.unscreen_stars:
            stars_chw = np.clip(
                (chw_f32 - starless_chw) / np.maximum(1.0 - starless_chw, 1e-4),
                0.0,
                1.0,
            )
        else:
            stars_chw = np.clip(chw_f32 - starless_chw, 0.0, 1.0)
        stars_out = _restore_image_format(
            stars_chw, is_2d=is_2d, orig_dtype=orig_dtype, was_hwc=was_hwc
        )

    starless_out = _restore_image_format(
        starless_chw, is_2d=is_2d, orig_dtype=orig_dtype, was_hwc=was_hwc
    )
    elapsed = float(time.perf_counter() - t0)
    info = {
        "tool": "StarXTerminator",
        "elapsed_s": elapsed,
        "backend": runner_meta["backend"],
        "weights_loaded": runner_meta["weights_loaded"],
        "weights_path": runner_meta["weights_path"],
        "device": runner_meta["device"],
        "overlap": overlap,
        "generate_stars": bool(params.generate_stars),
        "unscreen_stars": bool(params.unscreen_stars),
        "protect_hii_knots": hii_prot,
        "fits_context": fits_ctx,
    }
    if "warning" in runner_meta:
        info["warning"] = runner_meta["warning"]
    return starless_out, stars_out, info
