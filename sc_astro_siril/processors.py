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
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# Ensure PyTorch MPS gracefully falls back to CPU on any edge op on macOS Apple Silicon
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    convolve,
    gaussian_filter,
    grey_opening,
    maximum_filter,
    median_filter,
    percentile_filter,
    zoom,
)

from .mtf_tiling import (
    _apply_mtf_f64,
    _invert_mtf_f64,
    _solve_mtf_m,
    mtf_stretch,
    mtf_stretch_linked_rgb,
    mtf_unstretch,
    tiled_inference,
)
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

logger = logging.getLogger("sc_astro_siril")

_MODEL_CACHE: Dict[Tuple[Any, ...], Any] = {}
_LOG2_12 = float(np.log2(12.0))
_APPLE_CHIP_CACHE: Optional[str] = None
_MPS_FP16_AUTOCAST_OK: Optional[bool] = None


def get_models_dir() -> Path:
    """Return cross-platform directory holding trained `.pt` / `.onnx` weights."""
    env_dir = os.environ.get("SC_ASTRO_MODELS_DIR") or os.environ.get("RC_ASTRO_MODELS_DIR")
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
    adaptive: bool = False             # Siril opts into FieldNet for linear data
    narrowband_model: bool = True      # Dedicated linear mono Ha, SII and OIII denoiser


@dataclass
class StarXParams:
    """User & CLI configuration parameters for 6-Channel Narrowband & Broadband StarXTerminator."""

    generate_stars: bool = True
    unscreen_stars: bool = False        # False = linear I - N; True = (I - N) / max(1 - N, 1e-4)
    large_overlap: bool = True          # True = 128px+ overlap & giant/eccentric filter ghost halo pass
    protect_hii_knots: float = 0.25     # 0.0 .. 1.0 anisotropic non-stellar filament/galaxy guard
    halo_suppression: float = 0.85      # 0.0 .. 1.0 large aureole & dielectric filter ghost suppression
    filter_override: str = "Auto"       # "Auto", "Universal", "Ha", "OIII", "SII", "R", "G", "B", "L", "RGB", "SHO", "HOO"
    tile_size: int = 512
    use_gpu: bool = True
    adaptive: bool = False
    recombine: bool = False
    shrink_strength: float = 0.65


def plan_field_stages(stages, star, *, preview=False):
    """Keep each user step. Defer optional star addition until after NoiseX."""
    stages = list(stages)
    if "sxt" in stages and "nxt" in stages[stages.index("sxt")+1:] and (star.recombine or preview):
        stages.append("compose")
        star = replace(star, generate_stars=True, recombine=False)
    return stages, star


def recompose_image(image, layer, params, *, cache_preview=False):
    """Add a saved, full-sized layer to the current (possibly denoised) sky."""
    from .field_joint import compose, contraction
    if layer is None or image.shape != layer.shape:
        raise ValueError("Recomposition requires a matching star layer")
    scale = 1.
    if image.dtype.kind == "f" and max(image.max(), layer.max()) > 1.5:
        scale = max(65535., float(image.max()), float(layer.max()))
    sky, *fmt = _prepare_image_chw(image if scale == 1 else image/scale)
    fmt.append(scale)
    stars = _prepare_image_chw(layer if scale == 1 else layer/scale)[0]
    factor = contraction(stars)
    info = dict(tool="Recompose", recombine=params.recombine, shrink_strength=params.shrink_strength)
    if cache_preview:
        info["preview_layers"] = (sky, stars, factor, fmt)
    if not params.recombine:
        return image, info
    out = compose(sky, stars, factor, params.shrink_strength, params.unscreen_stars)
    return _restore_image_format(out, *fmt), info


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
    float_scale: float = 1.,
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
    if float_scale != 1.:
        shaped = shaped * float_scale
    if orig_dtype == np.float64:
        return shaped.astype(np.float64)
    return shaped.astype(np.float32, copy=False)


# =============================================================================
# Model Loading (.pt -> .onnx -> Analytical Physics Fallback)
# =============================================================================


def _build_torch_architecture(model_key: str) -> Any:
    if model_key == "narrowband":
        from .narrowband_net import NarrowbandNet
        return NarrowbandNet()
    if model_key == "field_joint":
        from .field_rgb import FieldNet
        return FieldNet(outputs=4)
    from .architectures import BlurXNet, NoiseXNet, StarXNet, StarXNetV2, StarXRGBNet

    if model_key == "blurx":
        return BlurXNet(in_ch=7, out_ch=1, width=32)
    if model_key == "noisex":
        return NoiseXNet(in_ch=4, out_ch=1, width=40)
    if model_key == "starx":
        return StarXNet(in_ch=2, out_ch=1, width=36)
    if model_key == "starx_v2":
        return StarXNetV2(in_ch=4, out_ch=1, width=32)
    if model_key == "starx_rgb":
        return StarXRGBNet(in_channels=3)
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


def _release_mps_cache(torch_mod: Any = None) -> None:
    """Reclaim Apple Silicon Metal Unified Memory buffers after tiled full-frame inference."""
    tm = _try_import_torch() if torch_mod is None else torch_mod
    if tm is None or not _is_torch_mps_available(tm):
        return
    try:
        mps_mod = getattr(tm, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_mod.empty_cache()
    except Exception:
        pass


def _get_neural_runner(
    model_key: str,
    stem_name: str,
    use_gpu: bool,
    fallback_fn: Callable[[np.ndarray], np.ndarray],
) -> Tuple[Callable[[np.ndarray], np.ndarray], dict]:
    """Resolve cached PyTorch `.pt`, ONNX `.onnx`, or analytical fallback runner."""
    bundled = model_key in ("field_joint", "narrowband")
    models_dir = Path(__file__).parent / "weights" if bundled else get_models_dir()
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
            # Linear sky-unit models (FieldNet & NarrowbandNet) run in exact Metal FP32
            # on Apple Silicon so faint OIII/SII sky flatness has zero FP16 quantization drift.
            use_fp16 = False if bundled else _check_mps_fp16_autocast(torch)
        else:
            target_dev = "cpu"
            use_fp16 = False

        cache_key = ("torch", model_key, str(pt_path), mtime, target_dev, use_fp16)

        if cache_key not in _MODEL_CACHE:
            try:
                # Always load onto CPU Unified Memory first, then transfer cleanly to cuda/mps/cpu
                ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=bundled)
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
        active_dev = [target_dev]

        def _torch_infer(batch_nchw: np.ndarray) -> np.ndarray:
            arr = np.ascontiguousarray(batch_nchw, dtype=np.float32)
            with torch.inference_mode():
                dev_now = active_dev[0]
                try:
                    xt = torch.from_numpy(arr).to(dev_now, non_blocking=(dev_now == "cuda"))
                    if use_fp16 and dev_now in ("cuda", "mps"):
                        try:
                            with torch.amp.autocast(device_type=dev_now, dtype=torch.float16):
                                yt = net(xt)
                        except Exception:
                            yt = net(xt)
                    else:
                        yt = net(xt)
                    if dev_now == "mps" and not bool(torch.isfinite(yt).all()):
                        raise RuntimeError("Non-finite output on Apple Metal MPS")
                    return yt.float().cpu().numpy()
                except Exception as exc:
                    if dev_now == "mps":
                        logger.warning(
                            "Apple Metal MPS fallback to CPU for %s (%s); preserving full FP32 accuracy.",
                            stem_name,
                            exc,
                        )
                        net.to("cpu")
                        active_dev[0] = "cpu"
                        _release_mps_cache(torch)
                        return net(torch.from_numpy(arr)).float().cpu().numpy()
                    raise

        eff_dev_info = dict(dev_info)
        if target_dev == "mps":
            eff_dev_info["fp16"] = bool(use_fp16)
        meta = {
            "backend": "torch",
            "weights_loaded": True,
            "weights_path": str(pt_path),
            "device": eff_dev_info,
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
                ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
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
            sess = None
            candidates = [providers]
            if provider_tag == "CoreMLExecutionProvider":
                candidates.extend(
                    [
                        [("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}), "CPUExecutionProvider"],
                        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                        ["CPUExecutionProvider"],
                    ]
                )
            else:
                candidates.append([p[0] if isinstance(p, tuple) else p for p in providers])
            last_exc: Optional[Exception] = None
            for cand_prov in candidates:
                try:
                    sess = ort.InferenceSession(str(onnx_path), providers=cand_prov)
                    break
                except Exception as exc:
                    last_exc = exc
            if sess is None:
                raise RuntimeError(f"Failed to create ONNX Runtime session for {onnx_path}: {last_exc}")
            _MODEL_CACHE[cache_key] = sess
            logger.info("Loaded trained ONNX weights: %s (%s)", onnx_path.name, provider_tag)

        sess = _MODEL_CACHE[cache_key]
        in_meta = sess.get_inputs()[0]
        in_name = in_meta.name
        static_b1 = isinstance(in_meta.shape[0], int) and in_meta.shape[0] == 1

        def _run_sess(s_obj: Any, x_arr: np.ndarray) -> np.ndarray:
            if static_b1 and x_arr.shape[0] > 1:
                outs = [s_obj.run(None, {in_name: x_arr[i : i + 1]})[0] for i in range(x_arr.shape[0])]
                return np.concatenate(outs, axis=0).astype(np.float32)
            return np.asarray(s_obj.run(None, {in_name: x_arr})[0], dtype=np.float32)

        def _onnx_infer(batch_nchw: np.ndarray) -> np.ndarray:
            x_arr = np.ascontiguousarray(batch_nchw, dtype=np.float32)
            try:
                out_arr = _run_sess(sess, x_arr)
                if provider_tag == "CoreMLExecutionProvider" and not np.isfinite(out_arr).all():
                    raise RuntimeError("Non-finite output on CoreML ExecutionProvider")
                return out_arr
            except Exception as exc:
                if provider_tag != "CPUExecutionProvider":
                    cpu_key = ("onnx", model_key, str(onnx_path), mtime, "CPUExecutionProvider")
                    if cpu_key not in _MODEL_CACHE:
                        logger.warning(
                            "ONNX %s fallback to CPUExecutionProvider for %s (%s)",
                            provider_tag,
                            stem_name,
                            exc,
                        )
                        _MODEL_CACHE[cpu_key] = ort.InferenceSession(
                            str(onnx_path), providers=["CPUExecutionProvider"]
                        )
                    return _run_sess(_MODEL_CACHE[cpu_key], x_arr)
                raise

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


def _noisex_stf_stretch(
    plane: np.ndarray,
    target_bg: float = 0.18,
) -> Tuple[np.ndarray, dict]:
    """Lossless float64 black-point anchored Auto-STF for linear astronomical stacks in NoiseX.

    Prevents tight-pedestal stacks (e.g. `med ~ 0.00145, p99 ~ 0.0030` after Siril Linear Match)
    from being compressed into a 3% MTF band: anchors `c0` strictly below the darkest active pixel
    (`min(min_active - 1e-6, bg_med - 4.0 * bg_sig)` -> zero shadow clipping!) and inverts in float64.
    """
    arr = np.asarray(plane, dtype=np.float32)
    h, w = arr.shape
    stride = max(int(np.sqrt((h * w) / 262144.0)), 1)
    sub = arr[::stride, ::stride].ravel()
    raw_med_all = float(np.median(sub))
    if raw_med_all >= 0.12:
        return arr.copy(), {"stretched": False, "c0": 0.0, "span": 1.0, "m": 0.5, "bg_med": raw_med_all, "bg_sig": 0.01}

    pos_mask_sub = sub > 1e-7
    active = sub[pos_mask_sub] if int(np.count_nonzero(pos_mask_sub)) >= 64 else sub
    bg_med = float(np.median(active))
    bg_mad = float(np.median(np.abs(active - bg_med)))
    bg_sig = max(1.4826 * bg_mad, 1e-7)

    pos_all = arr > 1e-7
    min_active = float(np.min(arr[pos_all])) if bool(np.any(pos_all)) else float(np.min(arr))
    c0 = max(0.0, min(min_active - 1e-6, bg_med - 4.0 * bg_sig))
    c1 = max(float(np.max(arr)), bg_med + 12.0 * bg_sig, c0 + 1e-5)
    span = float(c1 - c0)
    if span <= 1e-7:
        return arr.copy(), {"stretched": False, "c0": 0.0, "span": 1.0, "m": 0.5, "bg_med": bg_med, "bg_sig": bg_sig}

    x_norm = np.clip((arr.astype(np.float64) - c0) / span, 0.0, 1.0)
    m0 = float((bg_med - c0) / span)
    t_bg = float(np.clip(target_bg, 0.12, 0.25))
    m = 0.5 if m0 >= t_bg else _solve_mtf_m(max(m0, 1e-8), t_bg)

    p_hi = float(np.percentile(x_norm[::stride, ::stride], 99.2))
    if 1e-6 < p_hi < 0.90 and m < 0.5:
        m_hi = _solve_mtf_m(p_hi, 0.90)
        if m_hi > m:
            m = min(m_hi, 0.5)
    m = float(np.clip(m, 1e-7, 0.5))

    st = np.clip(_apply_mtf_f64(x_norm, m), 0.0, 1.0).astype(np.float32)
    return st, {"stretched": True, "c0": float(c0), "span": span, "m": m, "bg_med": bg_med, "bg_sig": bg_sig}


def _noisex_stf_unstretch(st_plane: np.ndarray, stf_state: dict, orig_ref: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact float64 analytical inverse of `_noisex_stf_stretch`, preserving `<=1e-7` zero borders."""
    if not stf_state.get("stretched", False):
        return np.asarray(st_plane, dtype=np.float32).copy()
    c0 = float(stf_state["c0"])
    span = float(stf_state["span"])
    m = float(stf_state["m"])
    y64 = np.clip(np.asarray(st_plane, dtype=np.float64), 0.0, 1.0)
    lin = np.clip(c0 + span * _invert_mtf_f64(y64, m), 0.0, 1.0).astype(np.float32)
    if orig_ref is not None:
        z_mask = orig_ref <= 1e-7
        if bool(np.any(z_mask)):
            lin = np.where(z_mask, orig_ref, lin)
    return lin


def _noisex_stf_stretch_linked_rgb(
    rgb_chw: np.ndarray,
    target_bg: float = 0.18,
) -> Tuple[np.ndarray, dict]:
    """Color-linked float64 black-point Auto-STF for `(3, H, W)` RGB arrays.

    Uses a single shared `(c0, span, m)` across R, G, and B so neutral gray (`R == G == B`)
    maps strictly to `Cb == Cr == 0` while opening tight-pedestal stacks (`RGB_composed.fit`)
    to full perceptual dynamic range with `< 5e-7` lossless float64 inversion.
    """
    chw = np.asarray(rgb_chw, dtype=np.float32)
    _, h, w = chw.shape
    stride = max(int(np.sqrt((h * w) / 262144.0)), 1)
    lum_sub = (
        0.2126 * chw[0, ::stride, ::stride]
        + 0.7152 * chw[1, ::stride, ::stride]
        + 0.0722 * chw[2, ::stride, ::stride]
    ).ravel()
    raw_med = float(np.median(lum_sub))
    if raw_med >= 0.12:
        return chw.copy(), {"stretched": False, "c0": 0.0, "span": 1.0, "m": 0.5}

    active = lum_sub[lum_sub > 1e-7]
    if active.size < 64:
        active = lum_sub
    bg_med = float(np.median(active))
    bg_sig = max(1.4826 * float(np.median(np.abs(active - bg_med))), 1e-7)

    pos_all = chw > 1e-7
    min_active = float(np.min(chw[pos_all])) if bool(np.any(pos_all)) else float(np.min(chw))
    c0 = max(0.0, min(min_active - 1e-6, bg_med - 4.0 * bg_sig))
    c1 = max(float(np.max(chw)), bg_med + 12.0 * bg_sig, c0 + 1e-5)
    span = float(c1 - c0)
    if span <= 1e-7:
        return chw.copy(), {"stretched": False, "c0": 0.0, "span": 1.0, "m": 0.5}

    x_norm = np.clip((chw.astype(np.float64) - c0) / span, 0.0, 1.0)
    m0 = float((bg_med - c0) / span)
    t_bg = float(np.clip(target_bg, 0.12, 0.25))
    m = 0.5 if m0 >= t_bg else _solve_mtf_m(max(m0, 1e-8), t_bg)

    p_hi = float(np.percentile(x_norm[:, ::stride, ::stride], 99.2))
    if 1e-6 < p_hi < 0.90 and m < 0.5:
        m_hi = _solve_mtf_m(p_hi, 0.90)
        if m_hi > m:
            m = min(m_hi, 0.5)
    m = float(np.clip(m, 1e-7, 0.5))

    out_chw = np.clip(_apply_mtf_f64(x_norm, m), 0.0, 1.0).astype(np.float32)
    return out_chw, {"stretched": True, "c0": float(c0), "span": span, "m": m}


def _noisex_stf_unstretch_linked_rgb(
    rgb_st: np.ndarray,
    stf_state: dict,
    orig_ref: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact float64 analytical inverse of `_noisex_stf_stretch_linked_rgb`."""
    if not stf_state.get("stretched", False):
        return np.asarray(rgb_st, dtype=np.float32).copy()
    c0 = float(stf_state["c0"])
    span = float(stf_state["span"])
    m = float(stf_state["m"])
    y64 = np.clip(np.asarray(rgb_st, dtype=np.float64), 0.0, 1.0)
    lin = np.clip(c0 + span * _invert_mtf_f64(y64, m), 0.0, 1.0).astype(np.float32)
    if orig_ref is not None:
        z_mask = orig_ref <= 1e-7
        if bool(np.any(z_mask)):
            lin = np.where(z_mask, orig_ref, lin)
    return lin


def _estimate_poisson_shot_noise_map_st(
    plane_lin: np.ndarray,
    plane_st: np.ndarray,
    stf_state: dict,
    grid_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Fit empirical Affine-Poisson Shot-Noise Law `sigma_lin^2(I) = sigma_0^2 + alpha * (I - B)_+`
    and propagate analytically through the MTF Jacobian `|d MTF / d I|` into stretched space.

    Captures fast-optics (`f/3.3`) photon shot-noise growth inside emission/reflection nebulae AND
    channel-specific inverse-gain scaling after Siril `Linear Match`.
    """
    sigma_spatial, snr_gate = estimate_local_noise_map(plane_st, grid_size=grid_size)
    if not stf_state.get("stretched", False):
        return sigma_spatial, snr_gate, {"sigma0_lin": 0.0, "shot_alpha": 0.0}

    h, w = plane_lin.shape
    ds = 2 if min(h, w) >= 1024 else 1
    sub = plane_lin[::ds, ::ds].astype(np.float32)
    sub_sm = gaussian_filter(sub, sigma=2.4, mode="reflect")
    # 0.924 calibrates variance of (I - G_{1.2} * I) on white/Lanczos-registered noise
    sub_hp = (sub - gaussian_filter(sub, sigma=1.2, mode="reflect")) / 0.924

    active = sub > 1e-7
    vals = sub_sm[active] if int(np.count_nonzero(active)) >= 256 else sub_sm.ravel()
    bg_b = float(np.percentile(vals, 25.0))
    hp_bg_mad = 1.4826 * float(np.median(np.abs(sub_hp[active]))) if int(np.count_nonzero(active)) >= 256 else 1e-5
    sig0_floor = max(hp_bg_mad, 1e-7)

    # Fit sigma^2(mu) = sigma_0^2 + alpha * max(mu - B, 0) across 7 non-stellar flux quantile bins
    qs = np.percentile(vals, [10.0, 28.0, 46.0, 64.0, 80.0, 92.0, 98.0, 99.4])
    xs_fit = []
    ys_fit = []
    ws_fit = []
    non_star = np.abs(sub - sub_sm) < (4.2 * sig0_floor)
    for k in range(len(qs) - 1):
        m_bin = active & non_star & (sub_sm >= qs[k]) & (sub_sm < qs[k + 1])
        cnt = int(np.count_nonzero(m_bin))
        if cnt >= 128:
            mu_k = float(np.median(sub_sm[m_bin]))
            sig_k = 1.4826 * float(np.median(np.abs(sub_hp[m_bin])))
            xs_fit.append(max(mu_k - bg_b, 0.0))
            ys_fit.append(sig_k * sig_k)
            ws_fit.append(math.sqrt(float(cnt)))

    sig0_sq = sig0_floor * sig0_floor
    shot_alpha = 0.0
    if len(xs_fit) >= 3:
        xa = np.asarray(xs_fit, dtype=np.float64)
        ya = np.asarray(ys_fit, dtype=np.float64)
        wa = np.asarray(ws_fit, dtype=np.float64)
        sig0_sq = float(np.min(ya[:2]))
        num = float(np.sum(wa * xa * np.maximum(ya - sig0_sq, 0.0)))
        den = float(np.sum(wa * xa * xa)) + 1e-18
        shot_alpha = max(0.0, num / den)

    # Evaluate smooth non-stellar local intensity mu_tilde and propagate through analytical MTF Jacobian
    mu_sub = np.minimum(sub, sub_sm)
    sig_lin_sub = np.sqrt(np.maximum(sig0_sq + shot_alpha * np.maximum(mu_sub - bg_b, 0.0), 1e-16))
    c0 = float(stf_state["c0"])
    span = float(stf_state["span"])
    m = float(stf_state["m"])
    xn_sub = np.clip((mu_sub.astype(np.float64) - c0) / max(span, 1e-9), 0.0, 1.0)
    denom_j = np.maximum(np.abs((2.0 * m - 1.0) * xn_sub - m), 1e-5)
    jac_sub = (m * (1.0 - m)) / (max(span, 1e-9) * (denom_j * denom_j))
    sig_shot_sub = np.clip(jac_sub * sig_lin_sub, 0.0, 0.35).astype(np.float32)

    if ds > 1:
        sig_shot_st = _match_hw(
            zoom(sig_shot_sub, (h / float(sig_shot_sub.shape[0]), w / float(sig_shot_sub.shape[1])), order=1),
            h,
            w,
        )
    else:
        sig_shot_st = sig_shot_sub

    sigma_fused = np.clip(
        np.maximum(0.68 * sig_shot_st + 0.32 * sigma_spatial, 0.82 * sigma_spatial),
        0.0,
        1.0,
    ).astype(np.float32)
    return sigma_fused, snr_gate, {"sigma0_lin": float(math.sqrt(sig0_sq)), "shot_alpha": float(shot_alpha)}


def _suppress_rgb_chroma_mottle(
    rgb_chw: np.ndarray,
    chroma_denoise: float,
) -> Tuple[np.ndarray, float, float]:
    """Luminance-invariant Rec.709 Y/Cb/Cr opponent chrominance denoiser for 3-channel RGB FITS.

    Eliminates green/magenta/blue background color blotches AND per-channel Poisson shot-noise
    color speckles (e.g. R-heavy noise after Siril Linear Match) while strictly preserving 100%
    of Rec.709 Luminance `Y` spatial sharpness, SPCC neutral sky balance, and B-V star colors.
    """
    c_str = float(np.clip(chroma_denoise, 0.0, 1.0))
    if rgb_chw.ndim != 3 or rgb_chw.shape[0] != 3 or c_str <= 1e-4:
        return rgb_chw, 0.0, 0.0

    rgb_p, linked_state = _noisex_stf_stretch_linked_rgb(rgb_chw, target_bg=0.18)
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

    # 1. Despeckle isolated >2.2-sigma single-channel RGB shot-noise outliers outside star cores
    cb_med = median_filter(cb, size=3, mode="reflect")
    cr_med = median_filter(cr, size=3, mode="reflect")
    sig_c_floor = np.maximum(np.maximum(sigma_y, chroma_sig_before), 1e-4)
    cb_clean = np.where((np.abs(cb - cb_med) > 2.2 * sig_c_floor) & (star_protect < 0.25), cb_med, cb)
    cr_clean = np.where((np.abs(cr - cr_med) > 2.2 * sig_c_floor) & (star_protect < 0.25), cr_med, cr)

    # 2. 3-Scale opponent chrominance filter (1.6px shot speckles + 4.8px clumps + 11.0px background mottle)
    #    with macro hue-boundary guard so true crimson Ha vs blue reflection boundaries never bleed
    cb_s1 = gaussian_filter(cb_clean, sigma=1.6, mode="reflect")
    cb_s2 = gaussian_filter(cb_clean, sigma=4.8, mode="reflect")
    cb_s3 = gaussian_filter(cb_clean, sigma=11.0, mode="reflect")
    cr_s1 = gaussian_filter(cr_clean, sigma=1.6, mode="reflect")
    cr_s2 = gaussian_filter(cr_clean, sigma=4.8, mode="reflect")
    cr_s3 = gaussian_filter(cr_clean, sigma=11.0, mode="reflect")

    hue_edge = np.hypot(cb_s2 - cb_s3, cr_s2 - cr_s3)
    macro_w = (1.0 - np.clip((hue_edge - 1.2 * sig_c_floor) / np.maximum(3.0 * sig_c_floor, 0.015), 0.0, 1.0)) * (
        1.0 - 0.75 * snr_gate_y
    )
    cb_smooth = (0.35 * cb_s1 + 0.65 * cb_s2) * (1.0 - 0.45 * macro_w) + cb_s3 * (0.45 * macro_w)
    cr_smooth = (0.35 * cr_s1 + 0.65 * cr_s2) * (1.0 - 0.45 * macro_w) + cr_s3 * (0.45 * macro_w)

    # Maintain strong chroma shot-noise cleaning even inside mid-tone emission/reflection nebulae (up to 62% of c_str)
    w_chroma = c_str * (1.0 - 0.42 * snr_gate_y) * (1.0 - star_protect)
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

    rgb_lin_out = _noisex_stf_unstretch_linked_rgb(rgb_p_out, linked_state, orig_ref=rgb_chw)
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
    *,
    field_stats: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """Run Sony IMX492 physics-conditioned Narrowband NoiseXTerminator denoising."""
    if params.adaptive:
        den, _, fmt, info = _run_field(image, params, fits_ctx, progress_cb, cancel_cb, field_stats)
        if progress_cb:
            progress_cb("NoiseX • done", 1.)
        return _restore_image_format(den, *fmt), info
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
    shot_models = []

    # Pre-clean RTS warm pixels & stretch all planes first so 3-ch RGB can share an inverse-variance
    # weighted high-SNR luminance structure gate (preventing noisy R shot-noise spikes in empty sky
    # from self-triggering detail reinjection!)
    planes_clean: list[np.ndarray] = []
    planes_st: list[np.ndarray] = []
    stf_states_nx: list[dict] = []
    sigma_maps_nx: list[np.ndarray] = []
    snr_gates_nx: list[np.ndarray] = []

    for c in range(c_count):
        pl = clean_rts_warm_pixels(chw_f32[c], threshold_sigma=6.5) if params.hot_pixel_rts_clean else chw_f32[c]
        pl_st, st_s = _noisex_stf_stretch(pl, target_bg=0.18)
        sig_m, snr_g, sh_meta = _estimate_poisson_shot_noise_map_st(pl, pl_st, st_s, grid_size=32)
        planes_clean.append(pl)
        planes_st.append(pl_st)
        stf_states_nx.append(st_s)
        sigma_maps_nx.append(sig_m)
        snr_gates_nx.append(snr_g)
        shot_models.append({"channel": ch_filters[c][0], **sh_meta})

    shared_snr_gate: Optional[np.ndarray] = None
    if c_count == 3:
        inv_vars = [1.0 / max(float(np.median(sm)) ** 2, 1e-8) for sm in sigma_maps_nx]
        iv_sum = sum(inv_vars)
        lum_iv = (
            (inv_vars[0] / iv_sum) * planes_st[0]
            + (inv_vars[1] / iv_sum) * planes_st[1]
            + (inv_vars[2] / iv_sum) * planes_st[2]
        ).astype(np.float32)
        _, shared_snr_gate = estimate_local_noise_map(lum_iv, grid_size=32)

    batch_nx = 8 if runner_meta["device"]["device"] == "cuda" else (4 if runner_meta["device"]["device"] in ("mps", "coreml", "dml") else 2)

    for c in range(c_count):
        if cancel_cb is not None and bool(cancel_cb()):
            raise InterruptedError("NoiseX processing cancelled by user.")

        plane = planes_clean[c]
        plane_st = planes_st[c]
        mtf_state = stf_states_nx[c]
        sigma_map = sigma_maps_nx[c]
        snr_gate = (
            (0.72 * shared_snr_gate + 0.28 * snr_gates_nx[c]).astype(np.float32)
            if shared_snr_gate is not None
            else snr_gates_nx[c]
        )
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
                batch_size=batch_nx,
                progress_cb=_ch_prog,
                cancel_cb=cancel_cb,
                stage_label=stage_lbl,
            )[0]

            removed_st = plane_st - denoised_st
            base_st = plane_st - denoise_str * removed_st

            # Frequency-separated Detail reinjection gated by high-SNR structure (zero shot-noise reinjection in dark sky!)
            if detail_str > 1e-4:
                fine_band = denoised_st - gaussian_filter(denoised_st, sigma=1.25, mode="reflect")
                mid_band = gaussian_filter(denoised_st, sigma=1.25, mode="reflect") - gaussian_filter(
                    denoised_st, sigma=2.8, mode="reflect"
                )
                struct_detail = snr_gate * (0.65 * fine_band + 0.35 * mid_band)
                safe_grain = np.clip(removed_st, -1.2 * sigma_map, 1.2 * sigma_map)
                grain_reinject = (0.04 + 0.96 * (snr_gate ** 1.5)) * safe_grain
                final_st = np.clip(
                    base_st + detail_str * (0.58 * struct_detail + 0.38 * denoise_str * grain_reinject),
                    0.0,
                    1.0,
                ).astype(np.float32)
            else:
                final_st = np.clip(base_st, 0.0, 1.0).astype(np.float32)

        sigma_post, _ = estimate_local_noise_map(final_st, grid_size=32)
        sigmas_after.append(float(np.median(sigma_post)))

        out_chw[c] = _noisex_stf_unstretch(final_st, mtf_state, orig_ref=chw_f32[c])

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
        "shot_noise_models": shot_models,
        "fits_context": fits_ctx,
    }
    if "warning" in runner_meta:
        info["warning"] = runner_meta["warning"]
    return restored, info


def _starx_stf_stretch(
    plane: np.ndarray,
    target_bg: float = 0.16,
) -> Tuple[np.ndarray, dict]:
    """Float64 astronomical Auto-STF (shadows black-point `c0` + midtones `m`) for StarXNet.

    Unlike generic `mtf_stretch` (which clamps `m >= 0.034` via a negative pedestal and can
    compress tight-pedestal denoised linear narrowband stacks into a 3% dynamic-range band),
    this anchors `c0` at `bg_median - 3.0 * bg_sigma` in float64—matching Siril AutoStretch /
    StarNet STF contrast while inverting back to linear flux with zero shadow clipping.
    """
    arr = np.asarray(plane, dtype=np.float32)
    h, w = arr.shape
    stride = max(int(np.sqrt((h * w) / 262144.0)), 1)
    sub = arr[::stride, ::stride].ravel()
    raw_med_all = float(np.median(sub))

    # Already non-linear / stretched image: bypass STF
    if raw_med_all >= 0.12:
        return arr.copy(), {"stretched": False, "c0": 0.0, "span": 1.0, "m": 0.5}

    # Exclude 0.0 black registration borders when estimating true sky background pedestal & MAD
    active = sub[sub > 1e-6]
    if active.size < 64:
        active = sub
    bg_med = float(np.median(active))
    bg_mad = float(np.median(np.abs(active - bg_med)))
    bg_sig = max(1.4826 * bg_mad, 1e-7)

    c0 = max(0.0, min(bg_med - 1e-6, bg_med - 3.0 * bg_sig))
    c1 = max(float(np.max(arr)), bg_med + 10.0 * bg_sig, c0 + 1e-5)
    span = float(c1 - c0)
    if span <= 1e-7:
        return arr.copy(), {"stretched": False, "c0": 0.0, "span": 1.0, "m": 0.5}

    x_norm = np.clip((arr.astype(np.float64) - c0) / span, 0.0, 1.0)
    m0 = float((bg_med - c0) / span)
    t_bg = float(np.clip(target_bg, 0.10, 0.25))
    m = 0.5 if m0 >= t_bg else _solve_mtf_m(max(m0, 1e-8), t_bg)

    # Bright-nebula core guard: prevent non-stellar emission regions (P99.3) from saturating
    p_hi = float(np.percentile(x_norm[::stride, ::stride], 99.3))
    if 1e-6 < p_hi < 0.90 and m < 0.5:
        m_hi = _solve_mtf_m(p_hi, 0.90)
        if m_hi > m:
            m = min(m_hi, 0.5)
    m = float(np.clip(m, 1e-7, 0.5))

    st = np.clip(_apply_mtf_f64(x_norm, m), 0.0, 1.0).astype(np.float32)
    return st, {"stretched": True, "c0": float(c0), "span": span, "m": m}


def _starx_stf_unstretch(st_plane: np.ndarray, stf_state: dict) -> np.ndarray:
    """Exact float64 inverse of `_starx_stf_stretch`."""
    if not stf_state.get("stretched", False):
        return np.asarray(st_plane, dtype=np.float32).copy()
    c0 = float(stf_state["c0"])
    span = float(stf_state["span"])
    m = float(stf_state["m"])
    y64 = np.clip(np.asarray(st_plane, dtype=np.float64), 0.0, 1.0)
    lin64 = c0 + span * _invert_mtf_f64(y64, m)
    return np.clip(lin64, 0.0, 1.0).astype(np.float32)


def _starx_inpaint_footprints(
    orig_st: np.ndarray,
    comb_st: np.ndarray,
    sigma_st: np.ndarray,
    giant_mask: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """5-level normalized masked annulus diffusion + matched sky grain inside removed star footprints.

    Eliminates dark central pinholes ("pockmarks") and thin outer donut rims by setting weight
    `W = (1 - M)^2 = 0` inside every removed star core + 3px dilated rim, interpolating a smooth
    C-infinity background surface strictly from surrounding star-free nebula/sky pixels, and
    injecting locally matched sky micro-grain so even 200px giant star footprints blend invisibly.
    """
    ch, cw = orig_st.shape
    star_rem = np.maximum(orig_st - comb_st, 0.0)
    foot_core = star_rem > np.maximum(2.0 * sigma_st, 0.012)
    if not np.any(foot_core) and (giant_mask is None or float(np.max(giant_mask)) < 1e-3):
        return comb_st, np.zeros_like(orig_st, dtype=np.float32)

    foot_dil = binary_dilation(foot_core, iterations=3)
    m_small = np.clip(
        gaussian_filter(foot_dil.astype(np.float32), sigma=1.2, mode="reflect") * 1.35,
        0.0,
        1.0,
    ).astype(np.float32)
    m_tot = np.maximum(m_small, giant_mask).astype(np.float32) if giant_mask is not None else m_small
    w_free = ((1.0 - m_tot) ** 2).astype(np.float32)
    wc = w_free * comb_st

    def _norm_level(step_f: int, sig_f: float) -> Tuple[np.ndarray, np.ndarray]:
        if step_f <= 1 or min(ch, cw) < step_f * 8:
            return (
                gaussian_filter(wc, sigma=sig_f, mode="reflect"),
                gaussian_filter(w_free, sigma=sig_f, mode="reflect"),
            )
        wcs = wc[::step_f, ::step_f]
        ws = w_free[::step_f, ::step_f]
        ns = gaussian_filter(wcs, sigma=sig_f, mode="reflect")
        ds = gaussian_filter(ws, sigma=sig_f, mode="reflect")
        nu = zoom(ns, (ch / float(ns.shape[0]), cw / float(ns.shape[1])), order=1)
        du = zoom(ds, (ch / float(ds.shape[0]), cw / float(ds.shape[1])), order=1)
        return _match_hw(nu, ch, cw), _match_hw(du, ch, cw)

    n1, d1 = _norm_level(1, 4.0)
    n2, d2 = _norm_level(2, 7.0)
    n3, d3 = _norm_level(4, 11.0)
    n4, d4 = _norm_level(8, 15.0)
    n5, d5 = _norm_level(16, 16.0)

    b5 = n5 / np.maximum(d5, 1e-4)
    a4 = np.clip((d4 - 0.04) / 0.22, 0.0, 1.0)
    b4 = a4 * (n4 / np.maximum(d4, 1e-4)) + (1.0 - a4) * b5
    a3 = np.clip((d3 - 0.05) / 0.25, 0.0, 1.0)
    b3 = a3 * (n3 / np.maximum(d3, 1e-4)) + (1.0 - a3) * b4
    a2 = np.clip((d2 - 0.06) / 0.25, 0.0, 1.0)
    b2 = a2 * (n2 / np.maximum(d2, 1e-4)) + (1.0 - a2) * b3
    a1 = np.clip((d1 - 0.08) / 0.30, 0.0, 1.0)
    bg_interp = a1 * (n1 / np.maximum(d1, 1e-4)) + (1.0 - a1) * b2

    # Estimate true sky micro-grain strictly from star-free pixels across wide neighborhoods
    hp_free = (comb_st - gaussian_filter(comb_st, sigma=1.5, mode="reflect")) * w_free
    gv_num, gv_den = _norm_level_pair(hp_free * hp_free, w_free * w_free, ch, cw)
    local_grain_std = np.sqrt(np.maximum(gv_num / np.maximum(gv_den, 1e-3), 0.0))
    free_vals = local_grain_std[w_free > 0.5]
    if free_vals.size > 32:
        med_grain = float(np.median(free_vals))
        local_grain_std = np.maximum(local_grain_std, 0.85 * med_grain)

    rng_g = np.random.default_rng(seed)
    synth_noise = gaussian_filter(
        rng_g.normal(0.0, 1.0, size=(ch, cw)).astype(np.float32),
        sigma=0.45,
        mode="reflect",
    )
    synth_noise = synth_noise / max(float(np.std(synth_noise)), 1e-5) * local_grain_std
    inpainted = np.clip(bg_interp + synth_noise, 0.0, 1.0)

    healed_st = (1.0 - m_tot) * comb_st + m_tot * np.minimum(inpainted, orig_st)
    return np.clip(healed_st, 0.0, 1.0).astype(np.float32), m_tot


def _match_hw(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    """Safely pad or trim +/-1px zoom rounding so array matches `(h, w)`."""
    if arr.shape == (h, w):
        return arr.astype(np.float32, copy=False)
    out = np.empty((h, w), dtype=np.float32)
    ch_h = min(h, arr.shape[0])
    ch_w = min(w, arr.shape[1])
    out[:ch_h, :ch_w] = arr[:ch_h, :ch_w]
    if ch_h < h:
        out[ch_h:, :ch_w] = out[ch_h - 1 : ch_h, :ch_w]
    if ch_w < w:
        out[:, ch_w:] = out[:, ch_w - 1 : ch_w]
    return out


def _norm_level_pair(
    num_arr: np.ndarray,
    den_arr: np.ndarray,
    h: int,
    w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Wide-radius (64px equivalent) strided Gaussian smoother for star-free grain variance."""
    if min(h, w) < 64:
        return (
            gaussian_filter(num_arr, sigma=16.0, mode="reflect"),
            gaussian_filter(den_arr, sigma=16.0, mode="reflect"),
        )
    ns = gaussian_filter(num_arr[::4, ::4], sigma=16.0, mode="reflect")
    ds = gaussian_filter(den_arr[::4, ::4], sigma=16.0, mode="reflect")
    nu = zoom(ns, (h / float(ns.shape[0]), w / float(ns.shape[1])), order=1)
    du = zoom(ds, (h / float(ds.shape[0]), w / float(ds.shape[1])), order=1)
    return _match_hw(nu, h, w), _match_hw(du, h, w)


def _compute_starx_shelf_contrast(plane_st: np.ndarray, sigma_st: np.ndarray) -> np.ndarray:
    """Normalized high-pass local contrast channel `[0, 1]` exposing MTF-compressed stars on bright Ha shelves."""
    hp = plane_st - gaussian_filter(plane_st, sigma=2.5, mode="reflect")
    denom = np.maximum(3.5 * sigma_st, 0.012)
    return (np.clip(hp / denom, -1.0, 1.0) * 0.5 + 0.5).astype(np.float32)


def _compute_anisotropic_filament_guard(
    plane_st: np.ndarray,
    sigma_st: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Structure-tensor coherence guard that ONLY protects elongated non-stellar filaments/arms (never round stars!).

    Round stars (even bloated 14px stars sitting on bright 0.80 Ha emission shelves) have isotropic
    gradients (`lambda_1 ~ lambda_2 => coherence ~ 0`), whereas ionization fronts, Herbig-Haro jets,
    Bok globule rims, and inclined spiral arms have `lambda_1 >> lambda_2 => coherence > 0.65`.
    """
    if sigma_st is None:
        sigma_st, _ = estimate_local_noise_map(plane_st, grid_size=32)
    h, w = plane_st.shape
    work = plane_st[::2, ::2] if min(h, w) >= 1200 else plane_st
    sig_w = sigma_st[::2, ::2] if min(h, w) >= 1200 else sigma_st
    s_scale = 0.5 if min(h, w) >= 1200 else 1.0

    sm = gaussian_filter(work, sigma=1.4 * s_scale + 0.5, mode="reflect")
    gy, gx = np.gradient(sm)
    win_sig = max(2.2 * s_scale, 1.2)
    jxx = gaussian_filter(gx * gx, sigma=win_sig, mode="reflect")
    jyy = gaussian_filter(gy * gy, sigma=win_sig, mode="reflect")
    jxy = gaussian_filter(gx * gy, sigma=win_sig, mode="reflect")

    trace = jxx + jyy + 1e-8
    diff = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    coherence = diff / trace  # 0 = radially symmetric star; 1 = pure 1D ridge/filament

    # Reject any sharp 2px point-source spikes or saturated star cores even near ridges
    local_med = median_filter(work, size=5, mode="reflect")
    point_spike = np.clip((work - local_med - 2.2 * sig_w) / np.maximum(3.0 * sig_w, 0.015), 0.0, 1.0)
    point_veto = maximum_filter(point_spike, size=5)
    non_sat = np.clip((0.96 - maximum_filter(work, size=5)) / 0.08, 0.0, 1.0)
    grad_snr = np.clip((np.sqrt(trace) - 1.5 * sig_w) / np.maximum(3.5 * sig_w, 0.012), 0.0, 1.0)

    guard = (
        np.clip((coherence - 0.62) / 0.25, 0.0, 1.0)
        * grad_snr
        * (1.0 - point_veto)
        * non_sat
    ).astype(np.float32)
    guard = gaussian_filter(guard, sigma=1.2, mode="reflect")
    if work.shape != (h, w):
        guard = _match_hw(
            zoom(guard, (h / float(guard.shape[0]), w / float(guard.shape[1])), order=1),
            h,
            w,
        )
    return np.clip(guard, 0.0, 1.0).astype(np.float32)


def _heal_starx_undershoot_c_inf(
    orig_st: np.ndarray,
    comb_st: np.ndarray,
    sigma_st: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Multi-scale (4px..256px) C-infinity star-free lower-envelope guard + matched sky grain.

    Prevents both central dark pinholes and thin perimeter dark moat rings around removed stars
    or 200-350px giant halos: dilates the star-removal footprint outward by ~12px (`m_zone`) so
    zero dipped rim pixels enter the normalized `w_free` background pyramid `bg_free`, then lifts
    ONLY negative undershoots (`comb_st < bg_free`) back to `bg_free + matched_sky_grain`.
    """
    ch, cw = orig_st.shape
    ds = 2 if min(ch, cw) >= 2048 else 1
    orig_w = orig_st[::ds, ::ds] if ds > 1 else orig_st
    comb_w = comb_st[::ds, ::ds] if ds > 1 else comb_st
    sig_w = sigma_st[::ds, ::ds] if ds > 1 else sigma_st
    wh, ww = orig_w.shape

    star_rem = np.maximum(orig_w - comb_w, 0.0)
    m_seed = np.clip((star_rem - 1.5 * sig_w) / np.maximum(3.0 * sig_w, 0.018), 0.0, 1.0)
    if float(np.max(m_seed)) < 0.02:
        return comb_st

    # Outward C-infinity moat expansion (~12px at 1x) ensures dipped halo rims are 100% excluded from bg_free
    dil_sz = 7 if ds == 2 else 13
    blur_s = 3.0 if ds == 2 else 5.5
    m_zone = np.clip(
        gaussian_filter(maximum_filter(m_seed, size=dil_sz), sigma=blur_s, mode="reflect") * 1.55,
        0.0,
        1.0,
    ).astype(np.float32)

    w_free = ((1.0 - m_zone) ** 2).astype(np.float32)
    wc = w_free * comb_w

    def _norm_lvl(step_f: int, sig_f: float) -> Tuple[np.ndarray, np.ndarray]:
        if step_f <= 1 or min(wh, ww) < step_f * 8:
            return (
                gaussian_filter(wc, sigma=sig_f, mode="reflect"),
                gaussian_filter(w_free, sigma=sig_f, mode="reflect"),
            )
        ns = gaussian_filter(wc[::step_f, ::step_f], sigma=sig_f, mode="reflect")
        ds_a = gaussian_filter(w_free[::step_f, ::step_f], sigma=sig_f, mode="reflect")
        nu = zoom(ns, (wh / float(ns.shape[0]), ww / float(ns.shape[1])), order=1)
        du = zoom(ds_a, (wh / float(ds_a.shape[0]), ww / float(ds_a.shape[1])), order=1)
        return _match_hw(nu, wh, ww), _match_hw(du, wh, ww)

    s0 = 0.5 if ds == 2 else 1.0
    n1, d1 = _norm_lvl(1, max(3.5 * s0, 2.2))
    n2, d2 = _norm_lvl(2, 7.5 * s0 + 1.5)
    n3, d3 = _norm_lvl(4, 11.0 * s0 + 2.5)
    n4, d4 = _norm_lvl(8, 15.0 * s0 + 3.0)
    n5, d5 = _norm_lvl(16, 17.0 * s0 + 3.0)

    b5 = n5 / np.maximum(d5, 1e-4)
    a4 = np.clip((d4 - 0.05) / 0.25, 0.0, 1.0)
    b4 = a4 * (n4 / np.maximum(d4, 1e-4)) + (1.0 - a4) * b5
    a3 = np.clip((d3 - 0.06) / 0.28, 0.0, 1.0)
    b3 = a3 * (n3 / np.maximum(d3, 1e-4)) + (1.0 - a3) * b4
    a2 = np.clip((d2 - 0.08) / 0.30, 0.0, 1.0)
    b2 = a2 * (n2 / np.maximum(d2, 1e-4)) + (1.0 - a2) * b3
    a1 = np.clip((d1 - 0.10) / 0.32, 0.0, 1.0)
    bg_free_w = (a1 * (n1 / np.maximum(d1, 1e-4)) + (1.0 - a1) * b2).astype(np.float32)

    if ds > 1:
        bg_free = _match_hw(zoom(bg_free_w, (ch / float(wh), cw / float(ww)), order=1), ch, cw)
        m_zone_full = _match_hw(zoom(m_zone, (ch / float(wh), cw / float(ww)), order=1), ch, cw)
        w_free_full = ((1.0 - m_zone_full) ** 2).astype(np.float32)
    else:
        bg_free = bg_free_w
        m_zone_full = m_zone
        w_free_full = w_free

    undershoot = bg_free - comb_st
    w_heal = m_zone_full * np.clip((undershoot - 0.20 * sigma_st) / np.maximum(1.15 * sigma_st, 0.006), 0.0, 1.0)
    if float(np.max(w_heal)) < 0.01:
        return comb_st

    # Match surrounding star-free sky micro-grain so healed halo centers & rims have 100% seamless texture
    hp_free = (comb_st - gaussian_filter(comb_st, sigma=1.4, mode="reflect")) * w_free_full
    gv_num, gv_den = _norm_level_pair(hp_free * hp_free, w_free_full * w_free_full, ch, cw)
    grain_std = np.sqrt(np.maximum(gv_num / np.maximum(gv_den, 1e-3), 0.0))
    rng_g = np.random.default_rng(seed)
    synth_g = gaussian_filter(rng_g.normal(0.0, 1.0, size=(ch, cw)).astype(np.float32), sigma=0.45, mode="reflect")
    synth_g = synth_g / max(float(np.std(synth_g)), 1e-5) * grain_std

    target_fill = np.minimum(np.clip(bg_free + synth_g, 0.0, 1.0), orig_st)
    return np.clip((1.0 - w_heal) * comb_st + w_heal * target_fill, 0.0, 1.0).astype(np.float32)


def _strip_rgb_supergiant_aureoles(
    rgb_in_st: np.ndarray,
    rgb_out_st: np.ndarray,
    halo_supp: float,
    seed: int = 42,
) -> np.ndarray:
    """Polychromatic radial supergiant OB-star aureole & core-plateau healer for `(3, H, W)` stretched RGB.

    Targets ONLY true saturated supergiant/beacon stars (`1x` core area `>= 220 px` at `lum > 0.96`,
    e.g. Alnitak, Alnilam, Sigma Ori), leaving reflection nebulae (`NGC 2023`, `IC 435`, `M78`, whose
    central illuminating stars have core area `< 110 px`) 100% untouched.
    """
    if halo_supp <= 1e-3 or rgb_in_st.ndim != 3 or rgb_in_st.shape[0] != 3:
        return rgb_out_st

    from scipy.ndimage import gaussian_filter1d, label as _nd_label

    _, h, w = rgb_in_st.shape
    lum_in = (0.2126 * rgb_in_st[0] + 0.7152 * rgb_in_st[1] + 0.0722 * rgb_in_st[2]).astype(np.float32)
    sat_mask = lum_in > 0.96
    if not bool(np.any(sat_mask)):
        return rgb_out_st

    lbl, n_comp = _nd_label(sat_mask)
    if n_comp == 0:
        return rgb_out_st

    sizes = np.bincount(lbl.ravel())
    beacons: list[Tuple[float, float, float]] = []
    for cid in range(1, n_comp + 1):
        area = int(sizes[cid])
        if 220 <= area <= 20000:
            ys, xs = np.where(lbl == cid)
            sy = int(ys.max() - ys.min() + 1)
            sx = int(xs.max() - xs.min() + 1)
            if max(sy, sx) / max(min(sy, sx), 1) <= 1.90:
                r_core = math.sqrt(float(area) / math.pi)
                beacons.append((float(np.mean(ys)), float(np.mean(xs)), r_core))

    if not beacons:
        return rgb_out_st

    out = rgb_out_st.copy()
    rng = np.random.default_rng(seed)

    for cy, cx, r_core in beacons:
        # Wide 2D capture radius encompasses BOTH the saturated core and off-center (+/-60px) filter ghost disks!
        r_halo = float(np.clip(11.8 * r_core, 195.0, 390.0))
        pad_w = int(min(max(r_halo + 90.0, 260.0), 490.0))

        y0 = max(0, int(round(cy)) - pad_w)
        y1 = min(h, int(round(cy)) + pad_w)
        x0 = max(0, int(round(cx)) - pad_w)
        x1 = min(w, int(round(cx)) + pad_w)
        ph, pw = y1 - y0, x1 - x0
        if ph < 64 or pw < 64:
            continue

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        rr = np.hypot(yy - float(cy), xx - float(cx))

        p_in = rgb_in_st[:, y0:y1, x0:x1]
        p_out = out[:, y0:y1, x0:x1].copy()

        # Exclude the entire 2D supergiant + eccentric-ghost zone and secondary stars when fitting bg_patch
        sec_rem = np.max(np.maximum(p_in - p_out, 0.0), axis=0)
        m_halo_ex = np.clip((r_halo * 1.04 - rr) / max(0.22 * r_halo, 24.0), 0.0, 1.0)
        m_sec_ex = np.clip((sec_rem - 0.04) / 0.08, 0.0, 1.0)
        w_free = ((1.0 - np.maximum(m_halo_ex, m_sec_ex)) ** 2).astype(np.float32)

        # 4-level normalized harmonic pyramid across the full >600px supergiant footprint
        d_u = np.maximum(gaussian_filter(w_free, sigma=135.0, mode="reflect"), 1e-4)
        d_c = np.maximum(gaussian_filter(w_free, sigma=72.0, mode="reflect"), 1e-4)
        d_m = np.maximum(gaussian_filter(w_free, sigma=36.0, mode="reflect"), 1e-4)
        d_f = np.maximum(gaussian_filter(w_free, sigma=18.0, mode="reflect"), 1e-4)
        a_c = np.clip((d_c - 0.04) / 0.22, 0.0, 1.0)
        a_m = np.clip((d_m - 0.06) / 0.25, 0.0, 1.0)
        a_f = np.clip((d_f - 0.08) / 0.30, 0.0, 1.0)

        bg_patch = np.empty_like(p_out)
        grain_stds = []
        for c in range(3):
            wc = w_free * p_out[c]
            b_u = gaussian_filter(wc, sigma=135.0, mode="reflect") / d_u
            b_c = a_c * (gaussian_filter(wc, sigma=72.0, mode="reflect") / d_c) + (1.0 - a_c) * b_u
            b_m = a_m * (gaussian_filter(wc, sigma=36.0, mode="reflect") / d_m) + (1.0 - a_m) * b_c
            bg_patch[c] = a_f * (gaussian_filter(wc, sigma=18.0, mode="reflect") / d_f) + (1.0 - a_f) * b_m

            hp_c = p_out[c] - gaussian_filter(p_out[c], sigma=1.4, mode="reflect")
            free_hp = hp_c[w_free > 0.55]
            g_std = 1.4826 * float(np.median(np.abs(free_hp))) if free_hp.size > 64 else 0.003
            grain_stds.append(g_std)

        shared_n = gaussian_filter(rng.normal(0.0, 1.0, (ph, pw)).astype(np.float32), sigma=0.48, mode="reflect")
        shared_n /= max(float(np.std(shared_n)), 1e-5)

        # Full 2D inner zone heals off-center crescents & eccentric ghost rims completely;
        # wide 140px outer cosine feather damps blue/white scattering wings while protecting red/gold nebulae!
        w_inner_raw = (
            float(halo_supp)
            * 0.5
            * (1.0 + np.cos(math.pi * np.clip((rr - 0.58 * r_halo) / max(0.38 * r_halo, 1.0), 0.0, 1.0)))
        ).astype(np.float32)
        w_outer = (
            float(halo_supp)
            * 0.5
            * (1.0 + np.cos(math.pi * np.clip((rr - 0.52 * r_halo) / max(0.48 * r_halo, 1.0), 0.0, 1.0)))
        ).astype(np.float32)

        # Protect warm crimson/gold emission filaments (R >> B, e.g. Flame NGC 2024 & Horsehead IC 434) in outer zone
        rb_excess = gaussian_filter(p_out[0] - p_out[2], sigma=4.0, mode="reflect")
        bg_rb = bg_patch[0] - bg_patch[2]
        blue_white_halo_gate = np.clip(1.0 - np.clip((rb_excess - bg_rb - 0.025) / 0.065, 0.0, 0.85), 0.15, 1.0)
        outer_mask = np.clip((rr - 0.42 * r_halo) / max(0.18 * r_halo, 1.0), 0.0, 1.0)
        w_inner = w_inner_raw * ((1.0 - outer_mask) + outer_mask * blue_white_halo_gate)
        w_outer_eff = w_outer * blue_white_halo_gate

        for c in range(3):
            sm_c = gaussian_filter(p_out[c], sigma=4.5, mode="reflect")
            pos_wing = np.maximum(sm_c - bg_patch[c], 0.0)
            dehalo_c = np.maximum(p_out[c] - w_outer_eff * pos_wing, bg_patch[c] - 1.5 * grain_stds[c])

            indep_n = gaussian_filter(rng.normal(0.0, 1.0, (ph, pw)).astype(np.float32), sigma=0.45, mode="reflect")
            indep_n /= max(float(np.std(indep_n)), 1e-5)
            grain_c = (0.78 * shared_n + 0.22 * indep_n) * grain_stds[c]
            core_fill = np.minimum(np.clip(bg_patch[c] + grain_c, 0.0, 1.0), p_in[c])

            out[c, y0:y1, x0:x1] = np.minimum(
                np.clip((1.0 - w_inner) * dehalo_c + w_inner * core_fill, 0.0, 1.0),
                p_in[c],
            ).astype(np.float32)

    return out


def _channel_starx_stf_target(ch_name: str) -> float:
    """Optimal per-channel Auto-STF background target balancing bright-shelf dynamic range & sky floor."""
    up = str(ch_name or "").upper()
    if up == "SII":
        return 0.16  # Tight low-photon pedestal protection
    if up in ("HA", "R"):
        return 0.18  # Crisp contrast on bright Ha PDR emission curtains + dark dust silhouettes
    if up in ("OIII", "B"):
        return 0.18  # Exposes faint outer dielectric & Rayleigh scattering aureoles
    if up in ("G", "L"):
        return 0.18  # Dense Milky Way faint star separation
    return 0.18


def _run_starx_classic(
    image: np.ndarray,
    params: StarXParams = StarXParams(),
    fits_ctx: Optional[FITSContext] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Run StarNetV2-grade Full-Context 6-Channel (`R, G, B, Ha, OIII, SII`) StarXTerminator.

    Eliminates both bright-shelf residual star blobs ("measles") and circular halo punch-outs
    ("cookie-cutter craters") via:
      1. End-to-end `512x512` full-context neural star+halo decomposition (`StarXNetV2`, 4-ch conditioned
         on `[stretched_img, macro_bg_64px, local_shelf_contrast, channel_code]`) with 2D Hann blending.
      2. Frequency-decoupled coarse halo envelope subtraction for `>200px` eccentric dielectric filter
         ghost disks & saturated star aureoles (100% preserving `<3.5px` sky grain & Ha micro-filaments,
         with zero binary threshold masks!).
      3. Anisotropic structure-tensor filament guard (`coherence > 0.62`) that never mistakes round stars
         on bright emission curtains for HII knots.
    """
    t0 = time.perf_counter()
    chw_f32, is_2d, orig_dtype, was_hwc = _prepare_image_chw(image)
    c_count, h, w = chw_f32.shape

    if fits_ctx is None:
        fits_ctx = analyze_fits_context(chw_f32[0] if is_2d else chw_f32)

    models_dir = get_models_dir()
    has_v2 = (models_dir / "starx_nb_v2.pt").is_file() or (models_dir / "starx_nb_v2.onnx").is_file()
    if has_v2:
        infer_fn, runner_meta = _get_neural_runner(
            model_key="starx_v2",
            stem_name="starx_nb_v2",
            use_gpu=params.use_gpu,
            fallback_fn=_analytical_starx_batch,
        )
        use_v2_inputs = bool(runner_meta.get("weights_loaded", False))
    else:
        infer_fn, runner_meta = _get_neural_runner(
            model_key="starx",
            stem_name="starx_nb_v1",
            use_gpu=params.use_gpu,
            fallback_fn=_analytical_starx_batch,
        )
        use_v2_inputs = False

    raw_override = str(getattr(params, "filter_override", "Auto") or "Auto").strip()
    ctx_band = str(getattr(fits_ctx, "channel_band", fits_ctx.filter_name) or fits_ctx.filter_name)
    base_filt = fits_ctx.filter_name if raw_override.lower() in ("auto", "universal") else raw_override
    ch_filters = _channel_filter_codes(base_filt, channels=c_count, channel_band=ctx_band)

    tile_sz = max(128, int(params.tile_size))
    overlap = 160 if (params.large_overlap and tile_sz >= 512) else (128 if params.large_overlap else 64)
    hii_prot = float(np.clip(params.protect_hii_knots, 0.0, 1.0))
    halo_supp = float(np.clip(getattr(params, "halo_suppression", 0.85), 0.0, 1.0))
    batch_sz = 8 if runner_meta["device"]["device"] == "cuda" else (4 if runner_meta["device"]["device"] in ("mps", "coreml", "dml") else 2)

    starless_chw = np.empty_like(chw_f32, dtype=np.float32)
    is_rgb_composite = c_count == 3 and [cf[0] for cf in ch_filters] == ["R", "G", "B"]
    has_rgb_v2 = is_rgb_composite and (
        (models_dir / "starx_rgb_v2.pt").is_file() or (models_dir / "starx_rgb_v2.onnx").is_file()
    )

    if has_rgb_v2:
        # Polychromatic 3-Channel RGB StarX Engine: joint (R, G, B) reflection-nebula-preserving
        # neural star removal + 192px 2D Hann overlap-add tiling + supergiant OB aureole stripper!
        rgb_infer_fn, runner_meta = _get_neural_runner(
            model_key="starx_rgb",
            stem_name="starx_rgb_v2",
            use_gpu=params.use_gpu,
            fallback_fn=_analytical_starx_batch,
        )
        rgb_st, linked_stf = _noisex_stf_stretch_linked_rgb(chw_f32, target_bg=0.17)
        rgb_batch = 8 if runner_meta["device"]["device"] == "cuda" else (4 if runner_meta["device"]["device"] in ("mps", "coreml", "dml") else 2)

        def _rgb_prog(msg: str, frac: float) -> None:
            if progress_cb is not None:
                progress_cb(msg, 0.88 * frac)

        rgb_pred_st = tiled_inference(
            planes_chw=rgb_st,
            infer_fn=rgb_infer_fn,
            tile_size=512,
            overlap=192 if params.large_overlap else 128,
            batch_size=rgb_batch,
            progress_cb=_rgb_prog,
            cancel_cb=cancel_cb,
            stage_label="StarX Polychromatic RGB",
        )
        rgb_pred_st = np.minimum(np.clip(rgb_pred_st, 0.0, 1.0), rgb_st).astype(np.float32)

        if halo_supp > 1e-3:
            if progress_cb is not None:
                progress_cb("StarX RGB Supergiant Aureole Clean", 0.92)
            rgb_pred_st = _strip_rgb_supergiant_aureoles(rgb_st, rgb_pred_st, halo_supp=halo_supp, seed=42)

        # Gentle anisotropic filament guard if requested
        if hii_prot > 1e-4:
            lum_st = (0.2126 * rgb_st[0] + 0.7152 * rgb_st[1] + 0.0722 * rgb_st[2]).astype(np.float32)
            fil_g = _compute_anisotropic_filament_guard(lum_st)
            for c in range(3):
                s_rem = np.maximum(rgb_st[c] - rgb_pred_st[c], 0.0) * (1.0 - 0.40 * hii_prot * fil_g)
                rgb_pred_st[c] = np.clip(rgb_st[c] - s_rem, 0.0, 1.0).astype(np.float32)

        unstretched_rgb = _noisex_stf_unstretch_linked_rgb(rgb_pred_st, linked_stf, orig_ref=chw_f32)
        for c in range(3):
            sig_c, _ = estimate_local_noise_map(rgb_st[c], grid_size=32)
            cw = np.clip((rgb_st[c] - rgb_pred_st[c]) / np.maximum(0.85 * sig_c, 1e-4), 0.0, 1.0).astype(np.float32)
            bl = (1.0 - cw) * chw_f32[c] + cw * unstretched_rgb[c]
            bl = np.minimum(np.clip(bl, 0.0, 1.0), chw_f32[c])
            zb = chw_f32[c] <= 1e-7
            if bool(np.any(zb)):
                bl = np.where(zb, chw_f32[c], bl)
            starless_chw[c] = bl
        model_ver_used = "starx_rgb_v2"
    else:
        stretched_inputs: list[np.ndarray] = []
        stretched_outputs: list[np.ndarray] = []
        stf_states: list[dict] = []

        for c in range(c_count):
            if cancel_cb is not None and bool(cancel_cb()):
                raise InterruptedError("StarX processing cancelled by user.")

            orig_c = chw_f32[c]
            ch_name, ch_code = ch_filters[c]
            t_bg = _channel_starx_stf_target(ch_name)
            plane_st, stf_state = _starx_stf_stretch(orig_c, target_bg=t_bg)
            sigma_st, _ = estimate_local_noise_map(plane_st, grid_size=32)

            def _ch_prog(msg: str, frac: float) -> None:
                if progress_cb is not None:
                    overall = (c + 0.88 * frac) / float(c_count)
                    progress_cb(msg, overall)

            def _eval_starx_plane(
                s_arr: np.ndarray,
                sig_arr: np.ndarray,
                tsz: int,
                ovl: int,
                prog_fn: Optional[Callable[[str, float], None]] = None,
                lbl: str = "StarX Star Removal",
            ) -> np.ndarray:
                mb = _compute_macro_lowpass_64px(s_arr)
                if use_v2_inputs:
                    sc = _compute_starx_shelf_contrast(s_arr, sig_arr)
                    fc = np.full(s_arr.shape, float(ch_code), dtype=np.float32)
                    inp = np.stack([s_arr, mb, sc, fc], axis=0)
                else:
                    inp = np.stack([s_arr, mb], axis=0)
                res = tiled_inference(
                    planes_chw=inp,
                    infer_fn=infer_fn,
                    tile_size=tsz,
                    overlap=ovl,
                    batch_size=batch_sz,
                    progress_cb=prog_fn,
                    cancel_cb=cancel_cb,
                    stage_label=lbl,
                )[0]
                return np.clip(res, 0.0, 1.0).astype(np.float32)

            # 1. Primary full-resolution 512x512 Hann-blended pass (zero tile-boundary seams!)
            stage_lbl = f"StarX {ch_name} ({c + 1}/{c_count})" if c_count > 1 else f"StarX ({ch_name})"
            pred_1x = _eval_starx_plane(plane_st, sigma_st, tile_sz, overlap, prog_fn=_ch_prog, lbl=stage_lbl)
            comb_st = pred_1x

            # 2. Gentle ultra-wide (>180px) eccentric dielectric filter ghost plateau damper around true point beacons
            if params.large_overlap and halo_supp > 1e-3 and min(h, w) >= 768:
                from scipy.ndimage import label as _nd_label

                sat_sub = plane_st[::2, ::2]
                bg_sub = grey_opening(sat_sub, size=(21, 21))
                cand_cores = (sat_sub > 0.90) & ((sat_sub - bg_sub) > 0.25)
                beacon_mask_sub = np.zeros_like(cand_cores, dtype=np.float32)
                if np.any(cand_cores):
                    lbl_b, n_b = _nd_label(cand_cores)
                    for bid in range(1, n_b + 1):
                        comp = lbl_b == bid
                        area_b = int(np.count_nonzero(comp))
                        if 2 <= area_b <= 260:
                            ys_b, xs_b = np.where(comp)
                            sy_b = int(ys_b.max() - ys_b.min() + 1)
                            sx_b = int(xs_b.max() - xs_b.min() + 1)
                            if max(sy_b, sx_b) / max(min(sy_b, sx_b), 1) <= 1.75:
                                beacon_mask_sub[comp] = 1.0

                if float(np.max(beacon_mask_sub)) > 0.5:
                    comb_sub = comb_st[::2, ::2]
                    ghost_zone_sub = np.clip(gaussian_filter(beacon_mask_sub, sigma=48.0, mode="reflect") * 65.0, 0.0, 1.0)
                    w_out = ((1.0 - ghost_zone_sub) ** 2).astype(np.float32)
                    sky_num = gaussian_filter(w_out * comb_sub, sigma=64.0, mode="reflect")
                    sky_den = np.maximum(gaussian_filter(w_out, sigma=64.0, mode="reflect"), 1e-4)
                    sky_ref_sub = sky_num / sky_den

                    smooth_sub = gaussian_filter(comb_sub, sigma=4.0, mode="reflect")
                    gy_s, gx_s = np.gradient(smooth_sub)
                    struct_veto = np.clip((np.hypot(gx_s, gy_s) - 0.0045) / 0.008, 0.0, 1.0)
                    struct_veto = gaussian_filter(struct_veto, sigma=6.0, mode="reflect")
                    plateau_exc_sub = np.maximum(smooth_sub - sky_ref_sub, 0.0)
                    damp_sub = (0.85 * halo_supp) * ghost_zone_sub * (1.0 - 0.85 * struct_veto) * np.clip(plateau_exc_sub, 0.0, 0.22)
                    damp_full = _match_hw(
                        zoom(damp_sub, (h / float(damp_sub.shape[0]), w / float(damp_sub.shape[1])), order=1),
                        h,
                        w,
                    )
                    comb_st = np.clip(comb_st - damp_full, 0.0, 1.0).astype(np.float32)

            # 3. Anisotropic filament/spiral-arm structure guard
            if hii_prot > 1e-4:
                fil_guard = _compute_anisotropic_filament_guard(plane_st, sigma_st)
                star_rem = np.maximum(plane_st - comb_st, 0.0) * (1.0 - 0.55 * hii_prot * fil_guard)
                comb_st = np.clip(plane_st - star_rem, 0.0, 1.0).astype(np.float32)

            # 4. Multi-scale (4px..256px) C-infinity lower-envelope healer
            comb_st = _heal_starx_undershoot_c_inf(plane_st, comb_st, sigma_st, seed=42 + c)
            comb_st = np.minimum(comb_st, plane_st)

            stretched_inputs.append(plane_st)
            stretched_outputs.append(comb_st)
            stf_states.append(stf_state)

            if progress_cb is not None:
                progress_cb(f"StarX {ch_name} Complete", (c + 0.96) / float(c_count))

        # 5. Polychromatic RGB bloated-Blue wing coherence fallback
        if is_rgb_composite:
            rem_g = np.maximum(stretched_inputs[1] - stretched_outputs[1], 0.0)
            bright_locus = gaussian_filter(np.clip((rem_g - 0.06) / 0.16, 0.0, 1.0), sigma=4.5, mode="reflect")
            if float(np.max(bright_locus)) > 0.05:
                bg_b = gaussian_filter(stretched_outputs[2], sigma=12.0, mode="reflect")
                bg_g = gaussian_filter(stretched_outputs[1], sigma=12.0, mode="reflect")
                expected_b = stretched_outputs[1] + (bg_b - bg_g)
                b_wing_excess = np.maximum(stretched_outputs[2] - expected_b, 0.0)
                stretched_outputs[2] = np.clip(
                    stretched_outputs[2] - 0.65 * bright_locus * b_wing_excess,
                    0.0,
                    1.0,
                ).astype(np.float32)

        # 6. Exact float64 inverse STF back to linear space
        for c in range(c_count):
            orig_c = chw_f32[c]
            plane_st = stretched_inputs[c]
            comb_st = stretched_outputs[c]
            stf_state = stf_states[c]
            sigma_st, _ = estimate_local_noise_map(plane_st, grid_size=32)

            unstretched_c = _starx_stf_unstretch(comb_st, stf_state)
            change_w = np.clip((plane_st - comb_st) / np.maximum(0.85 * sigma_st, 1e-4), 0.0, 1.0).astype(np.float32)
            blended_lin = (1.0 - change_w) * orig_c + change_w * unstretched_c
            blended_lin = np.minimum(np.clip(blended_lin, 0.0, 1.0), orig_c)
            zero_border = orig_c <= 1e-7
            if np.any(zero_border):
                blended_lin = np.where(zero_border, orig_c, blended_lin)
            starless_chw[c] = blended_lin
        model_ver_used = "starx_v2" if use_v2_inputs else "starx_v1"

    if progress_cb is not None:
        progress_cb("StarX Complete", 1.0)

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
        "model_version": model_ver_used,
        "elapsed_s": elapsed,
        "backend": runner_meta["backend"],
        "weights_loaded": runner_meta["weights_loaded"],
        "weights_path": runner_meta["weights_path"],
        "device": runner_meta["device"],
        "channel_filters": ch_filters,
        "overlap": overlap,
        "generate_stars": bool(params.generate_stars),
        "unscreen_stars": bool(params.unscreen_stars),
        "protect_hii_knots": hii_prot,
        "halo_suppression": halo_supp,
        "fits_context": fits_ctx,
    }
    if "warning" in runner_meta:
        info["warning"] = runner_meta["warning"]
    return starless_out, stars_out, info


def _run_field(image, sp, fits_ctx, progress_cb, cancel_cb, field_stats):
    from .field_joint import measure_field, separate

    start = time.perf_counter()

    def check():
        if cancel_cb and cancel_cb():
            raise RuntimeError("Processing cancelled")

    def report(msg, frac):
        check()
        if progress_cb:
            progress_cb(msg, frac)

    report("FieldNet • measuring background", .01)
    # Some floating FITS integrations are in ADU. Restore those same units
    # for all products, including the exported star layer and ROI previews.
    image = np.asarray(image)
    scale = 1.
    if image.dtype.kind == "f" and image.max() > 1.5:
        scale = max(65535., float(image.max()))
    raw, *fmt = _prepare_image_chw(image if scale == 1. else image/scale)
    fmt.append(scale)
    if len(raw) not in (1, 3) or not np.isfinite(raw).all():
        raise ValueError("FieldNet expects finite mono or RGB data")
    if fits_ctx is None:
        fits_ctx = analyze_fits_context(raw[0] if fmt[0] else raw)
    band = str(sp.filter_override or "Auto").strip()
    force_nb = band.lower() == "narrowband"
    if force_nb or band.lower() in ("auto", "universal"):
        band = fits_ctx.filter_name
    stats = (measure_field(image) if field_stats is None else field_stats)/scale
    is_noise = isinstance(sp, NoiseXParams)
    nb = (is_noise and sp.narrowband_model and len(raw) == 1
          and (force_nb or normalize_filter_name(band) in ("Ha", "SII", "OIII")))
    model = "narrowband" if nb else "field_joint"
    infer, meta = _get_neural_runner(model, model, sp.use_gpu, _analytical_noisex_batch)
    if not meta["weights_loaded"]:
        raise RuntimeError(f"FieldNet requires the bundled {model} weights and PyTorch or ONNX Runtime.")
    if nb:
        report("NoiseX • NarrowbandNet", .01)
    if is_noise and sp.hot_pixel_rts_clean and sp.denoise > 0:
        for c in range(len(raw)):
            # The RTS detector partitions eight arrays of neighbours. Bound
            # its memory and cancellation latency on multi-megapixel FITS.
            src = raw[c].copy()
            for y in range(0, len(src), 512):
                report(f"FieldNet • RTS {c+1}/{len(raw)}", .01+.09*(c+y/len(src))/len(raw))
                y0 = max(0, y-64)
                clean = clean_rts_warm_pixels(src[y0:y+576], threshold_sigma=6.5)
                raw[c, y:y+512] = clean[y-y0:y-y0+512]
    if is_noise:
        from .field_denoise import denoise, context_pad
        overlap = context_pad(sp, nb)
        den = denoise(raw, stats, sp, infer, report, check, narrowband=nb)
        stars, count = None, 0
    else:
        den = raw
        stars, count = separate(raw, stats, sp, infer, report, check)
        overlap = 128 if sp.large_overlap else 80
    _release_mps_cache()
    report("FieldNet • ready", .98)
    info = dict(meta, tool="NoiseXTerminator" if is_noise else "StarXTerminator",
                model_version="NarrowbandNet" if nb else "FieldNet",
                fits_context=fits_ctx, channel_filters=_channel_filter_codes(band, len(raw)),
                sigma_before=stats[:, 1].tolist(), shot_slopes=stats[:, 2].tolist(),
                halo_profiles=count, overlap=overlap,
                elapsed_s=time.perf_counter()-start)
    return den, stars, fmt, info


def run_starx(
    image: np.ndarray,
    params: StarXParams = StarXParams(),
    fits_ctx: Optional[FITSContext] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    *,
    cache_preview: bool = False,
    field_stats: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Output the selected image and, optionally, the uncontracted star layer."""
    from .field_joint import compose, contraction

    if params.adaptive and not params.unscreen_stars:
        den, stars, fmt, info = _run_field(image, params, fits_ctx, progress_cb, cancel_cb, field_stats)
        sky = den-stars
    else:
        need = params.generate_stars or params.recombine or cache_preview
        legacy, layer, info = _run_starx_classic(
            image, replace(params, generate_stars=need), fits_ctx, progress_cb, cancel_cb)
        if not params.recombine and not cache_preview:
            return legacy, layer, info
        sky, *fmt = _prepare_image_chw(legacy)
        stars = _prepare_image_chw(layer)[0]
    result = sky
    if params.recombine or cache_preview:
        factor = contraction(stars)
        if cache_preview:
            info["preview_layers"] = (sky, stars, factor, fmt)
        if params.recombine:
            result = compose(sky, stars, factor, params.shrink_strength, params.unscreen_stars)
    info.update(generate_stars=params.generate_stars, unscreen_stars=params.unscreen_stars,
                recombine=params.recombine, shrink_strength=params.shrink_strength)
    if progress_cb:
        progress_cb("StarX • done", 1.)
    layer = _restore_image_format(stars, *fmt) if params.generate_stars else None
    return _restore_image_format(result, *fmt), layer, info
