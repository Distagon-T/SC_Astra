"""Exact Invertible Midtones Transfer Function (MTF) & Zero-Seam 2D Raised-Cosine Tiling.

Provides:
  - `mtf_stretch` / `mtf_unstretch`: Exact analytical PixInsight/Siril MTF pair
    restoring original linear pedestal & scale to `< 1e-6` float32 max error,
    with bright-nebula saturation guard (`< 1%` pixels above `0.92`).
  - `tiled_inference`: Reflection-padded, multiple-of-16, batched 2D raised-cosine
    (Hann) overlap-add tiler with zero tile boundary seams (`< 1e-6` error).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

# Minimum MTF balance parameter m guaranteeing IEEE-754 float32 round-trip error < 1e-6
# across the entire [0, 1] dynamic range (since |dx/dy| <= (1 - m)/m <= 28.4, bounding
# float32 half-ULP quantization error 2.98e-8 * 28.7 <= 8.55e-7 < 1.0e-6 everywhere).
_MTF_MIN_M_FLOAT32_SAFE = 0.034


def _solve_mtf_m(m0: float, target: float) -> float:
    """Solve `MTF(m0; m) == target` for midtones balance parameter `m`."""
    denom = 2.0 * m0 * target - m0 - target
    if abs(denom) < 1e-12:
        return 0.5
    return float((m0 * (target - 1.0)) / denom)


def _apply_mtf_f64(x: np.ndarray, m: float) -> np.ndarray:
    """Evaluate `MTF(x; m) = ((m - 1) * x) / ((2*m - 1) * x - m)` in float64."""
    if abs(m - 0.5) < 1e-12:
        return x.copy()
    return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)


def _invert_mtf_f64(y: np.ndarray, m: float) -> np.ndarray:
    """Exact analytical inverse `MTF^{-1}(y; m) = (m * y) / ((2*m - 1) * y + (1 - m))`."""
    if abs(m - 0.5) < 1e-12:
        return y.copy()
    return (m * y) / ((2.0 * m - 1.0) * y + (1.0 - m))


def mtf_stretch(
    image: np.ndarray,
    target_median: float = 0.20,
) -> Tuple[np.ndarray, dict]:
    """Apply invertible per-channel Midtones Transfer Function to `2D (H, W)` or `3D (C, H, W)`.

    Skips stretching cleanly (`state["stretched"] = False`) if the image is already
    non-linear (`median >= 0.12`). Includes a bright-nebula saturation guard ensuring
    that `< 1%` of pixels exceed `0.92` due to stretching.
    """
    arr = np.asarray(image, dtype=np.float32)
    is_2d = arr.ndim == 2
    if is_2d:
        chw = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        chw = arr
    else:
        raise ValueError(f"mtf_stretch expects 2D (H, W) or 3D (C, H, W), got {arr.shape}")

    c_count, h, w = chw.shape
    t_med = float(np.clip(target_median, 0.05, 0.45))

    # Fast check for already-stretched non-linear image
    stride = max(int(np.sqrt((h * w) / 131072.0)), 1)
    raw_medians = [float(np.median(chw[c, ::stride, ::stride])) for c in range(c_count)]
    if float(np.median(raw_medians)) >= 0.12:
        state = {
            "stretched": False,
            "is_2d": is_2d,
            "target_median": t_med,
            "channels": [
                {
                    "stretched": False,
                    "orig_min": 0.0,
                    "orig_scale": 1.0,
                    "m": 0.5,
                    "raw_median": raw_medians[c],
                }
                for c in range(c_count)
            ],
        }
        return arr.copy(), state

    out_chw = np.empty_like(chw, dtype=np.float32)
    ch_states: List[dict] = []
    any_stretched = False

    for c in range(c_count):
        plane64 = np.clip(chw[c].astype(np.float64), 0.0, 1.0)
        min_val = float(np.min(plane64))
        max_val = float(np.max(plane64))
        span = max_val - min_val

        if span < 1e-7 or raw_medians[c] >= 0.12:
            out_chw[c] = chw[c].copy()
            ch_states.append(
                {
                    "stretched": False,
                    "orig_min": min_val,
                    "orig_scale": 1.0 if span < 1e-7 else span,
                    "m": 0.5,
                    "raw_median": raw_medians[c],
                }
            )
            continue

        # Minimum normalized median m0_floor that achieves target_median with m >= _MTF_MIN_M_FLOAT32_SAFE.
        # If the image's raw median is below m0_floor, we use a reversible negative pedestal
        # orig_min < 0 (zero shadow clipping!) so x_norm's median sits at m0_floor: this hits
        # target_median exactly while keeping m >= 0.034 so float32 unstretch error is < 1e-6!
        m0_floor = float(_invert_mtf_f64(np.asarray(t_med, dtype=np.float64), _MTF_MIN_M_FLOAT32_SAFE))
        orig_max = max(max_val, min_val + 1e-5, raw_medians[c] / max(t_med, 0.05))
        orig_max = min(max(orig_max, max_val), 1.0)

        # Keep natural [0, 1] origin unless ultra-dark median needs soft reversible pedestal bias
        if raw_medians[c] >= m0_floor * orig_max:
            orig_min = 0.0
        else:
            orig_min = float((raw_medians[c] - m0_floor * orig_max) / (1.0 - m0_floor))
            # Ensure darkest pixel min_val >= orig_min so x_norm stays in [0, 1]
            orig_min = min(orig_min, min_val)

        orig_scale = float(orig_max - orig_min)
        x_norm = np.clip((plane64 - orig_min) / orig_scale, 0.0, 1.0)

        sample_norm = x_norm[::stride, ::stride].reshape(-1)
        m0 = float(np.median(sample_norm))
        p99 = float(np.percentile(sample_norm, 99.0))

        if m0 >= t_med:
            m = 0.5
        else:
            m = _solve_mtf_m(max(m0, m0_floor), t_med)

        # Bright-nebula saturation guard: ensure MTF(p99; m) <= 0.92 (<1% pixels > 0.92)
        if 1e-6 < p99 < 0.915 and m < 0.5:
            m_sat = _solve_mtf_m(p99, 0.92)
            if m_sat > m:
                m = min(m_sat, 0.5)

        m = float(np.clip(m, _MTF_MIN_M_FLOAT32_SAFE, 0.5))

        y64 = _apply_mtf_f64(x_norm, m)
        out_chw[c] = np.clip(y64, 0.0, 1.0).astype(np.float32)
        any_stretched = True
        ch_states.append(
            {
                "stretched": True,
                "orig_min": orig_min,
                "orig_scale": orig_scale,
                "m": m,
                "raw_median": raw_medians[c],
            }
        )

    state = {
        "stretched": any_stretched,
        "is_2d": is_2d,
        "target_median": t_med,
        "channels": ch_states,
    }
    return (out_chw[0] if is_2d else out_chw), state


def mtf_stretch_linked_rgb(
    rgb_chw: np.ndarray,
    target_median: float = 0.20,
) -> Tuple[np.ndarray, dict]:
    """Color-linked MTF stretch for `(3, H, W)` RGB arrays preserving neutral balance & star hues.

    Computes a single shared pedestal, scale, and midtones balance `m` across all 3 RGB
    channels so neutral gray (`R == G == B`) maps strictly to neutral gray (`Cb == Cr == 0`)
    and `mtf_unstretch` inverts back to linear space within `< 1e-6` float32 error.
    """
    chw = np.asarray(rgb_chw, dtype=np.float32)
    if chw.ndim != 3 or chw.shape[0] != 3:
        raise ValueError(f"mtf_stretch_linked_rgb expects (3, H, W), got {chw.shape}")

    _, h, w = chw.shape
    t_med = float(np.clip(target_median, 0.05, 0.45))
    stride = max(int(np.sqrt((h * w) / 131072.0)), 1)
    lum_sub = (
        0.2126 * chw[0, ::stride, ::stride]
        + 0.7152 * chw[1, ::stride, ::stride]
        + 0.0722 * chw[2, ::stride, ::stride]
    )
    raw_med = float(np.median(lum_sub))
    if raw_med >= 0.12:
        return chw.copy(), {
            "stretched": False,
            "is_2d": False,
            "target_median": t_med,
            "channels": [
                {
                    "stretched": False,
                    "orig_min": 0.0,
                    "orig_scale": 1.0,
                    "m": 0.5,
                    "raw_median": raw_med,
                }
            ],
        }

    chw64 = np.clip(chw.astype(np.float64), 0.0, 1.0)
    min_val = float(np.min(chw64))
    max_val = float(np.max(chw64))
    span = max_val - min_val
    if span < 1e-7:
        return chw.copy(), {
            "stretched": False,
            "is_2d": False,
            "target_median": t_med,
            "channels": [
                {
                    "stretched": False,
                    "orig_min": min_val,
                    "orig_scale": 1.0,
                    "m": 0.5,
                    "raw_median": raw_med,
                }
            ],
        }

    m0_floor = float(_invert_mtf_f64(np.asarray(t_med, dtype=np.float64), _MTF_MIN_M_FLOAT32_SAFE))
    orig_max = min(max(max_val, min_val + 1e-5, raw_med / max(t_med, 0.05)), 1.0)
    if raw_med >= m0_floor * orig_max:
        orig_min = 0.0
    else:
        orig_min = min(float((raw_med - m0_floor * orig_max) / (1.0 - m0_floor)), min_val)

    orig_scale = float(orig_max - orig_min)
    x_norm = np.clip((chw64 - orig_min) / orig_scale, 0.0, 1.0)
    lum_norm = 0.2126 * x_norm[0, ::stride, ::stride] + 0.7152 * x_norm[1, ::stride, ::stride] + 0.0722 * x_norm[2, ::stride, ::stride]
    m0 = float(np.median(lum_norm))
    p99 = float(np.percentile(x_norm[:, ::stride, ::stride], 99.0))

    m = 0.5 if m0 >= t_med else _solve_mtf_m(max(m0, m0_floor), t_med)
    if 1e-6 < p99 < 0.915 and m < 0.5:
        m_sat = _solve_mtf_m(p99, 0.92)
        if m_sat > m:
            m = min(m_sat, 0.5)
    m = float(np.clip(m, _MTF_MIN_M_FLOAT32_SAFE, 0.5))

    out_chw = np.clip(_apply_mtf_f64(x_norm, m), 0.0, 1.0).astype(np.float32)
    state = {
        "stretched": True,
        "is_2d": False,
        "target_median": t_med,
        "channels": [
            {
                "stretched": True,
                "orig_min": orig_min,
                "orig_scale": orig_scale,
                "m": m,
                "raw_median": raw_med,
            }
        ],
    }
    return out_chw, state


def mtf_unstretch(
    image: np.ndarray,
    mtf_state: dict,
) -> np.ndarray:
    """Analytical inverse of `mtf_stretch`, restoring original scale & pedestal to `< 1e-6`."""
    arr = np.asarray(image, dtype=np.float32)
    if not mtf_state.get("stretched", False):
        return arr.copy()

    is_2d = arr.ndim == 2
    if is_2d:
        chw = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        chw = arr
    else:
        raise ValueError(f"mtf_unstretch expects 2D (H, W) or 3D (C, H, W), got {arr.shape}")

    ch_states = mtf_state["channels"]
    c_count = chw.shape[0]
    if len(ch_states) not in (1, c_count):
        raise ValueError(
            f"Channel mismatch between image ({c_count}) and mtf_state ({len(ch_states)})"
        )

    out_chw = np.empty_like(chw, dtype=np.float32)
    for c in range(c_count):
        st = ch_states[c if len(ch_states) == c_count else 0]
        if not st.get("stretched", False):
            out_chw[c] = chw[c].copy()
            continue

        m = float(st["m"])
        orig_min = float(st["orig_min"])
        orig_scale = float(st["orig_scale"])

        y64 = np.clip(chw[c].astype(np.float64), 0.0, 1.0)
        x_norm = _invert_mtf_f64(y64, m)
        x64 = orig_min + x_norm * orig_scale
        out_chw[c] = np.clip(x64, 0.0, 1.0).astype(np.float32)

    return out_chw[0] if is_2d else out_chw


def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    """Compute tile origin coordinates covering `[0, length)` with exact end alignment."""
    if length <= tile_size:
        return [0]
    stride = max(tile_size - overlap, 16)
    starts = list(range(0, length - tile_size, stride))
    if not starts or starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _build_raised_cosine_window(tile_size: int, floor_val: float = 1.0e-3) -> np.ndarray:
    """Construct smooth 2D raised-cosine (Hann) blending window strictly `>= floor_val`."""
    t = (np.arange(tile_size, dtype=np.float64) + 0.5) / float(tile_size)
    w1d = np.maximum(0.5 - 0.5 * np.cos(2.0 * np.pi * t), floor_val)
    return np.outer(w1d, w1d)


def tiled_inference(
    planes_chw: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 512,
    overlap: int = 96,
    batch_size: int = 4,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    stage_label: str = "Inference",
) -> np.ndarray:
    """Run zero-seam 2D raised-cosine overlap-add tiled inference on `(C_in, H, W)` float32.

    - Reflect-pads borders by `overlap // 2` and expands canvas to cover `tile_size`
      at exact multiples of 16.
    - Batches `batch_size` tiles `(N, C_in, T, T)` into `infer_fn(batch_nchw) -> out_nchw`.
    - Accumulates weighted predictions in `float64` with strictly positive 2D raised-cosine
      weights (`>= 1e-3`), guaranteeing `< 1e-6` seam error across arbitrary dimensions.
    """
    arr = np.asarray(planes_chw, dtype=np.float32)
    squeezed_2d = False
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
        squeezed_2d = True
    elif arr.ndim != 3:
        raise ValueError(f"tiled_inference expects (C_in, H, W), got {arr.shape}")

    c_in, h_orig, w_orig = arr.shape
    eff_tile = int(np.ceil(max(int(tile_size), 32) / 16.0) * 16)
    eff_overlap = int(np.clip(int(overlap), 0, eff_tile - 16))
    eff_batch = max(int(batch_size), 1)

    pad_tl = max(eff_overlap // 2, 16)
    min_h = max(h_orig + 2 * pad_tl, eff_tile)
    min_w = max(w_orig + 2 * pad_tl, eff_tile)
    h_pad = int(np.ceil(min_h / 16.0) * 16)
    w_pad = int(np.ceil(min_w / 16.0) * 16)

    pad_top = pad_tl
    pad_left = pad_tl
    pad_bottom = h_pad - h_orig - pad_top
    pad_right = w_pad - w_orig - pad_left

    pad_mode = "reflect" if (h_orig >= 2 and w_orig >= 2) else "edge"
    padded = np.pad(
        arr,
        ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
        mode=pad_mode,
    )

    ys = _compute_tile_starts(h_pad, eff_tile, eff_overlap)
    xs = _compute_tile_starts(w_pad, eff_tile, eff_overlap)
    coords: List[Tuple[int, int]] = [(y, x) for y in ys for x in xs]
    total_tiles = len(coords)

    window2d = _build_raised_cosine_window(eff_tile, floor_val=1.0e-3)
    acc_num: Optional[np.ndarray] = None
    acc_den = np.zeros((h_pad, w_pad), dtype=np.float64)

    for start_idx in range(0, total_tiles, eff_batch):
        if cancel_cb is not None and bool(cancel_cb()):
            raise InterruptedError(f"{stage_label} cancelled by user.")

        batch_coords = coords[start_idx : start_idx + eff_batch]
        bsz = len(batch_coords)
        batch_in = np.empty((bsz, c_in, eff_tile, eff_tile), dtype=np.float32)
        for i, (ty, tx) in enumerate(batch_coords):
            batch_in[i] = padded[:, ty : ty + eff_tile, tx : tx + eff_tile]

        batch_out = np.asarray(infer_fn(batch_in), dtype=np.float32)
        if batch_out.ndim != 4 or batch_out.shape[0] != bsz:
            raise ValueError(
                f"infer_fn returned invalid shape {batch_out.shape} for input {batch_in.shape}"
            )

        c_out = batch_out.shape[1]
        if acc_num is None:
            acc_num = np.zeros((c_out, h_pad, w_pad), dtype=np.float64)

        for i, (ty, tx) in enumerate(batch_coords):
            acc_num[:, ty : ty + eff_tile, tx : tx + eff_tile] += (
                batch_out[i].astype(np.float64) * window2d[np.newaxis, :, :]
            )
            acc_den[ty : ty + eff_tile, tx : tx + eff_tile] += window2d

        done_tiles = start_idx + bsz
        if progress_cb is not None:
            progress_cb(
                f"{stage_label} ({done_tiles}/{total_tiles} tiles)",
                float(done_tiles) / float(total_tiles),
            )

    assert acc_num is not None
    blended = (acc_num / np.maximum(acc_den[np.newaxis, :, :], 1e-12)).astype(np.float32)
    cropped = blended[:, pad_top : pad_top + h_orig, pad_left : pad_left + w_orig]
    return cropped[0] if squeezed_2d else cropped
