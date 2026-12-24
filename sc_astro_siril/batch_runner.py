# -*- coding: utf-8 -*-
"""
SC Astro Suffix-Routed & Universal Batch FITS Processing Engine
===============================================================
Processes folders or file lists of `.fit / .fits / .fts` astronomical images:
  - By default prioritizes **Universal Balanced (`通用均衡默认`)** generality.
  - When `route_by_suffix=True` (Batch Suffix Routing), inspects ONLY trailing channel
    suffixes (`*_Ha`, `*_OIII`, `*_SII`, `*_L`, `*_R`, `*_G`, `*_B`, `*_RGB`, `*_SHO`, `*_HOO`)
    to apply channel-tailored deconvolution/denoising parameters, falling back cleanly
    to `Universal` whenever a file has no explicit channel suffix.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .processors import (
    BlurXParams,
    NoiseXParams,
    StarXParams,
    run_blurx,
    run_noisex,
    run_starx,
    plan_field_stages, recompose_image,
)
from .sensor_physics import (
    analyze_fits_context,
    match_channel_by_filename_suffix,
    parse_custom_suffix_map,
)

BATCH_CHANNEL_CHOICES: Tuple[str, ...] = (
    "Universal",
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
)

BATCH_CHANNEL_LABELS: Dict[str, str] = {
    "Universal": "通用均衡默认 (Universal Balanced)",
    "Ha": "Ha 656nm (强尘埃锐化 0.32/-0.05/0.90)",
    "OIII": "OIII 501nm (缩星消光晕 0.45/-0.35/0.65)",
    "SII": "SII 672nm (弱信噪保护 0.20/0.00/0.55)",
    "L": "L 明度宽带 (高分辨细节 0.25/0.00/0.75)",
    "R": "R 红通道 (稳视宁均衡 0.20/0.00/0.65)",
    "G": "G 绿通道 (消色差基准 0.20/0.00/0.60)",
    "B": "B 蓝通道 (收星消蓝边 0.28/-0.10/0.45)",
    "RGB": "RGB 宽带合成 (三通对齐保星色 0.20/-0.05/0.62)",
    "SHO": "SHO 窄带合成 (均衡精修 0.25/0.00/0.75)",
    "HOO": "HOO 双窄带合成 (消晕精修 0.28/-0.12/0.72)",
}


def channel_profile_params(
    channel_key: str,
    use_gpu: bool = True,
    tile_size: int = 512,
) -> Tuple[BlurXParams, StarXParams, NoiseXParams]:
    """Return `(BlurXParams, StarXParams, NoiseXParams)` for a canonical batch channel key."""
    ch = channel_key if channel_key in BATCH_CHANNEL_LABELS else "Universal"

    bxt_lut: Dict[str, Tuple[float, float, float]] = {
        "Universal": (0.22, 0.00, 0.65),
        "Ha": (0.32, -0.05, 0.90),
        "OIII": (0.45, -0.35, 0.65),
        "SII": (0.20, 0.00, 0.55),
        "L": (0.25, 0.00, 0.75),
        "R": (0.20, 0.00, 0.65),
        "G": (0.20, 0.00, 0.60),
        "B": (0.28, -0.10, 0.45),
        "RGB": (0.20, -0.05, 0.62),
        "SHO": (0.25, 0.00, 0.75),
        "HOO": (0.28, -0.12, 0.72),
    }
    ss, ah, sn = bxt_lut[ch]
    bxt = BlurXParams(
        correct_only=False,
        sharpen_stars=ss,
        adjust_halos=ah,
        auto_psf=True,
        sharpen_nonstellar=sn,
        dark_ringing_guard=True,
        rgb_align_psf=True,
        tile_size=tile_size,
        use_gpu=use_gpu,
    )

    sxt_lut: Dict[str, Tuple[float, float, str]] = {
        "Universal": (0.85, 0.22, "Auto"),
        "Ha": (0.90, 0.12, "Ha"),
        "OIII": (1.00, 0.28, "OIII"),
        "SII": (0.82, 0.20, "SII"),
        "L": (0.86, 0.28, "L"),
        "R": (0.80, 0.34, "R"),
        "G": (0.74, 0.22, "G"),
        "B": (0.95, 0.24, "B"),
        "RGB": (0.88, 0.30, "RGB"),
        "SHO": (0.90, 0.24, "SHO"),
        "HOO": (0.92, 0.25, "HOO"),
    }
    s_halo, hii_prot, s_fov = sxt_lut.get(ch, (0.85, 0.22, "Auto"))
    sxt = StarXParams(
        adaptive=True,
        generate_stars=True,
        unscreen_stars=False,
        large_overlap=True,
        protect_hii_knots=hii_prot,
        halo_suppression=s_halo,
        filter_override=s_fov,
        tile_size=tile_size,
        use_gpu=use_gpu,
    )

    if ch in ("OIII", "SII"):
        den, det, chr_d, fov = 0.90, 0.26, 0.00, ch
    elif ch == "Ha":
        den, det, chr_d, fov = 0.86, 0.22, 0.00, "Ha"
    elif ch in ("SHO", "HOO"):
        den, det, chr_d, fov = 0.84, 0.20, 0.35, ch
    elif ch == "L":
        den, det, chr_d, fov = 0.76, 0.32, 0.00, "L"
    elif ch in ("R", "G"):
        den, det, chr_d, fov = 0.84, 0.24, 0.00, ch
    elif ch == "B":
        den, det, chr_d, fov = 0.90, 0.20, 0.00, "B"
    elif ch == "RGB":
        den, det, chr_d, fov = 0.80, 0.28, 0.85, "RGB"
    else:
        den, det, chr_d, fov = 0.82, 0.24, 0.68, "Auto"

    nxt = NoiseXParams(
        adaptive=True,
        denoise=den,
        detail=det,
        chroma_denoise=chr_d,
        filter_override=fov,
        hot_pixel_rts_clean=True,
        tile_size=tile_size,
        use_gpu=use_gpu,
    )
    return bxt, sxt, nxt


@dataclass
class BatchJobItem:
    input_path: Path
    output_path: Path
    stars_output_path: Optional[Path]
    matched_suffix: str
    channel_key: str
    stages: Tuple[str, ...]
    bxt_params: BlurXParams
    sxt_params: StarXParams
    nxt_params: NoiseXParams


def discover_batch_fits_files(
    inputs: Sequence[str | Path],
    extensions: Sequence[str] = (".fit", ".fits", ".fts"),
    recursive: bool = False,
) -> List[Path]:
    """Discover FITS files from directories, globs, or explicit file paths (skipping `stars_*`)."""
    exts = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions)
    found: List[Path] = []
    seen = set()

    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            candidates = sorted([f for f in it if f.is_file() and f.name.lower().endswith(exts)])
        elif "*" in str(raw) or "?" in str(raw):
            parent = p.parent if str(p.parent) != "" else Path(".")
            candidates = sorted([f for f in parent.glob(p.name) if f.is_file() and f.name.lower().endswith(exts)])
        elif p.is_file():
            candidates = [p]
        else:
            candidates = []

        for c in candidates:
            if c.name.lower().startswith("stars_"):
                continue
            rp = c.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def build_batch_plan(
    files: Sequence[Path],
    output_dir: Path,
    stages: Sequence[str] = ("bxt", "nxt"),
    route_by_suffix: bool = True,
    custom_suffix_spec: Optional[str] = None,
    uniform_bxt: Optional[BlurXParams] = None,
    uniform_sxt: Optional[StarXParams] = None,
    uniform_nxt: Optional[NoiseXParams] = None,
    out_suffix: str = "",
    use_gpu: bool = True,
) -> List[BatchJobItem]:
    """Build an inspectable list of `BatchJobItem` plans before execution."""
    output_dir = Path(output_dir).resolve()
    custom_map = parse_custom_suffix_map(custom_suffix_spec)
    clean_stages = tuple(s.lower().strip() for s in stages if s.lower().strip() in ("bxt", "sxt", "nxt"))
    if not clean_stages:
        clean_stages = ("bxt",)

    jobs: List[BatchJobItem] = []
    for fp in files:
        if route_by_suffix:
            ch_key, matched_suf = match_channel_by_filename_suffix(str(fp), custom_suffix_map=custom_map)
            bxt_p, sxt_p, nxt_p = channel_profile_params(ch_key, use_gpu=use_gpu)
            if uniform_sxt is not None:
                sxt_p = replace(sxt_p, recombine=uniform_sxt.recombine,
                                shrink_strength=uniform_sxt.shrink_strength,
                                generate_stars=uniform_sxt.generate_stars)
        else:
            ch_key, matched_suf = "Universal", "统一参数"
            d_bxt, d_sxt, d_nxt = channel_profile_params("Universal", use_gpu=use_gpu)
            bxt_p = replace(uniform_bxt, use_gpu=use_gpu) if uniform_bxt is not None else d_bxt
            sxt_p = replace(uniform_sxt, use_gpu=use_gpu) if uniform_sxt is not None else d_sxt
            nxt_p = replace(uniform_nxt, use_gpu=use_gpu) if uniform_nxt is not None else d_nxt

        same_dir = fp.parent.resolve() == output_dir
        eff_suffix = out_suffix if out_suffix else ("_sc" if same_dir else "")
        out_name = f"{fp.stem}{eff_suffix}{fp.suffix}"
        out_path = output_dir / out_name
        stars_path = (output_dir / f"stars_{fp.stem}{fp.suffix}") if ("sxt" in clean_stages and sxt_p.generate_stars) else None

        jobs.append(
            BatchJobItem(
                input_path=fp,
                output_path=out_path,
                stars_output_path=stars_path,
                matched_suffix=matched_suf,
                channel_key=ch_key,
                stages=clean_stages,
                bxt_params=bxt_p,
                sxt_params=sxt_p,
                nxt_params=nxt_p,
            )
        )
    return jobs


def _load_fits_preserve_layout(filepath: Path) -> Tuple[np.ndarray, Any, bool]:
    from astropy.io import fits

    with fits.open(str(filepath), memmap=False) as hdul:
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
    return pixels, header, transposed_hwc


def _save_fits_preserve_layout(
    filepath: Path,
    pixels: np.ndarray,
    header: Any,
    transposed_hwc: bool,
    history_note: str,
) -> None:
    from astropy.io import fits

    filepath.parent.mkdir(parents=True, exist_ok=True)
    out = np.transpose(pixels, (1, 2, 0)) if (transposed_hwc and pixels.ndim == 3) else pixels
    hdr = header.copy() if header is not None else fits.Header()
    if history_note:
        try:
            hdr.add_history(history_note)
        except Exception:
            pass
    fits.writeto(str(filepath), np.ascontiguousarray(out), header=hdr, overwrite=True)


def execute_batch_jobs(
    jobs: Sequence[BatchJobItem],
    progress_cb: Optional[Callable[[int, int, str, float], None]] = None,
    file_done_cb: Optional[Callable[[int, BatchJobItem, np.ndarray, np.ndarray, float], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """
    Execute planned `BatchJobItem` queue sequentially on GPU/CPU.
    `progress_cb(job_idx, total_jobs, message, overall_fraction)`
    `file_done_cb(job_idx, job, before_pixels, after_pixels, elapsed_sec)`
    """
    total = len(jobs)
    results: List[Dict[str, Any]] = []
    if total == 0:
        return results

    for j_idx, job in enumerate(jobs):
        if cancel_cb is not None and bool(cancel_cb()):
            break

        t_file = time.perf_counter()
        pixels_in, header, transposed_hwc = _load_fits_preserve_layout(job.input_path)
        ctx = analyze_fits_context(pixels_in, header_dict=dict(header))

        cur = pixels_in.copy()
        plan, sp = plan_field_stages(job.stages, job.sxt_params)
        n_st = max(1, len(plan))

        for s_idx, st in enumerate(plan):
            if cancel_cb is not None and bool(cancel_cb()):
                break

            def _st_prog(msg: str, frac: float) -> None:
                if progress_cb is not None:
                    file_frac = (s_idx + float(np.clip(frac, 0.0, 1.0))) / float(n_st)
                    overall = (j_idx + file_frac) / float(total)
                    progress_cb(
                        j_idx,
                        total,
                        f"[{j_idx + 1}/{total} {job.input_path.name} • {job.channel_key}] {msg}",
                        overall,
                    )

            if st == "bxt":
                cur, _ = run_blurx(cur, params=job.bxt_params, fits_ctx=ctx, progress_cb=_st_prog, cancel_cb=cancel_cb)
            elif st == "sxt":
                cur, stars_layer, _ = run_starx(
                    cur,
                    params=sp,
                    fits_ctx=ctx,
                    progress_cb=_st_prog,
                    cancel_cb=cancel_cb,
                )
                if job.stars_output_path is not None and stars_layer is not None:
                    _save_fits_preserve_layout(
                        job.stars_output_path,
                        stars_layer,
                        header,
                        transposed_hwc,
                        history_note=f"SC Astro v4 StarX stars ({job.channel_key})",
                    )
            elif st == "compose":
                cur, _ = recompose_image(cur, stars_layer, job.sxt_params)
            elif st == "nxt":
                cur, _ = run_noisex(cur, params=job.nxt_params, fits_ctx=ctx, progress_cb=_st_prog, cancel_cb=cancel_cb)

        if cancel_cb is not None and bool(cancel_cb()):
            break

        stages_str = "+".join(s.upper() for s in job.stages)
        _save_fits_preserve_layout(
            job.output_path,
            cur,
            header,
            transposed_hwc,
            history_note=(f"SC Astro Batch [{stages_str}] channel={job.channel_key}"
                          f" recompose={'sxt' in plan and job.sxt_params.recombine} shrink={sp.shrink_strength}"),
        )
        dt = time.perf_counter() - t_file
        results.append(
            {
                "input": str(job.input_path),
                "output": str(job.output_path),
                "stars_output": str(job.stars_output_path) if job.stars_output_path else None,
                "channel": job.channel_key,
                "matched_suffix": job.matched_suffix,
                "stages": list(job.stages),
                "elapsed_s": round(dt, 3),
            }
        )
        if file_done_cb is not None:
            file_done_cb(j_idx, job, pixels_in, cur, dt)

    return results
