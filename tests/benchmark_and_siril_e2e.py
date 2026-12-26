"""
End-to-End Quantitative Astronomical Benchmark & Real Siril 1.4.6 CLI Integration Test
for the SC Astro Narrowband Suite (ZWO ASI294MM Pro Ha / OIII / SII / SHO).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"

ROOT = Path(r"E:\myAstraAddon")
for p in (str(ROOT), str(ROOT / ".py312_packages")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from astropy.io import fits

from sc_astro_siril.mtf_tiling import mtf_stretch
from sc_astro_siril.processors import (
    BlurXParams,
    NoiseXParams,
    StarXParams,
    get_device_info,
    run_blurx,
    run_noisex,
    run_starx,
)
from sc_astro_siril.psf_estimator import estimate_psf_field
from sc_astro_siril.sensor_physics import analyze_fits_context


def psnr_stretched(img: np.ndarray, ref: np.ndarray) -> float:
    """Compute PSNR in MTF-stretched visual space (using reference MTF stretch state) so linear dynamic range is fairly evaluated."""
    ref_s, state = mtf_stretch(ref.astype(np.float32), target_median=0.20)
    # Apply identical stretch parameters to img
    from sc_astro_siril.mtf_tiling import mtf_stretch as _ms
    # Direct MTF with ref's m parameter if available, else independent MTF
    img_f = np.clip(img.astype(np.float32), 0.0, 1.0)
    if state.get("stretched", False) and "channels" in state:
        ch_states = state["channels"]
        if img_f.ndim == 2:
            st = ch_states[0]
            x = np.clip((img_f - st["orig_min"]) / max(st["orig_scale"], 1e-8), 0.0, 1.0)
            m = st["m"]
            den = (2.0 * m - 1.0) * x - m
            img_s = np.where(np.abs(den) > 1e-10, ((m - 1.0) * x) / den, x)
        else:
            img_s = np.empty_like(img_f)
            for c, st in enumerate(ch_states):
                x = np.clip((img_f[c] - st["orig_min"]) / max(st["orig_scale"], 1e-8), 0.0, 1.0)
                m = st["m"]
                den = (2.0 * m - 1.0) * x - m
                img_s[c] = np.where(np.abs(den) > 1.0e-10, ((m - 1.0) * x) / den, x)
    else:
        img_s, _ = _ms(img_f, target_median=0.20)
    mse = float(np.mean((np.clip(img_s, 0.0, 1.0) - np.clip(ref_s, 0.0, 1.0)) ** 2))
    return 60.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def robust_bg_sigma(arr: np.ndarray) -> float:
    from scipy.ndimage import uniform_filter
    x = arr[0] if arr.ndim == 3 else arr
    hp = x.astype(np.float32) - uniform_filter(x.astype(np.float32), size=5)
    med = float(np.median(hp))
    return float(1.4826 * np.median(np.abs(hp - med)))


def save_preview_png(gray_or_rgb: np.ndarray, out_png: Path) -> None:
    """Save a crisp 8-bit PNG without requiring matplotlib/PIL by writing standard uncompressed/zlib PNG."""
    import struct
    import zlib

    arr = gray_or_rgb.astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = u8.shape

    raw_rows = b"".join(b"\x00" + u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + chunk(b"IEND", b"")
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(png)


def run_benchmarks() -> dict:
    sample_dir = ROOT / "datasets" / "sample_fits"
    preview_dir = ROOT / "models" / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    dev_info = get_device_info(use_gpu=True)
    print(f"Running benchmarks on device: {dev_info}")
    results = {"device": dev_info, "tests": {}}

    # 1. BlurXTerminator Benchmark on SII (corner coma/elongation) & Ha
    sii_path = sample_dir / "ASI294MM_SII_M16_linear.fit"
    if sii_path.exists():
        with fits.open(sii_path) as hdul:
            img = hdul[0].data.astype(np.float32)
            hdr = dict(hdul[0].header)
        ctx = analyze_fits_context(img, header_dict=hdr)
        psf_before = estimate_psf_field(img)

        t0 = time.time()
        bxt_corr, info_corr = run_blurx(
            img, BlurXParams(correct_only=True, use_gpu=True), fits_ctx=ctx
        )
        psf_corr = estimate_psf_field(bxt_corr)

        bxt_full, info_full = run_blurx(
            img, BlurXParams(correct_only=False, sharpen_stars=0.35, sharpen_nonstellar=0.80, adjust_halos=-0.20, use_gpu=True),
            fits_ctx=ctx,
        )
        dt = time.time() - t0
        psf_after = estimate_psf_field(bxt_full)

        flux_ratio = float(np.mean(bxt_full) / max(float(np.mean(img)), 1e-8))
        results["tests"]["BlurXTerminator_SII"] = {
            "detected_filter": ctx.filter_name,
            "detected_camera": ctx.camera,
            "fwhm_before_px": round(psf_before.median_fwhm, 3),
            "ellipticity_before": round(psf_before.median_ellipticity, 3),
            "ellipticity_correct_only": round(psf_corr.median_ellipticity, 3),
            "fwhm_after_deconv_px": round(psf_after.median_fwhm, 3),
            "ellipticity_after_deconv": round(psf_after.median_ellipticity, 3),
            "flux_conservation_ratio": round(flux_ratio, 4),
            "elapsed_sec": round(dt, 3),
        }
        # Save side-by-side zoomed crop preview PNG
        s_bef, _ = mtf_stretch(img, 0.20)
        s_aft, _ = mtf_stretch(bxt_full, 0.20)
        crop = slice(128, 512), slice(128, 512)
        panel = np.concatenate([s_bef[crop], np.ones((384, 4), np.float32), s_aft[crop]], axis=1)
        save_preview_png(panel, preview_dir / "blurx_before_after_sii.png")

    # 2. NoiseXTerminator Benchmark on OIII (low-SNR faint outer shell + registration noise)
    oiii_path = sample_dir / "ASI294MM_OIII_NGC6888_linear.fit"
    oiii_gt_path = sample_dir / "ASI294MM_OIII_NGC6888_gt_clean.fit"
    if oiii_path.exists():
        with fits.open(oiii_path) as hdul:
            img = hdul[0].data.astype(np.float32)
            hdr = dict(hdul[0].header)
        ctx = analyze_fits_context(img, header_dict=hdr)
        s_bef, _ = mtf_stretch(img, 0.20)
        sigma_bef = robust_bg_sigma(s_bef)

        t0 = time.time()
        nxt_out, info_nxt = run_noisex(
            img, NoiseXParams(denoise=0.90, detail=0.15, hot_pixel_rts_clean=True, use_gpu=True), fits_ctx=ctx
        )
        dt = time.time() - t0
        s_aft, _ = mtf_stretch(nxt_out, 0.20)
        sigma_aft = robust_bg_sigma(s_aft)

        entry = {
            "detected_filter": ctx.filter_name,
            "qe_imx492": round(ctx.qe, 3),
            "stretched_bg_noise_before": round(sigma_bef, 5),
            "stretched_bg_noise_after": round(sigma_aft, 5),
            "noise_reduction_factor": round(sigma_bef / max(sigma_aft, 1e-7), 2),
            "elapsed_sec": round(dt, 3),
        }
        if oiii_gt_path.exists():
            gt = fits.getdata(oiii_gt_path).astype(np.float32)
            entry["psnr_before_db"] = round(psnr_stretched(img, gt), 2)
            entry["psnr_after_db"] = round(psnr_stretched(nxt_out, gt), 2)
        results["tests"]["NoiseXTerminator_OIII"] = entry

        crop = slice(256, 640), slice(256, 640)
        panel = np.concatenate([s_bef[crop], np.ones((384, 4), np.float32), s_aft[crop]], axis=1)
        save_preview_png(panel, preview_dir / "noisex_before_after_oiii.png")

    # 3. StarXTerminator Benchmark on Ha (dense Milky Way stars + HII knots!)
    ha_path = sample_dir / "ASI294MM_Ha_IC1805_linear.fit"
    ha_starless_gt = sample_dir / "ASI294MM_Ha_IC1805_gt_starless.fit"
    if ha_path.exists():
        with fits.open(ha_path) as hdul:
            img = hdul[0].data.astype(np.float32)
            hdr = dict(hdul[0].header)
        ctx = analyze_fits_context(img, header_dict=hdr)

        t0 = time.time()
        starless, stars, info_sxt = run_starx(
            img, StarXParams(generate_stars=True, unscreen_stars=False, large_overlap=True, use_gpu=True), fits_ctx=ctx
        )
        dt = time.time() - t0
        recomb_err = float(np.max(np.abs(np.clip(starless + stars, 0.0, 1.0) - np.clip(img, 0.0, 1.0))))

        entry = {
            "detected_filter": ctx.filter_name,
            "max_linear_recombination_error": round(recomb_err, 6),
            "elapsed_sec": round(dt, 3),
        }
        if ha_starless_gt.exists():
            gt_sl = fits.getdata(ha_starless_gt).astype(np.float32)
            entry["starry_vs_starless_psnr_db"] = round(psnr_stretched(img, gt_sl), 2)
            entry["starx_vs_starless_psnr_db"] = round(psnr_stretched(starless, gt_sl), 2)
        results["tests"]["StarXTerminator_Ha"] = entry

        s_orig, _ = mtf_stretch(img, 0.20)
        s_sl, _ = mtf_stretch(starless, 0.20)
        s_st, _ = mtf_stretch(stars, 0.12)
        crop = slice(192, 576), slice(192, 576)
        panel = np.concatenate(
            [s_orig[crop], np.ones((384, 4), np.float32), s_sl[crop], np.ones((384, 4), np.float32), s_st[crop]],
            axis=1,
        )
        save_preview_png(panel, preview_dir / "starx_orig_starless_stars_ha.png")

    # 4. 3-Channel SHO Hubble Palette Composite Test
    sho_path = sample_dir / "ASI294MM_SHO_Composite_linear.fit"
    if sho_path.exists():
        sho_img = fits.getdata(sho_path).astype(np.float32)
        sho_bxt, _ = run_blurx(sho_img, BlurXParams(sharpen_stars=0.30, sharpen_nonstellar=0.70, use_gpu=True))
        sho_sl, sho_stars, _ = run_starx(sho_bxt, StarXParams(generate_stars=True, use_gpu=True))
        sho_nxt, _ = run_noisex(sho_sl, NoiseXParams(denoise=0.85, detail=0.18, use_gpu=True))
        results["tests"]["SHO_3Channel_Full_Workflow"] = {
            "input_shape": list(sho_img.shape),
            "output_shape": list(sho_nxt.shape),
            "stars_shape": list(sho_stars.shape) if sho_stars is not None else None,
            "status": "PASS",
        }
        s_sho_bef, _ = mtf_stretch(sho_img, 0.20)
        s_sho_aft, _ = mtf_stretch(sho_nxt, 0.20)
        crop_c = (slice(None), slice(192, 576), slice(192, 576))
        panel_rgb = np.concatenate(
            [s_sho_bef[crop_c], np.ones((3, 384, 4), np.float32), s_sho_aft[crop_c]],
            axis=2,
        )
        save_preview_png(panel_rgb, preview_dir / "sho_full_workflow_before_after.png")

    return results


def run_siril_cli_e2e_test() -> dict:
    """Launch REAL Siril 1.4.6 (`siril-cli.exe`) and execute all 3 plugins via `pyscript` over shared memory!"""
    siril_cli = Path(r"C:\Program Files\Siril\bin\siril-cli.exe")
    if not siril_cli.exists():
        return {"status": "SKIPPED", "reason": "siril-cli.exe not found"}

    e2e_dir = ROOT / "tests" / "siril_e2e_workdir"
    e2e_dir.mkdir(parents=True, exist_ok=True)
    src_fit = ROOT / "datasets" / "sample_fits" / "ASI294MM_Ha_IC1805_linear.fit"
    test_in = e2e_dir / "ha_test_input.fit"
    test_in.write_bytes(src_fit.read_bytes())

    out_fit = e2e_dir / "ha_sc_suite_output.fit"
    if out_fit.exists():
        out_fit.unlink()

    plugins_dir = ROOT / "SC_Astro_plugins"
    studio_py = (plugins_dir / "SC_Astro_Studio.py").as_posix()
    bxt_py = f'{studio_py}" --tool blurx'
    sxt_py = f'{studio_py}" --tool starx'
    nxt_py = f'{studio_py}" --tool noisex'

    ssf_content = "\n".join([
        "requires 1.4.0",
        "load ha_test_input.fit",
        f'pyscript "{bxt_py}" --apply --sharpen-stars 0.30 --sharpen-nonstellar 0.75',
        f'pyscript "{sxt_py}" --apply --generate-stars',
        f'pyscript "{nxt_py}" --apply --denoise 0.88 --detail 0.15',
        "save ha_sc_suite_output.fit",
    ]) + "\n"
    ssf_path = e2e_dir / "run_sc_workflow.ssf"
    ssf_path.write_text(ssf_content, encoding="utf-8")

    print("\nExecuting live Siril 1.4.6 CLI workflow (`siril-cli.exe`)...")
    t0 = time.time()
    proc = subprocess.run(
        [str(siril_cli), "-d", str(e2e_dir), "-s", str(ssf_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )
    elapsed = round(time.time() - t0, 2)
    star_files = list(e2e_dir.glob("stars_*.fit*"))

    ok = proc.returncode == 0 and out_fit.exists()
    out_shape = list(fits.getdata(out_fit).shape) if out_fit.exists() else None

    return {
        "status": "PASS" if ok else "FAIL",
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "output_fit_exists": out_fit.exists(),
        "output_fit_shape": out_shape,
        "generated_star_files": [f.name for f in star_files],
        "stdout_tail": proc.stdout[-1800:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-800:] if proc.stderr else "",
    }


def main():
    bench = run_benchmarks()
    e2e = run_siril_cli_e2e_test()
    bench["siril_1_4_6_cli_e2e"] = e2e
    out_json = ROOT / "models" / "benchmark_e2e_report.json"
    out_json.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== FULL BENCHMARK & SIRIL 1.4.6 E2E REPORT ===")
    print(json.dumps(bench, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
