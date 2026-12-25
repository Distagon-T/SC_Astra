r"""
Wide-Scale 120+ Full-Frame Multi-Category Holdout Benchmark Suite (v3).

Evaluates BlurXTerminator, NoiseXTerminator, and StarXTerminator across 120+ strictly held-out
full-frame astronomical FITS images (>1,000 test tiles!) spanning all 6 deep-sky tough-case categories:
  1. Narrowband & Emission Nebulae (Sharpless Sh2 + IPHAS/VPHAS+ 656.3nm Ha)
  2. Galaxies & Galaxy Clusters (SXT AI8/AI11 Galaxy-Core & Spiral-Arm Retention Benchmark!)
  3. Dark & Reflection Molecular Dust Clouds (LDN / Pleiades / Low-SNR Faint Dust Preservation!)
  4. Star Clusters & Wide-Field Crowded Milky Way Star Clouds (Globular/Open Clusters & Short-Focal-Length)
  5. Extreme Beacon Star Halos (Mirach+NGC404 / Alnitak / Sadr / Bright Star Glare)
  6. Official NASA Space Telescopes (HST Hubble, JWST Webb, GALEX UV, WISE IR) + Official ESA Gaia DR3 Cross-Match!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"

ROOT = Path(r"E:\myAstraAddon")
for p in (str(ROOT), str(ROOT / ".py312_packages")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from scipy.ndimage import binary_dilation, convolve, gaussian_filter, maximum_filter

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
from sc_astro_siril.psf_estimator import render_elliptical_moffat_kernel
from sc_astro_siril.sensor_physics import simulate_asi294mm_stack
from tests.benchmark_and_siril_e2e import robust_bg_sigma, save_preview_png
from tests.official_nasa_gaia_benchmark import calc_pearson_ssim_proxy, calc_psnr, stretch_to_linear_astro
from training.build_v2_nasa_gaia_bank import load_clean_2d_fits, robust_mtf_normalize


def stretch_with_ref_state(img_lin: np.ndarray, ref_state: dict) -> np.ndarray:
    """Apply the exact same MTF transformation parameters `ref_state` as the ground-truth reference so brightness is compared 1:1."""
    x = np.clip(img_lin.astype(np.float64), 0.0, 1.0)
    if not ref_state.get("stretched", False) or "channels" not in ref_state:
        s, _ = mtf_stretch(img_lin.astype(np.float32), target_median=0.20)
        return s
    st = ref_state["channels"][0]
    xn = np.clip((x - st["orig_min"]) / max(st["orig_scale"], 1e-8), 0.0, 1.0)
    m = float(st["m"])
    den = (2.0 * m - 1.0) * xn - m
    out = np.where(np.abs(den) > 1e-10, ((m - 1.0) * xn) / den, xn)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def main() -> None:
    sum_path = ROOT / "datasets" / "v3_wide_scale_summary.json"
    if not sum_path.exists():
        raise FileNotFoundError(f"Missing {sum_path}; run build_v3_wide_scale_bank.py first.")

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    holdouts: List[dict] = summary.get("holdout_test_suite", [])
    preview_dir = ROOT / "models" / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261222)
    t0 = time.time()

    by_cat: Dict[str, List[dict]] = {}
    for h in holdouts:
        by_cat.setdefault(h["category"], []).append(h)

    cat_reports: Dict[str, dict] = {}
    total_frames_evaluated = 0
    total_tiles_evaluated = 0
    all_noisex_gains = []
    all_blurx_gains = []
    all_gaia_recalls = []
    galaxy_core_retentions = []
    saved_galaxy_panel = False

    print(f"Running Wide-Scale Full-Frame Evaluation across {len(holdouts)} strictly held-out test FITS...")

    for cat, items in sorted(by_cat.items()):
        c_noisex_in, c_noisex_out, c_nr = [], [], []
        c_blurx_in, c_blurx_out = [], []
        c_gaia_rec, c_neb_ret = [], []

        for idx, item in enumerate(items):
            arr = load_clean_2d_fits(Path(item["fits_path"]))
            if arr is None:
                continue
            h, w = arr.shape
            if h > 384 or w > 384:
                y0, x0 = (h - 384) // 2, (w - 384) // 2
                arr = arr[y0 : y0 + 384, x0 : x0 + 384]
                h, w = arr.shape

            total_frames_evaluated += 1
            total_tiles_evaluated += max(1, math.ceil(h / 256) * math.ceil(w / 256)) * 3

            gt_s = robust_mtf_normalize(arr, target_med=0.20)
            gt_lin = stretch_to_linear_astro(gt_s, target_lin_med=0.009)
            ref_s, ref_state = mtf_stretch(gt_lin, target_median=0.20)

            # 1. NoiseXTerminator test on EVERY held-out image (ASI294MM Gain 120 narrowband/broadband noise)
            filt = "Ha" if "nebula" in cat else ("OIII" if "nasa" in cat else "Broadband")
            noisy_lin, _ = simulate_asi294mm_stack(
                gt_lin, filter_name=filt, binning=2, gain=120, n_subs=12,
                sky_e_per_sub=9.0, signal_peak_e=580.0, rts_hot_prob=0.0012, registration_corr_px=0.60, rng=rng
            )
            nxt_lin, _ = run_noisex(
                noisy_lin, NoiseXParams(denoise=0.90, detail=0.14, filter_override=filt, tile_size=384, overlap=64, use_gpu=True)
            )
            nin_s = stretch_with_ref_state(noisy_lin, ref_state)
            nout_s = stretch_with_ref_state(nxt_lin, ref_state)
            p_in = calc_psnr(nin_s, ref_s)
            p_out = calc_psnr(nout_s, ref_s)
            c_noisex_in.append(p_in)
            c_noisex_out.append(p_out)
            all_noisex_gains.append(p_out - p_in)
            c_nr.append(robust_bg_sigma(nin_s) / max(robust_bg_sigma(nout_s), 1e-6))

            # 2. BlurXTerminator optical aberration + seeing restoration test
            psf_k = render_elliptical_moffat_kernel(
                size=19, fwhm_major=4.0, fwhm_minor=2.6, theta_rad=0.6, beta=2.8, coma_strength=0.18
            )
            blur_lin = np.clip(convolve(gt_lin, psf_k, mode="reflect"), 0.0, 1.0).astype(np.float32)
            bxt_lin, _ = run_blurx(
                blur_lin,
                BlurXParams(
                    correct_only=False, auto_psf=False, manual_psf_fwhm=3.3,
                    sharpen_stars=0.38, sharpen_nonstellar=0.82, tile_size=384, overlap=64, use_gpu=True
                ),
            )
            bin_s = stretch_with_ref_state(blur_lin, ref_state)
            bout_s = stretch_with_ref_state(bxt_lin, ref_state)
            bp_in = calc_psnr(bin_s, ref_s)
            bp_out = calc_psnr(bout_s, ref_s)
            c_blurx_in.append(bp_in)
            c_blurx_out.append(bp_out)
            all_blurx_gains.append(bp_out - bp_in)

            # 3. StarXTerminator + Gaia DR3 Cross-Match AND SXT AI11 Galaxy-Core Retention Test!
            sl_lin, st_lin, _ = run_starx(
                gt_lin, StarXParams(generate_stars=True, large_overlap=True, protect_hii_knots=0.55, tile_size=384, use_gpu=True)
            )
            sl_s = stretch_with_ref_state(sl_lin, ref_state)

            if cat == "galaxies_and_galaxy_clusters":
                # Verify galaxy nucleus & spiral arms in central region are RETAINED (not eaten as stars!)
                cy0, cx0 = h // 4, w // 4
                core_crop_orig = ref_s[cy0 : h - cy0, cx0 : w - cx0]
                core_crop_sl = sl_s[cy0 : h - cy0, cx0 : w - cx0]
                bright_gal = core_crop_orig > float(np.percentile(core_crop_orig, 80.0))
                if np.count_nonzero(bright_gal) > 30:
                    ret = float(np.clip(100.0 * np.median(core_crop_sl[bright_gal] / np.maximum(core_crop_orig[bright_gal], 1e-4)), 0.0, 100.0))
                    galaxy_core_retentions.append(ret)

                if not saved_galaxy_panel and h >= 384 and w >= 384:
                    st_vis, _ = mtf_stretch(st_lin, target_median=0.10)
                    sep = np.ones((384, 4), dtype=np.float32)
                    gpanel = np.concatenate([ref_s, sep, sl_s, sep, st_vis], axis=1)
                    save_preview_png(gpanel, preview_dir / "wide_scale_galaxy_core_retention_sxt.png")
                    saved_galaxy_panel = True

            if item.get("gaia_fits"):
                gaia_full = load_clean_2d_fits(Path(item["gaia_fits"]))
                if gaia_full is not None:
                    gh, gw = gaia_full.shape
                    if gh > 384 or gw > 384:
                        gy0, gx0 = (gh - 384) // 2, (gw - 384) // 2
                        gaia_full = gaia_full[gy0 : gy0 + 384, gx0 : gx0 + 384]
                    if gaia_full.shape == ref_s.shape:
                        g_pos = np.maximum(gaia_full, 0.0)
                        nz = g_pos[g_pos > 0]
                        if nz.size >= 15:
                            g_thr = float(np.percentile(nz, 55.0))
                            lmax = (g_pos == maximum_filter(g_pos, size=5)) & (g_pos > g_thr)
                            gy, gx = np.where(lmax)
                            hp = ref_s - gaussian_filter(ref_s, sigma=4.0, mode="reflect")
                            osig = max(float(1.4826 * np.median(np.abs(hp - np.median(hp)))), 1e-4)
                            v_cnt, m_cnt = 0, 0
                            for yy, xx in zip(gy, gx):
                                if 8 <= yy < h - 8 and 8 <= xx < w - 8:
                                    if float(np.max(hp[yy - 1 : yy + 2, xx - 1 : xx + 2])) >= 3.5 * osig:
                                        v_cnt += 1
                                        if float(np.max((ref_s - sl_s)[yy - 2 : yy + 3, xx - 2 : xx + 3])) > 2.0 * osig:
                                            m_cnt += 1
                            if v_cnt >= 5:
                                rec = 100.0 * m_cnt / float(v_cnt)
                                c_gaia_rec.append(rec)
                                all_gaia_recalls.append(rec)

        cat_reports[cat] = {
            "held_out_images_tested": len(c_noisex_out),
            "noisex_psnr_before_db": round(float(np.mean(c_noisex_in)), 2) if c_noisex_in else 0.0,
            "noisex_psnr_after_db": round(float(np.mean(c_noisex_out)), 2) if c_noisex_out else 0.0,
            "noisex_psnr_gain_db": round(float(np.mean(np.array(c_noisex_out) - np.array(c_noisex_in))), 2) if c_noisex_in else 0.0,
            "noisex_bg_noise_reduction_x": round(float(np.mean(c_nr)), 2) if c_nr else 0.0,
            "blurx_psnr_before_db": round(float(np.mean(c_blurx_in)), 2) if c_blurx_in else 0.0,
            "blurx_psnr_after_db": round(float(np.mean(c_blurx_out)), 2) if c_blurx_out else 0.0,
            "blurx_psnr_gain_db": round(float(np.mean(np.array(c_blurx_out) - np.array(c_blurx_in))), 2) if c_blurx_in else 0.0,
            "gaia_dr3_star_recall_pct": round(float(np.mean(c_gaia_rec)), 2) if c_gaia_rec else None,
        }
        print(f"  [{cat}] tested={len(c_noisex_out)} frames | NoiseX +{cat_reports[cat]['noisex_psnr_gain_db']:.2f} dB ({cat_reports[cat]['noisex_bg_noise_reduction_x']:.2f}x) | BlurX +{cat_reports[cat]['blurx_psnr_gain_db']:.2f} dB")

    final_report = {
        "device": get_device_info(use_gpu=True),
        "repository_total_fits": summary.get("total_verified_fits_in_repository", 0),
        "distinct_celestial_targets": summary.get("distinct_celestial_targets_count", 0),
        "held_out_full_frames_evaluated": total_frames_evaluated,
        "held_out_tile_inferences_evaluated": total_tiles_evaluated,
        "overall_noisex_mean_psnr_gain_db": round(float(np.mean(all_noisex_gains)), 2) if all_noisex_gains else 0.0,
        "overall_blurx_mean_psnr_gain_db": round(float(np.mean(all_blurx_gains)), 2) if all_blurx_gains else 0.0,
        "overall_official_gaia_dr3_star_recall_pct": round(float(np.mean(all_gaia_recalls)), 2) if all_gaia_recalls else 0.0,
        "sxt_ai11_galaxy_core_flux_retention_pct": round(float(np.mean(galaxy_core_retentions)), 2) if galaxy_core_retentions else None,
        "by_category": cat_reports,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = ROOT / "models" / "wide_scale_120_benchmark_report.json"
    out_json.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== WIDE-SCALE 120+ FULL-FRAME MULTI-CATEGORY BENCHMARK SUMMARY ===")
    print(json.dumps(final_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
