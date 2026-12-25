"""Comprehensive Production Unit Tests for `sc_astro_siril` Core Physics & Neural Engine.

Verifies:
  1. Sony IMX492 (ZWO ASI294MM Pro) OEM QE curve, FITSContext header/FKeywords parsing,
     gradient-immune local noise map, stack simulator, and star-safe RTS warm-pixel cleaning.
  2. Exact invertible MTF (`< 1e-6` float32 max round-trip error) + bright-nebula saturation
     guard + zero-seam (`< 1e-6`) 2D raised-cosine tiled inference on arbitrary odd sizes (`777x531`).
  3. Elliptical Moffat + coma + OIII halo kernel rendering & standalone/Siril PSF field solver
     accuracy on synthetic elongated stars.
  4. NAFNet neural architectures (`BlurXNet`, `NoiseXNet`, `StarXNet`) forward/backward passes,
     CUDA FP16 autocast, non-negative star flux guarantee, and ONNX export compatibility.
  5. High-level `run_blurx`, `run_noisex`, `run_starx` across `2D`/`3D` and `float32`/`uint16`,
     testing both analytical fallback and real `.pt` neural model loading + `_MODEL_CACHE`.
"""

from __future__ import annotations

import os
import shutil
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

# Enforce E:\myAstraAddon\.tmp for all temporary/cache operations (never touch C:)
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = WORKSPACE_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMP"] = str(TMP_ROOT)

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
from scipy.ndimage import convolve

from sc_astro_siril.mtf_tiling import mtf_stretch, mtf_unstretch, tiled_inference
from sc_astro_siril.processors import (
    BlurXParams,
    NoiseXParams,
    StarXParams,
    clear_model_cache,
    get_device_info,
    get_models_dir,
    run_blurx,
    run_noisex,
    run_starx,
)
from sc_astro_siril.psf_estimator import (
    estimate_psf_field,
    normalize_fwhm,
    render_elliptical_moffat_kernel,
)
from sc_astro_siril.sensor_physics import (
    FILTER_CODES,
    analyze_fits_context,
    clean_rts_warm_pixels,
    estimate_asi294mm_read_noise,
    estimate_local_noise_map,
    get_imx492_qe,
    normalize_filter_name,
    simulate_asi294mm_stack,
)


@dataclass
class _MockSirilKeywords:
    instrume: str = "ZWO ASI294MM Pro"
    filter: str = "O-III"
    binning_x: int = 2
    pixel_size_x: float = 4.63
    gain: int = 120
    ccd_temp: float = -10.0
    exposure: float = 300.0
    stackcnt: int = 24


@dataclass
class _MockSirilStar:
    xpos: float
    ypos: float
    fwhmx: float
    fwhmy: float
    angle: float
    has_saturated: bool = False
    A: float = 0.5


class TestSensorPhysics(unittest.TestCase):
    def test_imx492_qe_curve(self) -> None:
        qe_oiii = get_imx492_qe(500.7, filter_name="OIII")
        qe_ha = get_imx492_qe(656.28, filter_name="Ha")
        qe_sii = get_imx492_qe(672.4, filter_name="SII")

        self.assertAlmostEqual(qe_oiii, 0.889, delta=0.005)
        self.assertAlmostEqual(qe_ha, 0.785, delta=0.005)
        self.assertAlmostEqual(qe_sii, 0.754, delta=0.005)
        self.assertGreater(qe_oiii, qe_ha)
        self.assertGreater(qe_ha, qe_sii)

    def test_filter_normalization_and_read_noise(self) -> None:
        self.assertEqual(normalize_filter_name("H-alpha"), "Ha")
        self.assertEqual(normalize_filter_name("Ha_3nm"), "Ha")
        self.assertEqual(normalize_filter_name("Ha"), "Ha")
        self.assertEqual(normalize_filter_name("O-III"), "OIII")
        self.assertEqual(normalize_filter_name("O3"), "OIII")
        self.assertEqual(normalize_filter_name("OIII"), "OIII")
        self.assertEqual(normalize_filter_name("S-II"), "SII")
        self.assertEqual(normalize_filter_name("S2"), "SII")
        self.assertEqual(normalize_filter_name("SII"), "SII")
        self.assertEqual(normalize_filter_name("SHO"), "SHO")
        self.assertEqual(normalize_filter_name("HOO"), "HOO")
        self.assertEqual(normalize_filter_name("Luminance"), "Broadband")

        self.assertAlmostEqual(estimate_asi294mm_read_noise(0), 3.8, places=3)
        self.assertAlmostEqual(estimate_asi294mm_read_noise(100), 3.8, places=3)
        self.assertAlmostEqual(estimate_asi294mm_read_noise(120), 1.8, places=3)
        self.assertAlmostEqual(estimate_asi294mm_read_noise(200), 1.3, places=3)
        self.assertAlmostEqual(estimate_asi294mm_read_noise(300), 1.3, places=3)

    def test_analyze_fits_context_keywords_and_dict(self) -> None:
        rng = np.random.default_rng(42)
        linear_img = np.clip(0.015 + rng.normal(0.0, 0.002, (256, 256)), 0.0, 1.0).astype(np.float32)
        # Add sparse bright stars/nebula tail
        linear_img[100:130, 100:130] = 0.35

        ctx_kw = analyze_fits_context(linear_img, keywords=_MockSirilKeywords())
        self.assertTrue(ctx_kw.is_asi294mm)
        self.assertEqual(ctx_kw.filter_name, "OIII")
        self.assertAlmostEqual(ctx_kw.filter_code, FILTER_CODES["OIII"])
        self.assertEqual(ctx_kw.binning, 2)
        self.assertAlmostEqual(ctx_kw.pixel_size_um, 4.63, places=2)
        self.assertEqual(ctx_kw.gain, 120)
        self.assertTrue(ctx_kw.hcg_active)
        self.assertAlmostEqual(ctx_kw.read_noise_e, 1.8, places=2)
        self.assertTrue(ctx_kw.is_linear)

        hdr = {
            "INSTRUME": "ZWO ASI294MM Pro",
            "FILTER": "Ha_3nm",
            "XBINNING": 1,
            "XPIXSZ": 2.315,
            "GAIN": 60,
            "CCD-TEMP": -15.0,
            "EXPTIME": 180.0,
            "STACKCNT": 36,
        }
        ctx_hdr = analyze_fits_context(linear_img, header_dict=hdr)
        self.assertEqual(ctx_hdr.filter_name, "Ha")
        self.assertEqual(ctx_hdr.binning, 1)
        self.assertAlmostEqual(ctx_hdr.pixel_size_um, 2.315, places=3)
        self.assertFalse(ctx_hdr.hcg_active)
        self.assertAlmostEqual(ctx_hdr.read_noise_e, 3.8, places=2)
        self.assertEqual(ctx_hdr.stack_count, 36)

    def test_local_noise_map_gradient_immunity_and_simulator(self) -> None:
        rng = np.random.default_rng(123)
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        # Smooth narrowband emission shell + background pedestal
        clean = 0.02 + 0.45 * np.exp(-((xx - 150.0) ** 2 + (yy - 140.0) ** 2) / (2.0 * 45.0**2))
        clean = clean.astype(np.float32)

        noisy, true_sigma = simulate_asi294mm_stack(
            clean,
            filter_name="SII",
            binning=2,
            gain=120,
            sub_exposure_s=300.0,
            n_subs=16,
            sky_e_per_sub=15.0,
            signal_peak_e=500.0,
            rts_hot_prob=0.001,
            registration_corr_px=0.65,
            rng=rng,
        )
        self.assertEqual(noisy.shape, (256, 256))
        self.assertEqual(noisy.dtype, np.float32)
        self.assertGreater(true_sigma, 1e-4)

        sigma_map, snr_gate = estimate_local_noise_map(noisy, grid_size=32)
        self.assertEqual(sigma_map.shape, (256, 256))
        self.assertEqual(snr_gate.shape, (256, 256))
        # Background corner noise estimate should closely match true_sigma (not inflated by nebula gradient)
        bg_est = float(np.median(sigma_map[:48, :48]))
        self.assertAlmostEqual(bg_est, true_sigma, delta=max(0.35 * true_sigma, 1e-3))
        # Empty sky corner snr_gate near 0; bright nebula peak snr_gate near 1
        self.assertLess(float(np.median(snr_gate[:32, :32])), 0.15)
        self.assertGreater(float(snr_gate[140, 150]), 0.90)

    def test_clean_rts_warm_pixels_preserves_pinpoint_stars(self) -> None:
        rng = np.random.default_rng(77)
        plane = np.clip(0.03 + rng.normal(0.0, 0.003, (192, 192)), 0.0, 1.0).astype(np.float32)

        # Render 10 sharp pinpoint stars (FWHM = 1.7 px!)
        star_k = render_elliptical_moffat_kernel(15, fwhm_major=1.7, fwhm_minor=1.7, theta_rad=0.0)
        star_centers = [(30 + 14 * i, 40 + 11 * i) for i in range(10)]
        for sy, sx in star_centers:
            plane[sy - 7 : sy + 8, sx - 7 : sx + 8] += 0.65 * (star_k / star_k.max())

        plane_with_stars = np.clip(plane, 0.0, 1.0).copy()

        # Inject 30 isolated 1px and 2px ASI294MM RTS warm-pixel speckles
        noisy_rts = plane_with_stars.copy()
        rts_coords = []
        for idx in range(30):
            ry = 20 + (idx * 5) % 150
            rx = 150 - (idx * 3) % 40
            # Keep away from injected stars
            if all(abs(ry - sy) > 8 or abs(rx - sx) > 8 for sy, sx in star_centers):
                noisy_rts[ry, rx] = min(noisy_rts[ry, rx] + 0.18, 0.95)
                if idx % 2 == 0:
                    noisy_rts[ry, rx + 1] = min(noisy_rts[ry, rx + 1] + 0.11, 0.95)
                rts_coords.append((ry, rx))

        cleaned = clean_rts_warm_pixels(noisy_rts, threshold_sigma=6.5)

        # Verify 100% of pinpoint star peaks are completely untouched
        for sy, sx in star_centers:
            self.assertAlmostEqual(
                float(cleaned[sy, sx]),
                float(plane_with_stars[sy, sx]),
                places=6,
                msg=f"Pinpoint star peak at ({sy}, {sx}) was clipped by RTS cleaner!",
            )

        # Verify RTS hot pixels were removed
        removed_count = sum(
            1 for ry, rx in rts_coords if abs(float(cleaned[ry, rx]) - float(plane_with_stars[ry, rx])) < 0.02
        )
        self.assertGreaterEqual(removed_count, int(0.9 * len(rts_coords)))


class TestMTFAndTiling(unittest.TestCase):
    def test_mtf_exact_invertibility_2d_and_3d(self) -> None:
        rng = np.random.default_rng(999)
        # 2D linear narrowband frame with dark pedestal and bright stars up to 1.0
        lin_2d = (0.008 + 0.015 * rng.exponential(scale=0.3, size=(311, 419))).astype(np.float32)
        lin_2d[50:70, 80:100] = 0.85
        lin_2d[120, 200] = 1.0
        lin_2d = np.clip(lin_2d, 0.0, 1.0)

        st_2d, state_2d = mtf_stretch(lin_2d, target_median=0.20)
        self.assertTrue(state_2d["stretched"])
        self.assertEqual(st_2d.dtype, np.float32)
        self.assertAlmostEqual(float(np.median(st_2d)), 0.20, delta=0.04)

        rec_2d = mtf_unstretch(st_2d, state_2d)
        max_err_2d = float(np.max(np.abs(rec_2d - lin_2d)))
        self.assertLess(max_err_2d, 1.0e-6, f"2D MTF round-trip error {max_err_2d} >= 1e-6")

        # Ultra-faint sky-subtracted stack (median ~ 0.0006, star peak = 1.0)
        ultra_faint = np.clip(0.0006 * rng.random((128, 128)), 0.0, 1.0).astype(np.float32)
        ultra_faint[64, 64] = 1.0
        st_uf, state_uf = mtf_stretch(ultra_faint, target_median=0.20)
        self.assertAlmostEqual(float(np.median(st_uf)), 0.20, delta=0.01)
        self.assertLess(float(np.max(np.abs(mtf_unstretch(st_uf, state_uf) - ultra_faint))), 1.0e-6)

        # 3D (3, H, W) SHO linear stack with saturation guard check
        lin_3d = np.stack(
            [
                np.clip(0.004 + 0.01 * rng.random((180, 220)), 0.0, 1.0),
                np.clip(0.012 + 0.03 * rng.random((180, 220)), 0.0, 1.0),
                np.clip(0.020 + 0.02 * rng.random((180, 220)), 0.0, 1.0),
            ],
            axis=0,
        ).astype(np.float32)
        # Add 3% bright nebula region at 0.70 to trigger bright-nebula saturation guard (<1% > 0.92)
        lin_3d[1, :35, :40] = 0.70
        lin_3d[1, 0, 0] = 0.98

        st_3d, state_3d = mtf_stretch(lin_3d, target_median=0.20)
        frac_over_92 = float(np.mean(st_3d[1] > 0.9205))
        self.assertLessEqual(frac_over_92, 0.012)

        rec_3d = mtf_unstretch(st_3d, state_3d)
        max_err_3d = float(np.max(np.abs(rec_3d - lin_3d)))
        self.assertLess(max_err_3d, 1.0e-6, f"3D MTF round-trip error {max_err_3d} >= 1e-6")

        # Non-linear image skip check (median >= 0.12)
        nonlin = np.clip(0.25 + 0.1 * rng.random((64, 64)), 0.0, 1.0).astype(np.float32)
        st_nl, state_nl = mtf_stretch(nonlin)
        self.assertFalse(state_nl["stretched"])
        self.assertEqual(float(np.max(np.abs(mtf_unstretch(st_nl, state_nl) - nonlin))), 0.0)

    def test_zero_seam_tiling_777x531(self) -> None:
        rng = np.random.default_rng(2026)
        # Arbitrary odd non-multiple-of-16 dimensions 777x531 as specified
        planes = rng.random((3, 531, 777), dtype=np.float32)
        progress_steps = []

        def _identity_fn(batch: np.ndarray) -> np.ndarray:
            self.assertEqual(batch.shape[2] % 16, 0)
            self.assertEqual(batch.shape[3] % 16, 0)
            return batch.copy()

        out = tiled_inference(
            planes,
            infer_fn=_identity_fn,
            tile_size=256,
            overlap=64,
            batch_size=3,
            progress_cb=lambda msg, frac: progress_steps.append((msg, frac)),
            stage_label="TestTiling",
        )
        self.assertEqual(out.shape, planes.shape)
        self.assertEqual(out.dtype, np.float32)
        seam_err = float(np.max(np.abs(out - planes)))
        self.assertLess(seam_err, 1.0e-6, f"Tiled seam error {seam_err} >= 1e-6")
        self.assertGreater(len(progress_steps), 0)
        self.assertAlmostEqual(progress_steps[-1][1], 1.0, places=6)


class TestPSFEstimator(unittest.TestCase):
    def test_moffat_kernel_and_standalone_elongated_psf_solver(self) -> None:
        true_maj = 4.8
        true_min = 2.7
        true_deg = 34.0
        true_rad = float(np.deg2rad(true_deg))

        k = render_elliptical_moffat_kernel(
            size=31,
            fwhm_major=true_maj,
            fwhm_minor=true_min,
            theta_rad=true_rad,
            beta=2.8,
        )
        self.assertEqual(k.shape, (31, 31))
        self.assertEqual(k.dtype, np.float32)
        self.assertAlmostEqual(float(np.sum(k)), 1.0, places=6)
        self.assertGreaterEqual(float(np.min(k)), 0.0)

        # Also verify coma + OIII halo kernel normalization
        k_aberr = render_elliptical_moffat_kernel(
            size=41,
            fwhm_major=4.0,
            fwhm_minor=3.0,
            theta_rad=0.4,
            coma_strength=0.6,
            coma_angle=0.8,
            halo_fraction=0.20,
            halo_scale=3.5,
        )
        self.assertAlmostEqual(float(np.sum(k_aberr)), 1.0, places=6)

        # Build synthetic 384x384 starfield with 25 elongated stars + background noise
        rng = np.random.default_rng(555)
        canvas = np.zeros((384, 384), dtype=np.float32)
        for gy in range(5):
            for gx in range(5):
                sy = 45 + gy * 72 + int(rng.integers(-6, 7))
                sx = 45 + gx * 72 + int(rng.integers(-6, 7))
                flux = float(rng.uniform(12.0, 26.0))
                canvas[sy, sx] = flux

        starfield = convolve(canvas, k, mode="reflect")
        starfield = np.clip(0.025 + starfield + rng.normal(0.0, 0.0012, starfield.shape), 0.0, 0.89).astype(
            np.float32
        )

        psf = estimate_psf_field(starfield, grid_n=3)
        self.assertGreaterEqual(psf.num_stars, 15)
        self.assertEqual(psf.fwhm_major.shape, (384, 384))

        est_maj = float(np.median(psf.fwhm_major))
        est_min = float(np.median(psf.fwhm_minor))
        est_deg = float(np.rad2deg(0.5 * np.arctan2(np.median(psf.sin2theta), np.median(psf.cos2theta))))

        self.assertAlmostEqual(est_maj, true_maj, delta=0.45)
        self.assertAlmostEqual(est_min, true_min, delta=0.40)
        self.assertAlmostEqual(est_deg, true_deg, delta=4.0)

    def test_siril_stars_parsing_and_normalize_fwhm(self) -> None:
        self.assertAlmostEqual(float(normalize_fwhm(1.0)), 0.0, places=6)
        self.assertAlmostEqual(float(normalize_fwhm(12.0)), 1.0, places=6)

        img = np.full((200, 300), 0.02, dtype=np.float32)
        # Siril display angle -25 deg -> bottom-up NumPy angle +25 deg
        stars = [
            _MockSirilStar(
                xpos=30.0 + 25.0 * i,
                ypos=20.0 + 15.0 * i,
                fwhmx=4.4,
                fwhmy=2.9,
                angle=-25.0,
                has_saturated=False,
            )
            for i in range(10)
        ]
        psf = estimate_psf_field(img, siril_stars=stars, grid_n=3)
        self.assertEqual(psf.num_stars, 10)
        self.assertAlmostEqual(float(np.median(psf.fwhm_major)), 4.4, places=3)
        self.assertAlmostEqual(float(np.median(psf.fwhm_minor)), 2.9, places=3)
        rec_deg = float(np.rad2deg(0.5 * np.arctan2(np.median(psf.sin2theta), np.median(psf.cos2theta))))
        self.assertAlmostEqual(rec_deg, 25.0, delta=0.5)


class TestNeuralArchitecturesAndProcessors(unittest.TestCase):
    def test_architectures_forward_backward_and_onnx(self) -> None:
        import torch
        from sc_astro_siril.architectures import BlurXNet, NoiseXNet, StarXNet

        device = "cuda" if torch.cuda.is_available() else "cpu"
        blur_net = BlurXNet().to(device)
        noise_net = NoiseXNet().to(device)
        star_net = StarXNet().to(device)

        x_blur = torch.rand(2, 7, 128, 128, device=device)
        x_noise = torch.rand(2, 4, 128, 128, device=device)
        x_star = torch.rand(2, 2, 128, 128, device=device)

        # Forward + backward check
        y_blur = blur_net(x_blur)
        self.assertEqual(tuple(y_blur.shape), (2, 1, 128, 128))
        self.assertGreaterEqual(float(y_blur.detach().min()), 0.0)
        self.assertLessEqual(float(y_blur.detach().max()), 1.0)
        y_blur.mean().backward()

        y_noise = noise_net(x_noise)
        self.assertEqual(tuple(y_noise.shape), (2, 1, 128, 128))
        y_noise.mean().backward()

        star_layer = star_net.predict_star_layer(x_star)
        self.assertGreaterEqual(float(star_layer.detach().min()), 0.0)
        y_star = star_net(x_star)
        self.assertEqual(tuple(y_star.shape), (2, 1, 128, 128))
        # StarXNet strictly subtracts non-negative stellar flux (never brightens input!)
        self.assertLessEqual(float((y_star - x_star[:, 0:1]).detach().max()), 1e-6)
        y_star.mean().backward()

        # CUDA FP16 autocast check if CUDA available
        if device == "cuda":
            blur_net.eval()
            noise_net.eval()
            star_net.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                self.assertEqual(tuple(blur_net(x_blur).shape), (2, 1, 128, 128))
                self.assertEqual(tuple(noise_net(x_noise).shape), (2, 1, 128, 128))
                self.assertEqual(tuple(star_net(x_star).shape), (2, 1, 128, 128))

        # Optional ONNX export smoke check in E:\myAstraAddon\.tmp
        try:
            import onnx  # noqa: F401

            onnx_tmp = TMP_ROOT / "test_starx_smoke.onnx"
            star_cpu = StarXNet(width=16, enc_blks=(1, 1, 1, 1), mid_blks=1, dec_blks=(1, 1, 1, 1)).eval()
            dummy = torch.rand(1, 2, 64, 64)
            torch.onnx.export(
                star_cpu,
                dummy,
                str(onnx_tmp),
                input_names=["input"],
                output_names=["output"],
                opset_version=17,
            )
            self.assertTrue(onnx_tmp.is_file())
            onnx_tmp.unlink(missing_ok=True)
        except ImportError:
            pass

    def test_processors_2d_3d_float32_uint16_and_pt_loading(self) -> None:
        import torch
        from sc_astro_siril.architectures import BlurXNet, NoiseXNet, StarXNet

        self.assertEqual(get_models_dir(), WORKSPACE_ROOT / "models")
        dev_info = get_device_info(use_gpu=True)
        self.assertIn(dev_info["backend"], ("torch", "onnx", "cpu"))

        rng = np.random.default_rng(314)
        yy, xx = np.mgrid[0:192, 0:208].astype(np.float32)
        neb = 0.02 + 0.18 * np.exp(-((xx - 105.0) ** 2 + (yy - 95.0) ** 2) / (2.0 * 35.0**2))
        k_star = render_elliptical_moffat_kernel(21, fwhm_major=4.2, fwhm_minor=2.6, theta_rad=0.5)
        stars = np.zeros_like(neb)
        for sy, sx in ((40, 50), (80, 140), (140, 70), (110, 110), (155, 160)):
            stars[sy - 10 : sy + 11, sx - 10 : sx + 11] += 0.55 * (k_star / k_star.max())

        img_2d = np.clip(neb + stars + rng.normal(0.0, 0.004, neb.shape), 0.0, 1.0).astype(np.float32)
        img_2d_u16 = np.clip(np.rint(img_2d * 65535.0), 0, 65535).astype(np.uint16)
        img_3d_u16 = np.stack([img_2d_u16, img_2d_u16, img_2d_u16], axis=0)

        # Stage temporary neural weights inside E:\myAstraAddon\.tmp\unit_test_models
        temp_models = TMP_ROOT / "unit_test_models"
        temp_models.mkdir(parents=True, exist_ok=True)
        old_env = os.environ.get("SC_ASTRO_MODELS_DIR")
        try:
            # 1. Test analytical fallback when directory is empty
            for f in temp_models.glob("*"):
                f.unlink()
            os.environ["SC_ASTRO_MODELS_DIR"] = str(temp_models)
            clear_model_cache()

            out_fb, info_fb = run_noisex(
                img_2d,
                params=NoiseXParams(denoise=0.85, detail=0.15, tile_size=128, overlap=32),
            )
            self.assertFalse(info_fb["weights_loaded"])
            self.assertEqual(out_fb.shape, img_2d.shape)
            self.assertEqual(out_fb.dtype, np.float32)

            # 2. Save real PyTorch state_dict weights and verify neural path + _MODEL_CACHE
            torch.save(BlurXNet().state_dict(), temp_models / "blurx_nb_v1.pt")
            torch.save({"model_state_dict": NoiseXNet().state_dict()}, temp_models / "noisex_nb_v1.pt")
            torch.save(StarXNet().state_dict(), temp_models / "starx_nb_v1.pt")
            clear_model_cache()

            # BlurX 2D float32 & Correct-Only
            bx_out, bx_info = run_blurx(
                img_2d,
                params=BlurXParams(sharpen_stars=0.30, sharpen_nonstellar=0.75, tile_size=128, overlap=32),
            )
            self.assertTrue(bx_info["weights_loaded"])
            self.assertEqual(bx_info["backend"], "torch")
            self.assertEqual(bx_out.shape, img_2d.shape)
            self.assertEqual(bx_out.dtype, np.float32)

            bx_corr, _ = run_blurx(
                img_2d_u16,
                params=BlurXParams(correct_only=True, tile_size=128, overlap=32),
            )
            self.assertEqual(bx_corr.shape, img_2d_u16.shape)
            self.assertEqual(bx_corr.dtype, np.uint16)

            # NoiseX 3D SHO uint16
            sho_ctx = analyze_fits_context(img_3d_u16, header_dict={"FILTER": "SHO", "INSTRUME": "ASI294MM"})
            nx_out, nx_info = run_noisex(
                img_3d_u16,
                params=NoiseXParams(denoise=0.90, detail=0.15, tile_size=128, overlap=32),
                fits_ctx=sho_ctx,
            )
            self.assertTrue(nx_info["weights_loaded"])
            self.assertEqual(nx_out.shape, img_3d_u16.shape)
            self.assertEqual(nx_out.dtype, np.uint16)

            # StarX 2D float32 (linear subtract & unscreen) + 3D uint16
            starless_lin, stars_lin, sx_info = run_starx(
                img_2d,
                params=StarXParams(generate_stars=True, unscreen_stars=False, large_overlap=True, tile_size=128),
            )
            self.assertTrue(sx_info["weights_loaded"])
            self.assertEqual(sx_info["overlap"], 128)
            self.assertEqual(starless_lin.shape, img_2d.shape)
            self.assertIsNotNone(stars_lin)
            assert stars_lin is not None
            self.assertEqual(stars_lin.shape, img_2d.shape)
            # Linear conservation: starless + stars == img_2d
            self.assertLess(float(np.max(np.abs((starless_lin + stars_lin) - img_2d))), 1e-5)

            starless_u, stars_u, _ = run_starx(
                img_3d_u16,
                params=StarXParams(generate_stars=True, unscreen_stars=True, large_overlap=False, tile_size=128),
            )
            self.assertEqual(starless_u.shape, img_3d_u16.shape)
            self.assertEqual(starless_u.dtype, np.uint16)
            self.assertIsNotNone(stars_u)
            assert stars_u is not None
            self.assertEqual(stars_u.dtype, np.uint16)
        finally:
            clear_model_cache()
            if old_env is None:
                os.environ.pop("SC_ASTRO_MODELS_DIR", None)
            else:
                os.environ["SC_ASTRO_MODELS_DIR"] = old_env
            shutil.rmtree(temp_models, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
