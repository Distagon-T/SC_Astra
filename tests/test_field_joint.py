"""Integration tests for the bundled linear FieldNet and Siril controls."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from sc_astro_siril.batch_runner import build_batch_plan, execute_batch_jobs
from sc_astro_siril.field_joint import (_render, _repair_cores, _wings,
                                        compose, contraction, measure_field)
from sc_astro_siril.processors import (NoiseXParams, StarXParams, plan_field_stages,
                                       run_noisex, run_starx, recompose_image)


def field(channels=1, shape=(154, 187)):
    rng = np.random.default_rng(23)
    y, x = np.indices(shape)
    diffuse = .02+.002*np.sin(x/27.)+.004*np.exp(-((x-y)/9.)**2)
    psf = .37*np.exp(-((x-86)**2+(y-73)**2)/5.)
    a = np.stack([diffuse + psf*(1-.18*c) + rng.normal(0, .00037*(1+.2*c), shape)
                  for c in range(channels)]).astype('f')
    return a[0] if channels == 1 else a


class TestFieldJoint(unittest.TestCase):
    def setUp(self):
        self.sp = StarXParams(adaptive=True, large_overlap=False, use_gpu=False)
        self.np = NoiseXParams(adaptive=True, hot_pixel_rts_clean=False, use_gpu=False)

    def test_rgb_and_mono_conservation_and_contrast(self):
        for band in ('RGB', 'Ha', 'SII', 'OIII'):
            with self.subTest(band=band):
                a = field(3 if band == 'RGB' else 1)
                sky, stars, info = run_starx(a, replace(self.sp, filter_override=band))
                self.assertEqual(sky.shape, a.shape)
                self.assertEqual(sky.dtype, a.dtype)
                self.assertTrue(info['weights_loaded'])
                self.assertLess(sky[..., 73, 86].max(), .04)
                self.assertTrue(np.all(stars >= 0))
                np.testing.assert_allclose(sky+stars, a, atol=6e-8)
                if band != 'RGB':
                    self.assertEqual(info['channel_filters'][0][0], band)

    def test_separate_noise_then_recompose(self):
        a = field(3)
        requested = replace(self.sp, generate_stars=False, recombine=True, shrink_strength=.68)
        stages, sp = plan_field_stages(['bxt', 'sxt', 'nxt'], requested)
        self.assertEqual(stages, ['bxt', 'sxt', 'nxt', 'compose'])
        self.assertFalse(sp.recombine)
        self.assertTrue(sp.generate_stars)
        self.assertEqual(plan_field_stages(['sxt', 'nxt'], self.sp)[0], ['sxt', 'nxt'])
        with patch('sc_astro_siril.field_denoise.denoise', side_effect=AssertionError):
            sky, s, _ = run_starx(a, sp)
        np.testing.assert_allclose(sky+s, a, atol=6e-8)
        with patch('sc_astro_siril.field_joint.separate', side_effect=AssertionError):
            clean, _ = run_noisex(sky, self.np)
        out, info = recompose_image(clean, s, requested, cache_preview=True)
        y, star, factor, _ = info['preview_layers']
        full = compose(y, star, factor, 0)
        reduced = compose(y, star, factor, 1)
        np.testing.assert_allclose(clean+s, full)
        self.assertTrue(np.all((clean <= reduced) & (reduced <= out) & (out <= full)))
        self.assertLess(np.std(np.diff(clean[:, :45, :50], axis=-1)),
                        .8*np.std(np.diff(a[:, :45, :50], axis=-1)))
        np.testing.assert_allclose(out, compose(y, star, factor, .68), atol=1e-7)
        _, no_layer, _ = run_starx(a, requested)
        self.assertIsNone(no_layer)
        with self.assertRaises(ValueError):
            compose(y, star, factor, -1)
        with self.assertRaises(ValueError):
            recompose_image(clean, s[:, :-1], requested)

    def test_adu_layout_and_cancellation(self):
        a = np.moveaxis(field(3), 0, -1)
        for src in ((a*65535).astype('uint16'), a*65535):
            sky, star, _ = run_starx(src, self.sp)
            self.assertEqual(src.shape, star.shape)
            self.assertEqual(src.dtype, star.dtype)
            np.testing.assert_allclose(sky.astype('f')+star, src, atol=1.)
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            run_noisex(a, self.np, cancel_cb=lambda: True)

    def test_halo_without_compact_peak_and_flat_data(self):
        y, x = np.ogrid[-128:129, -128:129]
        a = (.01+.15*np.exp(-(x*x+y*y)/1200)).astype('f')[None]
        stats = measure_field(a)
        self.assertEqual(_wings(a, stats[:, :1, None], 2*stats[:, 1:2, None], 1, lambda: None), [])
        zero = np.zeros((93, 131), dtype='f')
        den, _ = run_noisex(zero, self.np)
        np.testing.assert_array_equal(den, zero)

    def test_saturated_plateau_and_rgb_hue(self):
        y, x = np.ogrid[-80:81, -80:81]
        v = np.minimum(1., 20*np.exp(-(x*x+y*y)/250)).astype('f')
        stars = np.stack((v, .9*v, .8*v))
        gain = contraction(stars)
        out = compose(np.zeros_like(stars), stars, gain, 1.)
        self.assertGreaterEqual(out[0, 80, 80], out[0].max()-1e-7)
        np.testing.assert_allclose(out[1], .9*out[0], atol=1.e-7)
        np.testing.assert_allclose(out[2], .8*out[0], atol=1.e-7)
        bg = np.full_like(stars, .15)
        np.testing.assert_allclose(compose(bg, stars, gain, 0., True), bg+(1-bg)*stars)

    def test_saturated_halo_has_no_negative_bowl(self):
        y, x = np.ogrid[-218:219, -218:219]
        rr = (x*x+y*y).astype('f')
        rng = np.random.default_rng(94)
        raw = .015 + rng.normal(0., .0003, rr.shape)
        raw += 3*np.exp(-rr/130) + .028*np.exp(-rr/4600)
        raw = np.clip(raw, 0, 1).astype('f')
        sky, stars, meta = run_starx(raw, self.sp)
        self.assertGreater(meta['halo_profiles'], 0)
        self.assertLess(sky[218, 218], .024)
        self.assertGreater(np.percentile(sky[rr<1.e4], 1), .012)
        self.assertGreater(stars[218, 218], .96)

    def test_overlapping_halo_profiles_are_not_subtracted_twice(self):
        radii = np.array([0, 8, 20], dtype='f')
        profile = np.array([[1, .5, 0]], dtype='f')
        pair = [(24, cx, radii, profile, 9) for cx in (16, 32)]
        wings = _render(pair, (1, 48, 48), 0, 0)
        self.assertAlmostEqual(wings[0, 24, 24], .5)
        np.testing.assert_array_equal(wings[:, 16:32, 16:32],
                                      _render(pair, (1, 16, 16), 16, 16))

    def test_stack_saturation_below_nominal_white(self):
        y, x = np.ogrid[-200:201, -200:201]
        r = np.hypot(y, x)
        # A calibrated stack can have a plateau below 0.95. A diffuse
        # maximum with the same half width must not pass the same test.
        zero = np.array([[[.004]]], dtype='f')
        unit = np.array([[[.0003]]], dtype='f')
        for peak, expected in ((.88/(1+(r/12)**8), 1),
                               (.88*np.exp(-np.log(2)*(r/12)**2), 0)):
            raw = zero + peak.astype('f')
            profiles = _wings(raw, zero, unit, .85, lambda: None)
            self.assertEqual(len(profiles), expected)

    def test_mono_faint_star_wings_and_offset_reflection(self):
        from sc_astro_siril.field_aureole import balance_mono_wings
        y, x = np.ogrid[-310:311, -310:311]
        r = np.hypot(y, x)
        sigma = .00015
        sky = .004 + sigma*np.random.default_rng(324).normal(size=r.shape)
        star = (.7*np.exp(-r*r/45)).astype('f')
        disk = .45*sigma*np.clip((165-np.hypot(y+12, x-8))/24, 0, 1)
        data = (sky+star+disk).astype('f')
        layer = star.copy()
        balance_mono_wings(data, layer, [(310, 310, None, None, 29)],
                           sigma, .85, lambda: None)
        corrected = data-layer
        inside = r<112
        self.assertLess(abs(np.mean(corrected[inside]-sky[inside])), .09*sigma)
        self.assertTrue(np.all((layer >= 0) & (data >= layer)))
        data = (sky+star).astype('f')
        ring = (r>=17) & (r<26)
        layer = star + .46*sigma*ring
        balance_mono_wings(data, layer, [(310, 310, None, None, 12)],
                           sigma, .85, lambda: None)
        self.assertLess(abs(np.mean((data-layer-sky)[ring])), .15*sigma)
        self.assertTrue(np.all(layer >= 0))

    def test_hidden_core_keeps_surrounding_texture_and_gradient(self):
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(235)
        y, x = np.ogrid[-385:386, -385:386]
        r = np.hypot(y, x)
        u = r/64
        fine = rng.normal(size=u.shape).astype('f')
        medium = gaussian_filter(rng.normal(size=u.shape).astype('f'), 10)
        medium *= .000032/medium.std()
        sky = (.012 + x*3e-7 + fine*.00018 + medium).astype('f')[None]
        star = (1.8*np.exp(-r*r/480) + .008*np.exp(-r*r/12200)).astype('f')
        data = (sky+star).clip(0, 1)
        layers = data-sky
        # Mimic a featureless patch with a residual dark ring after PSF fitting.
        layers[0, u<1.3] = data[0, u<1.3]-.011
        _repair_cores(data, layers, [(385, 385, None, None, 64)],
                      np.array([[[.00036]]], dtype='f'), lambda: None)
        out = (data-layers)[0]
        inside = u < 1
        surrounding = (u > 3.2) & (u < 4.8)
        self.assertLess(abs(np.median(out[inside])-.012), .00008)
        for band in (out-gaussian_filter(out, 2),
                     gaussian_filter(out, 4)-gaussian_filter(out, 16)):
            ratio = band[inside].std()/band[surrounding].std()
            self.assertGreater(ratio, .50)
            self.assertLess(ratio, 1.65)
        self.assertGreater(out[x.repeat(len(y), axis=0)>160].mean(),
                           out[x.repeat(len(y), axis=0)<-160].mean())
        for strength in (0., .75, 1.):
            result = compose(out[None], layers, contraction(layers), strength)
            self.assertTrue(np.all(result >= out))
            self.assertTrue(np.all(result <= data+1.e-7))

    def test_extended_wing_never_darkens_a_quiet_transition(self):
        from sc_astro_siril.field_aureole import _limit_annular_deficit
        y, x = np.ogrid[-316:317, -316:317]
        r = np.hypot(y, x)
        sigma = .00013
        sky = (.002 + x*1e-7).astype('f')
        halo = (.001*np.exp(-(r/156)**2)).astype('f')
        raw = sky+halo
        layer = halo+(.26*sigma*np.exp(-((r-170)/36)**2)).astype('f')
        original = layer.copy()
        _limit_annular_deficit(raw, layer, 316., 316., 57., sigma)
        outer = (r>145) & (r<185)
        self.assertLess(abs(np.mean((raw-layer-sky)[outer])), .048*sigma)
        self.assertTrue(np.all((layer<=original) & (layer>=0)))
        # No circular flattening on a filament passing through the same star.
        layered = original.copy()
        _limit_annular_deficit(raw + x*2.e-6, layered, 316., 316., 57., sigma)
        np.testing.assert_array_equal(layered, original)

    def test_chroma_only(self):
        a = field(3)
        weights = np.array([.2126, .7152, .0722])[:, None, None]
        den, _ = run_noisex(a, replace(self.np, denoise=0., chroma_denoise=.9))
        np.testing.assert_allclose((a*weights).sum(0), (den*weights).sum(0), atol=1.e-7)
        self.assertGreater(float(np.std(a-den)), .00001)

    def test_suffix_routing(self):
        sp = replace(self.sp, recombine=True, shrink_strength=.41, generate_stars=False)
        jobs = build_batch_plan([Path('sample_Ha.fit'), Path('test_OIII.fit')],
                                Path('out'), stages=('sxt', 'nxt'), uniform_sxt=sp)
        for job in jobs:
            self.assertTrue(job.sxt_params.recombine)
            self.assertEqual(job.sxt_params.shrink_strength, .41)
            self.assertIsNone(job.stars_output_path)

    def test_batch_can_recompose_without_exporting_stars(self):
        from astropy.io import fits
        with TemporaryDirectory() as folder:
            path = Path(folder)/'sample_Ha.fit'
            a = field()
            fits.writeto(path, a)
            sp = replace(self.sp, recombine=True, generate_stars=False, shrink_strength=.75)
            jobs = build_batch_plan([path], Path(folder)/'out', ('sxt', 'nxt'),
                                    route_by_suffix=False, use_gpu=False,
                                    uniform_sxt=sp, uniform_nxt=self.np)
            execute_batch_jobs(jobs)
            sky, s, _ = run_starx(a, self.sp)
            clean, _ = run_noisex(sky, self.np)
            expected, _ = recompose_image(clean, s, sp)
            np.testing.assert_allclose(fits.getdata(jobs[0].output_path), expected, atol=1e-7)
            self.assertFalse(list((Path(folder)/'out').glob('stars*')))

    def test_onnx(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("ONNX Runtime is not installed")
        a = field()
        with patch('sc_astro_siril.processors._try_import_torch', return_value=None):
            out, meta = run_noisex(a, self.np)
        self.assertEqual(meta['backend'], 'onnx')
        ref, _ = run_noisex(a, self.np)
        np.testing.assert_allclose(out, ref, atol=3e-6)


class TestStudioRecompose(unittest.TestCase):
    def test_slider_reuses_roi_and_full_apply_agrees(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtTest import QTest
        from astropy.io import fits
        import sc_astro_siril.studio_ui as ui

        app = QApplication.instance() or QApplication([])
        app.setQuitOnLastWindowClosed(False)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'sample.fit'
            fits.writeto(path, field(3))
            ui.launch_nebula_glass_studio(initial_tab=1, single_instance=False,
                                          standalone_fits_path=str(path))
            win = ui._ACTIVE_STUDIO_WINDOW
            errors = []
            win._on_worker_failed = lambda msg, tb: errors.append(msg+tb)

            def wait():
                self.assertTrue(win._worker.wait(30000))
                app.processEvents()
                self.assertEqual(errors, [])

            try:
                p = win.sxt_panel
                self.assertEqual(win._active_stages(), ['sxt'])
                win._switch_tab(3)
                win.chk_pipe_bxt.setChecked(False)
                win.chk_pipe_sxt.setChecked(True)
                win.chk_pipe_nxt.setChecked(True)
                p.chk_generate_stars.setChecked(False)
                p.chk_use_gpu.setChecked(False)
                win._on_preview_clicked()
                wait()
                worker = win._worker
                sky = win.viewport._raw_after.copy()
                win.pipe_recombine.setChecked(True)
                p.row_shrink.slider.setValue(0)
                QTest.qWait(120)
                full = win.viewport._raw_after.copy()
                win.pipe_shrink.slider.setValue(74)
                self.assertAlmostEqual(p.row_shrink.value(), .74)
                QTest.qWait(120)
                preview = win.viewport._raw_after.copy()
                self.assertIs(worker, win._worker)
                self.assertLess(sky.mean(), preview.mean())
                self.assertLess(preview.mean(), full.mean())
                win._on_apply_clicked()
                for _ in range(3):
                    wait()
                self.assertEqual(win._pipeline_stages_run, ['sxt', 'nxt', 'compose'])
                self.assertIsNone(win._pending_layer)
                self.assertIsNone(win._star_preview)
                np.testing.assert_allclose(preview, win.orig_pixels, atol=1.e-7)
                self.assertTrue(Path(win._last_saved_path).name.endswith('_recombined.fit'))
            finally:
                win.close()
