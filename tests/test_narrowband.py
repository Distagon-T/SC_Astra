"""Contract tests for the independent linear mono denoiser."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sc_astro_siril.field_denoise import _clean_nb
from sc_astro_siril.processors import NoiseXParams, run_noisex


class TestNarrowband(unittest.TestCase):
    def setUp(self):
        self.p = NoiseXParams(adaptive=True, filter_override='OIII', use_gpu=False,
                              hot_pixel_rts_clean=False)
        self.rng = np.random.default_rng(52)
        self.a = self.rng.normal(.004, .00014, (131, 173)).astype('f')

    def test_filter_selection_and_bypass(self):
        for override, tag, mono, enabled, expected in (
            ('Auto', 'OIII', True, True, True),
            ('Auto', 'Broadband', True, True, False),
            ('SII', 'L', True, True, True),
            ('Narrowband', 'Broadband', True, True, True),
            ('Ha', 'Broadband', True, True, True),
            ('Auto', 'Ha', False, True, False),
            ('OIII', 'OIII', True, False, False),
            ('L', 'Ha', True, True, False),
        ):
            with self.subTest(override=override, tag=tag, mono=mono, enabled=enabled):
                a = self.a if mono else np.stack([self.a]*3)
                p = replace(self.p, filter_override=override, narrowband_model=enabled,
                            denoise=0., chroma_denoise=0.)
                out, info = run_noisex(a, p, fits_ctx=SimpleNamespace(filter_name=tag))
                self.assertEqual(info['model_version'], 'NarrowbandNet' if expected else 'FieldNet')
                np.testing.assert_array_equal(a, out)

    def test_shot_transform_is_reversible(self):
        v = self.rng.uniform(-6, 140, (1, 89, 143)).astype('f')
        for slope in (0., .003, .25):
            out = _clean_nb(v, slope, self.p, lambda x: x)
            np.testing.assert_allclose(out, v, rtol=4e-7, atol=1e-6)

    def test_tile_alignment_and_zero_mask(self):
        a = self.rng.normal(.004, .00014, (119, 625)).astype('f')
        a[:, :3] = 0
        ref, _ = run_noisex(a, replace(self.p, tile_size=768))
        out, _ = run_noisex(a, replace(self.p, tile_size=256))
        self.assertEqual(out.shape, a.shape)
        self.assertTrue(np.all(out[:, :3] == 0))
        np.testing.assert_allclose(out, ref, rtol=0, atol=5e-8)

    def test_faint_ridge_response(self):
        y, x = np.indices(self.a.shape)
        ridge = (.00018*np.exp(-.5*((y-68-8*np.sin(x/32))/3.)**2)).astype('f')
        stats = np.array([[.004, .00014, 0.]], dtype='f')
        ref, _ = run_noisex(self.a, self.p, field_stats=stats)
        out, _ = run_noisex(self.a+ridge, self.p, field_stats=stats)
        response = np.sum((out-ref)*ridge)/np.sum(ridge**2)
        self.assertGreater(response, .72)
        self.assertLess(response, 1.2)
        self.assertLess(ref.std(), .32*self.a.std())

    def test_onnx_mono(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest('ONNX Runtime unavailable')
        with patch('sc_astro_siril.processors._try_import_torch', return_value=None):
            out, info = run_noisex(self.a, self.p)
        self.assertEqual(info['backend'], 'onnx')
        ref, _ = run_noisex(self.a, self.p)
        np.testing.assert_allclose(out, ref, rtol=0, atol=5e-8)

