"""Regression checks for the linear IC434 recipe."""
import unittest

import numpy as np
import torch

from sc_astro_siril.field_halo import residual_halos
from sc_astro_siril.field_optics import wings
from sc_astro_siril.field_refine import fill, refine
from sc_astro_siril.field_rgb import FieldNet
from sc_astro_siril.ic434 import reduce_flux
from sc_astro_siril.ic434_mono import post_mono


class FieldTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_halo_is_not_a_core(self):
        y, x = np.ogrid[-160:161, -160:161]
        r2 = y*y+x*x
        sky = np.broadcast_to(4*np.exp(-r2/9500), (3,321,321)).copy().astype('f')
        profile, core, sources = wings(sky)
        self.assertFalse(sources)
        self.assertEqual(float(core.max()+profile.max()), 0)
        sky[:, r2 < 25] += 560.
        profile, core, sources = wings(sky)
        self.assertEqual(len(sources), 1)
        self.assertLess(np.count_nonzero(core), 3500)
        self.assertTrue(np.isfinite(residual_halos(sky.copy(), sources)).all())

    def test_no_flat_sky_bias(self):
        sky = np.full((3,173,257), .7321, dtype='f')
        d, s = refine(sky, sky, np.zeros_like(sky), np.zeros(sky.shape[1:], 'f'), 'cpu', 128)
        np.testing.assert_allclose(d, sky, atol=1e-5)
        self.assertTrue((s == 0).all())

    def test_constant_extension_and_network_shape(self):
        w = torch.ones((1,256,256))
        w[:,64:192,64:192] = 0
        bg = fill(torch.ones((3,256,256)), w)
        self.assertLess(float((bg-1).abs().max()), 1e-5)
        with torch.no_grad():
            self.assertEqual(FieldNet()(bg[None]).shape, (1,3,256,256))

    def test_shrink_shared_gain_and_no_square_undershoot(self):
        grid = torch.arange(-32,33)
        r2 = grid[:,None]**2+grid[None,:]**2
        y = (2+300*torch.exp(-.25*r2))[None]
        y = torch.cat((y, torch.zeros_like(y)), dim=2)
        f = reduce_flux(y)
        self.assertTrue(torch.isfinite(f).all())
        self.assertTrue(((f > 0) & (f < 1)).all())
        self.assertGreater(f[0,32,32], f[0,32,36])
        self.assertGreaterEqual(float(f.min()), .045)
        self.assertAlmostEqual(float(f[0,32,36]),float(f[0,36,32]),places=5)

    def test_zero_sample_in_mono(self):
        a = np.random.default_rng(3).normal(.004,1e-4,(257,319)).astype('f')
        a[0,26] = 0
        for q in post_mono(a,a,a,'cpu'):
            self.assertEqual(q[0,26], 0.)
            self.assertTrue(np.isfinite(q).all())


if __name__ == '__main__':
    unittest.main()
