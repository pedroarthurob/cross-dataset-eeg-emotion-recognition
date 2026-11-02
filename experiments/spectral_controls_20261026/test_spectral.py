import unittest
import numpy as np
import torch
from run import conventional, split_subjects, upstream_psd

class SpectralTests(unittest.TestCase):
    def test_sinusoid_band_and_density(self):
        t=np.arange(256)/128
        x=np.sin(2*np.pi*10*t)[None,None,:]
        bands=conventional(x)[0]
        self.assertEqual(int(bands.argmax()),2)
        # 12 bins of .5 Hz in alpha; mean density = .5 total power / 6 Hz.
        self.assertAlmostEqual(float(bands[2]),.5/6,places=6)

    def test_second_half_is_used(self):
        a=np.zeros((1,1,256)); b=a.copy(); b[...,180]=1
        self.assertGreater(conventional(b).sum(),conventional(a).sum())
        np.testing.assert_array_equal(upstream_psd(torch.tensor(a),128),upstream_psd(torch.tensor(b),128))

    def test_dc_invariance_and_power_scaling(self):
        x=np.random.RandomState(1).normal(size=(4,32,256))
        np.testing.assert_allclose(conventional(x+100),conventional(x),rtol=1e-6)
        np.testing.assert_allclose(conventional(3*x),9*conventional(x),rtol=1e-6)

    def test_split_is_disjoint_and_complete(self):
        for seed in [20261026,20261027,20261028]:
            s=split_subjects(seed); sets=[set(v) for v in s.values()]
            self.assertEqual([len(v) for v in sets],[6,6,20])
            self.assertEqual(len(set.union(*sets)),32)
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])

if __name__=='__main__':unittest.main()
