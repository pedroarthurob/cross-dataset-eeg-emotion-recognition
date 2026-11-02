import unittest
import numpy as np

from domain_alignment import DEAP_CHANNELS, SEED_SELECTED_CHANNELS, align_features, align_raw


class ChannelAlignmentTests(unittest.TestCase):
    def test_raw_and_all_five_bands_follow_the_same_anatomical_channel(self):
        # Encode channel identity independently of its position and band.
        identities = {name: i for i, name in enumerate(sorted(DEAP_CHANNELS))}
        raw = np.array([[[identities[c]] * 8 for c in SEED_SELECTED_CHANNELS]], dtype=np.float32)
        features = np.array([[[identities[c]*10 + band for band in range(5)]
                              for c in SEED_SELECTED_CHANNELS]], dtype=np.float32).reshape(1, 160)
        aligned_raw = align_raw(raw, 'deap')
        aligned_features = align_features(features, 'deap').reshape(1, 32, 5)
        for index, name in enumerate(DEAP_CHANNELS):
            np.testing.assert_equal(aligned_raw[0, index], identities[name])
            np.testing.assert_equal(aligned_features[0, index], identities[name]*10 + np.arange(5))
        np.testing.assert_equal(raw[0, 1], identities['FP2'])
        self.assertIs(align_features(features), features)
