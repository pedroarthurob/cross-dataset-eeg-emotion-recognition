import unittest
from unittest.mock import patch

import numpy as np
import torch

from compute_clusters import Compute_Clusters


class Features(torch.nn.Module):
    def forward(self, inputs):
        return inputs.flatten(1)[:, :2]


class Classifier(torch.nn.Module):
    def forward(self, features):
        logits = torch.stack((-features[:, 0], features[:, 0]), dim=1)
        return logits.softmax(dim=1), logits


class ClusterStatisticsTests(unittest.TestCase):
    def run_statistics(self, labels):
        # Run legacy device transfers on CPU to exercise empty-class behavior.
        original_to = torch.Tensor.to
        def cpu_transfer(tensor, *args, **kwargs):
            if args and args[0] == 'cuda':
                return tensor
            return original_to(tensor, *args, **kwargs)
        data = np.zeros((6, 4, 160, 1), dtype=np.float32)
        data[:, :, 0, 0] = labels * 2 - 1
        centers = np.array([[-1, 0], [1, 0]], dtype=np.float32)
        with patch.object(torch.Tensor, 'to', cpu_transfer):
            return Compute_Clusters().get_mean_dist(
                Features(), Classifier(), Classifier(), data, labels, centers, 2)

    def test_missing_class_in_one_batch_uses_later_observations(self):
        labels = np.zeros((6, 4), dtype=np.int64)
        labels[1] = 1
        statistics = self.run_statistics(labels)
        for value in statistics:
            self.assertTrue(np.isfinite(value).all())

    def test_globally_missing_class_has_explicit_error(self):
        with self.assertRaisesRegex(ValueError, 'faltam acertos em uma das classes'):
            self.run_statistics(np.zeros((6, 4), dtype=np.int64))


if __name__ == '__main__':
    unittest.main()
