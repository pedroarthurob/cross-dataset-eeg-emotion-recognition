import copy
import random
import unittest

import numpy as np
import torch

from audit_diagnostics import preserve_state, score_arrays
from model import Model


class AuditIsolationTests(unittest.TestCase):
    def test_exception_restores_buffers_mixed_modes_and_random_states(self):
        network = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3))
        network.train(); network[0].eval()
        before = copy.deepcopy(network.state_dict())
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        python_rng = random.getstate()
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with preserve_state([network]):
                network(torch.randn(10, 3))
                network.eval(); np.random.random(); random.random()
                raise RuntimeError('deliberate')
        for key, tensor in before.items():
            torch.testing.assert_close(network.state_dict()[key], tensor, rtol=0, atol=0)
        self.assertTrue(network.training); self.assertFalse(network[0].training)
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        np.testing.assert_equal(numpy_rng, np.random.get_state())
        self.assertEqual(python_rng, random.getstate())

    def test_scoring_with_batch_statistics_preserves_model_and_tail(self):
        previous = torch.get_num_threads(); torch.set_num_threads(2)
        try:
            model = Model()
            networks = [model.Generator(), model.Classifier(2), model.Classifier(2)]
            states = [copy.deepcopy(n.state_dict()) for n in networks]
            x = np.random.default_rng(8).normal(size=(129, 160)).astype(np.float32)
            y = np.arange(129) % 2
            metrics = score_arrays(networks, x, y, batch_statistics=True, shuffle=True)
            self.assertEqual(metrics['samples'], 129)
            self.assertEqual(sum(map(sum, metrics['confusion_matrix'])), 129)
            for network, state in zip(networks, states):
                for key, tensor in state.items():
                    torch.testing.assert_close(network.state_dict()[key], tensor, rtol=0, atol=0)
                self.assertTrue(network.training)
        finally:
            torch.set_num_threads(previous)
