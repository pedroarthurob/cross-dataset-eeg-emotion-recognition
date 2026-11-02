import unittest

import numpy as np
import torch

from adaptation_check import target_batches, target_gradient_norm


class AdaptationDiagnosticsTests(unittest.TestCase):
    def test_partial_batches_preserve_selected_examples_and_order(self):
        for count in (2, 61, 63, 64, 65, 127, 129):
            with self.subTest(count=count):
                samples = np.arange(count * 3).reshape(count, 3)
                batches = target_batches(samples, 64)
                self.assertTrue(all(len(batch) >= 2 for batch in batches))
                np.testing.assert_array_equal(np.concatenate(batches), samples)

    def test_empty_and_singleton_selections_do_not_reach_batchnorm(self):
        for count in (0, 1):
            self.assertEqual(target_batches(np.zeros((count, 160, 1)), 64), [])

    def test_source_only_loss_does_not_count_as_target_adaptation(self):
        source = torch.tensor(2.0, requires_grad=True)
        target = torch.tensor([1.0, 3.0], requires_grad=True)
        self.assertEqual(target_gradient_norm(source.square(), target), 0)
        loss = source.square() + target.square().sum()
        self.assertGreater(target_gradient_norm(loss, target), 0)
        loss.backward()
        torch.testing.assert_close(target.grad, torch.tensor([2.0, 6.0]))

    def test_nonfinite_target_gradient_is_rejected(self):
        target = torch.tensor([0.0], requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, 'Gradiente DEAP não finito'):
            target_gradient_norm(target.sqrt().sum(), target)


if __name__ == '__main__':
    unittest.main()
