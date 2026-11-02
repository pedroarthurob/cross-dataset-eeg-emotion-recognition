import argparse
import contextlib
import io
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from reproduction_runtime import ExperimentRun


def config(resume=False):
    return argparse.Namespace(resume=resume, direction='seed-to-deap', seed=8,
                              adapt_classifiers='original', pretrain_epochs=20, cluster_epochs=10,
                              adapt_epochs=10, selection_rounds=5, entropy_threshold=0.9)


class ReproductionRuntimeTests(unittest.TestCase):
    def make_models(self):
        models = [torch.nn.Linear(2, 2) for _ in range(3)]
        return models, [torch.optim.Adam(model.parameters(), lr=0.001) for model in models]

    def step(self, models, optimizers):
        inputs = torch.randn(4, 2)
        for optimizer in optimizers:
            optimizer.zero_grad()
        sum(model(inputs).square().mean() for model in models).backward()
        for optimizer in optimizers:
            optimizer.step()

    def test_resume_replays_rng_and_optimizer_continuation(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            torch.manual_seed(13); np.random.seed(13); random.seed(13)
            models, optimizers = self.make_models()
            run = ExperimentRun(temporary, config(), models, optimizers)
            self.step(models, optimizers)
            run.save('adaptation', 1, {'round': 2, 'selection_done': True,
                                     'selection_centers_s': np.ones((2, 64)),
                                     'selected_batches': [np.ones((3, 160, 1))]})
            expected_python, expected_numpy = random.random(), np.random.rand()
            self.step(models, optimizers)
            expected = [{key: value.detach().clone() for key, value in model.state_dict().items()} for model in models]
            restored_models, restored_optimizers = self.make_models()
            restored = ExperimentRun(temporary, config(True), restored_models, restored_optimizers)
            self.assertEqual(restored.stage, 'adaptation')
            self.assertEqual(restored.next_epoch, 1)
            self.assertEqual(restored.state['round'], 2)
            self.assertEqual(len(restored.state['selected_batches'][0]), 3)
            self.assertEqual(random.random(), expected_python)
            self.assertEqual(np.random.rand(), expected_numpy)
            self.step(restored_models, restored_optimizers)
            for model, state in zip(restored_models, expected):
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, state[name], rtol=0, atol=0)

    def test_failed_checkpoint_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            models, optimizers = self.make_models()
            run = ExperimentRun(temporary, config(), models, optimizers)
            previous = (Path(temporary) / 'latest.pt').read_bytes()
            with patch('reproduction_runtime.torch.save', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    run.save('pretraining', 1, {})
            self.assertEqual((Path(temporary) / 'latest.pt').read_bytes(), previous)
            self.assertEqual(run.next_epoch, 0)

    def test_real_target_gradient_is_required_for_confirmation(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            models, optimizers = self.make_models()
            run = ExperimentRun(temporary, config(), models, optimizers)
            source = torch.tensor(2.0, requires_grad=True)
            target = torch.ones(2, requires_grad=True)
            run.record_loss('adaptation', source.square(), target_features=target, confident_target=1)
            self.assertFalse(run.target_gradient_confirmed)
            loss = source.square() + target.square().sum()
            run.record_loss('adaptation', loss, target_features=target, confident_target=1)
            self.assertTrue(run.target_gradient_confirmed)
            loss.backward()
            torch.testing.assert_close(target.grad, torch.full((2,), 2.0))


if __name__ == '__main__':
    unittest.main()
