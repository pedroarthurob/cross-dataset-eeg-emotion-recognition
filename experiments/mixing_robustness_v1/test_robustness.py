"""Synthetic CPU checks for the exploratory extension; no EEG fitting."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('robustness_runner', HERE / 'run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
torch.set_num_threads(1)
SOURCE = json.loads((runner.ROOT / 'experiments/main_comparison_v2/splits.json').read_text())


def toy(prefix, n):
    return (np.random.RandomState(12).normal(size=(n, 160)).astype('float32'),
            np.arange(n) % 2, np.array([prefix + str(i % 2) for i in range(n)]), np.arange(n))


class RobustnessTests(unittest.TestCase):
    def test_partitions_are_new_reproducible_and_exclude_test(self):
        partitions = runner.make_splits(SOURCE)
        self.assertEqual(partitions, runner.make_splits(SOURCE))
        runner.validate_splits(partitions, SOURCE)
        broken = copy.deepcopy(partitions)
        broken[0]['datasets']['DEAP'][0]['train'][0] = SOURCE['DEAP']['test'][0]
        with self.assertRaises(AssertionError):
            runner.validate_splits(broken, SOURCE)

    def test_108_unique_jobs(self):
        p = {'conditions': runner.CONDITIONS, 'learning_rates': [.001, .0003], 'initialization_seeds': [8, 18]}
        jobs = list(runner.jobs(p, runner.make_splits(SOURCE)))
        self.assertEqual(len(jobs), 108)
        self.assertEqual(len({str(runner.job_path(j)) for j in jobs}), 108)

    def test_equal_budgets_and_label_blind_rows(self):
        data = {'DEAP': toy('DEAP:tr', 30), 'SEED': toy('SEED:tr', 40)}
        swapped = {d: (x, 1-y, g, rows) for d, (x, y, g, rows) in data.items()}
        for condition in runner.CONDITIONS:
            a = runner.original.training_pool(data, condition, 10)
            b = runner.original.training_pool(swapped, condition, 10)
            self.assertEqual(len(a[1]), 30)
            np.testing.assert_array_equal(a[2], b[2])
            np.testing.assert_array_equal(a[3], b[3])
            if condition == 'mixed_equal':
                self.assertEqual(sum(np.char.startswith(a[2], 'DEAP:')), 15)

    def test_evaluation_loss_uses_training_weights(self):
        loss = runner.evaluation_loss(np.zeros((3, 2)), np.array([0, 0, 1]), np.array([.75, 1.5]))
        self.assertAlmostEqual(loss, np.log(2))

    def test_fit_deterministic_resume_scaler_and_artifact_integrity(self):
        train, va = toy('DEAP:train', 32), toy('SEED:val', 16)
        va = (va[0] + 100, *va[1:])
        job = {'seed': 8, 'learning_rate': .001}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            a, b = Path(directory) / 'a', Path(directory) / 'b'
            first = runner.fit(a, job, train, va, 'test-design', epochs=2, device='cpu')
            second = runner.fit(b, job, train, va, 'test-design', epochs=2, device='cpu')
            self.assertEqual(first['history'], second['history'])
            self.assertEqual(first, runner.fit(a, job, train, va, 'test-design', epochs=2, device='cpu'))
            scaler = joblib.load(a / 'scaler.joblib')
            np.testing.assert_allclose(scaler.mean_, train[0].mean(axis=0, dtype='float64'))
            self.assertEqual(len(first['history']), 2)
            self.assertEqual(set(first['history'][0]['validation']), set(va[2]))
            with self.assertRaises(AssertionError):
                runner.fit(a, job, train, va, 'changed-design', epochs=2, device='cpu')
            (a / 'model.pt').write_bytes(b'changed')
            with self.assertRaises(AssertionError):
                runner.fit(a, job, train, va, 'test-design', epochs=2, device='cpu')

    def test_summary_pairs_people_and_seeds_at_fixed_epoch(self):
        p = {'conditions': runner.CONDITIONS, 'learning_rates': [.001, .0003], 'initialization_seeds': [8, 18]}
        splits = runner.make_splits(SOURCE)
        records = []
        for job in runner.jobs(p, splits):
            values = {}
            for d, folds in splits[job['repeat']]['datasets'].items():
                for person in folds[job['fold']]['validation']:
                    value = .5 + (.02 if job['condition'] == 'mixed_equal' else 0) + (.01 if job['seed'] == 18 else 0)
                    values[d + ':' + person] = dict(balanced_accuracy=value, accuracy=value, macro_f1=value)
            records.append({'job': job, 'history': [{'validation': {}}] * 29 + [{'validation': values}]})
        with tempfile.TemporaryDirectory() as directory, patch.object(runner, 'OUT', Path(directory)), \
                patch.object(runner, 'verify_completed', return_value=records), contextlib.redirect_stdout(io.StringIO()):
            (Path(directory) / 'completed-lock.json').write_text('{}')
            runner.summarize(p, splits)
            results = json.loads((Path(directory) / 'results.json').read_text())
            self.assertEqual(len(results['participants']), 684)
            self.assertEqual(len(results['summaries']), 36)
            for c in results['contrasts']:
                self.assertAlmostEqual(c['difference'], .02)
                self.assertEqual(c['n_people'], 26 if c['dataset'] == 'DEAP' else 12)
                self.assertEqual(c['improved'], c['n_people'])


if __name__ == '__main__':
    unittest.main()
