"""Synthetic checks of participant isolation, sampling, layout, scaler and metrics."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location('fra_ger_logistic_runner', Path(__file__).with_name('run.py'))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ProtocolTests(unittest.TestCase):
    def data(self):
        rows = [(d, p, s, w) for d in runner.DATASETS for p in range(1, 9)
                for s in range(1, 4 if d == 'FRA' or p <= 4 else 3) for w in range(6)]
        return {'dataset': np.array([r[0] for r in rows]), 'person': np.array([r[1] for r in rows]),
                'session': np.array([r[2] for r in rows]), 'y': np.array([r[3] % 3 for r in rows]),
                'x': np.arange(len(rows) * 3).reshape(-1, 3).astype(float)}

    def test_people_and_all_sessions_stay_together(self):
        data = self.data()
        splits = runner.make_splits()
        runner.validate_splits(splits)
        coverage = np.zeros(len(data['y']))
        for fold in splits:
            test = runner.test_rows(data, fold)
            coverage[test] += 1
            for pool in runner.training_pools(data, fold).values():
                self.assertFalse(set(pool) & set(test))
            for d in runner.DATASETS:
                for p in fold['datasets'][d]['test']:
                    all_rows = np.flatnonzero((data['dataset'] == d) & (data['person'] == p))
                    self.assertTrue(set(all_rows) <= set(test))
        np.testing.assert_array_equal(coverage, 1)

    def test_equal_pools_are_deterministic_label_blind_and_no_replacement(self):
        data = self.data()
        fold = runner.make_splits()[0]
        pools = runner.training_pools(data, fold)
        data['y'] = np.arange(len(data['y'])) * 99
        replay = runner.training_pools(data, fold)
        for c in runner.CONDITIONS:
            np.testing.assert_array_equal(pools[c], replay[c])
            self.assertEqual(len(pools[c]), len(np.unique(pools[c])))
        n = len(pools['fra_equal'])
        self.assertEqual(n, len(pools['ger_equal']))
        self.assertEqual(n, len(pools['mixed_equal']))
        for d in runner.DATASETS:
            self.assertEqual(np.sum(data['dataset'][pools['mixed_equal']] == d), n // 2)

    def test_band_major_layout_and_contract(self):
        bands = {b: np.full((2, 62), i) for i, b in enumerate(runner.BANDS)}
        x = runner.assemble_bands(bands)
        self.assertEqual(x.shape, (2, 310))
        for i in range(5):
            np.testing.assert_array_equal(x[:, i * 62:(i + 1) * 62], i)
        bands['gamma'] = np.zeros((2, 61))
        with self.assertRaises(ValueError):
            runner.assemble_bands(bands)

    def test_scaler_and_weights_use_effective_training_only(self):
        data = self.data()
        fold = runner.make_splits()[0]
        rows = runner.training_pools(data, fold)['mixed_equal']
        held = runner.test_rows(data, fold)
        data['x'][held] = 1e12
        scaler = StandardScaler().fit(data['x'][rows])
        expected = data['x'][rows].mean(axis=0)
        np.testing.assert_allclose(scaler.mean_, expected)
        scaler.transform(data['x'][held])
        np.testing.assert_allclose(scaler.mean_, expected)
        self.assertEqual(runner.class_weights(np.array([0, 0, 0, 1, 2])), {0: 5/9, 1: 5/3, 2: 5/3})
        with self.assertRaises(ValueError):
            runner.class_weights(np.array([0, 1]))

    def test_metrics_fixed_classes_and_paired_bootstrap(self):
        y = np.array([0, 0, 0, 1, 2])
        result = runner.metrics(y, np.zeros(5, dtype=int))
        self.assertAlmostEqual(result['balanced_accuracy'], 1/3)
        self.assertAlmostEqual(result['accuracy'], 3/5)
        self.assertIsNone(runner.metrics(np.array([0, 1]), np.array([0, 0]))['balanced_accuracy'])
        delta, interval = runner.paired_bootstrap([0.1] * 8)
        self.assertAlmostEqual(delta, 0.1)
        np.testing.assert_allclose(interval, [0.1, 0.1])


if __name__ == '__main__':
    unittest.main()
