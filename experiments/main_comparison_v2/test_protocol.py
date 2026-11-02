"""Fast synthetic checks only; no EEG training and no GPU workload."""
import unittest
import tempfile
from pathlib import Path
import joblib
import numpy as np
from prepare import splits
from run import sample_ids, training_pool, selection_score, decisions, metric, fit, prediction, bootstrap_delta


def toy(name, n):
    return (np.arange(n*2).reshape(n, 2), np.arange(n)%2,
            np.array([name+':'+str(i%3) for i in range(n)]), np.arange(n))


class ProtocolTests(unittest.TestCase):
    def test_no_participant_leakage(self):
        for data in splits().values():
            self.assertFalse(set(data['test']) & set(data['development']))
            seen = []
            for fold in data['folds']:
                self.assertFalse(set(fold['train']) & set(fold['validation']))
                self.assertFalse(set(fold['train'] + fold['validation']) & set(data['test']))
                seen.extend(fold['validation'])
            self.assertCountEqual(seen, data['development'])

    def test_sample_unique_reproducible(self):
        groups = toy('DEAP', 21)[2]
        a = sample_ids(groups, 10, 12)
        np.testing.assert_array_equal(a, sample_ids(groups, 10, 12))
        self.assertEqual(len(set(a)), 10)
        counts = np.unique(groups[a], return_counts=True)[1]
        self.assertLessEqual(counts.max()-counts.min(), 1)

    def test_equal_budget_and_label_blind_sampling(self):
        data = {'DEAP': toy('DEAP', 21), 'SEED': toy('SEED', 30)}
        for condition in ['deap_equal', 'seed_equal', 'mixed_equal']:
            v = training_pool(data, condition, 7)
            self.assertEqual(len(v[1]), 20)
            altered = {d: (x, 1-y, g, r) for d, (x,y,g,r) in data.items()}
            other = training_pool(altered, condition, 7)
            np.testing.assert_array_equal(v[2], other[2])
            np.testing.assert_array_equal(v[3], other[3])
        mixed = training_pool(data, 'mixed_equal', 7)
        self.assertEqual(sum(np.char.startswith(mixed[2], 'DEAP:')), 10)

    def test_full_pool(self):
        data = {'DEAP': toy('DEAP', 21), 'SEED': toy('SEED', 30)}
        self.assertEqual(len(training_pool(data, 'mixed_full', 7)[1]), 51)

    def test_selection_weights_people_then_datasets(self):
        records = [{'DEAP:1': {'balanced_accuracy': 1}, 'DEAP:2': {'balanced_accuracy': 0}},
                   {'DEAP:3': {'balanced_accuracy': 0}, 'SEED:1': {'balanced_accuracy': 1}}]
        self.assertAlmostEqual(selection_score(records), (1/3+1)/2)

    def test_ties_negative(self):
        np.testing.assert_array_equal(decisions(np.array([-1., 0., 1.])), [0,0,1])
        np.testing.assert_array_equal(decisions(np.array([[.5,.5], [.1,.9]])), [0,1])

    def test_single_class_ba_absent(self):
        self.assertIsNone(metric(np.array([0,0]), np.array([0,1]))['balanced_accuracy'])

    def test_bootstrap_empty_and_constant(self):
        self.assertEqual(bootstrap_delta(np.array([])), (None, None))
        estimate, interval = bootstrap_delta(np.array([.1, .1, .1]))
        self.assertAlmostEqual(estimate, .1)
        np.testing.assert_allclose(interval, [.1, .1])

    def test_cpu_fit_resume_and_scaler_train_only(self):
        train = toy('DEAP', 24)
        va = toy('SEED', 12)
        va = (va[0]+10000, *va[1:])
        specifications = [
            {'id': 'majority'},
            {'id': 'logistic', 'fixed': {'class_weight': 'balanced', 'max_iter': 1000}},
            {'id': 'linear_svm', 'fixed': {'class_weight': 'balanced', 'dual': 'auto', 'max_iter': 1000}},
            {'id': 'random_forest', 'fixed': {'n_estimators': 3, 'class_weight': 'balanced', 'n_jobs': 1}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            for spec in specifications:
                path = Path(directory) / spec['id']
                result = fit(path, spec, {}, 8, train, va)
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(result, fit(path, spec, {}, 8, train, va))
                scaler = joblib.load(path/'scaler.joblib')
                np.testing.assert_allclose(scaler.mean_, train[0].mean(0))
                model = joblib.load(path/'model.joblib')
                pred = decisions(prediction(model, scaler.transform(va[0]), spec['id']))
                self.assertEqual(len(pred), len(va[1]))


if __name__ == '__main__':
    unittest.main()
