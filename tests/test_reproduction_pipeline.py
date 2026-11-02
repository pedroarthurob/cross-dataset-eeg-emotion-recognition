"""Exercise the real phase control and interrupted-resume path on tiny CPU fixtures."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from reproduction_runtime import ExperimentRun


class FakeClusters:
    def get_source_centers(self, *args):
        return np.stack([np.ones(64), np.full(64, 2)])

    def get_mean_dist(self, *args):
        return np.array(1000.), 0., np.array(1000.), np.full(2, 1000.), np.ones(2)

    def get_target_centers(self, *args):
        return self.get_source_centers()


class PipelineResumeTests(unittest.TestCase):
    def execute(self, directory, resume=False, interrupt=False, interrupt_stage='adaptation',
                classifiers='original', direction='seed-to-deap', tta_input='legacy'):
        generator = np.random.default_rng(12)
        features = generator.normal(size=(384, 160)).astype(np.float32)
        labels = np.tile([0, 1], 192).astype(np.int64).reshape(-1, 1)
        def load(*args):
            return features.copy(), features.copy(), labels.copy()
        original_to = torch.Tensor.to
        def cpu_to(tensor, *args, **kwargs):
            arguments = list(args)
            if arguments and str(arguments[0]).startswith('cuda'):
                arguments[0] = 'cpu'
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return original_to(tensor, *arguments, **kwargs)
        original_save = ExperimentRun.save
        evidence = {}
        def save(run, stage, epoch, state):
            original_save(run, stage, epoch, state)
            if stage == 'adaptation' and state.get('round') == 0:
                key = 'after_c2' if state.get('selection_done') else 'before_c2'
                evidence[key] = run.networks[2].fc1.weight.detach().clone()
            if interrupt and stage == interrupt_stage and epoch == 1:
                raise KeyboardInterrupt()
        command = ['main.py', '--reproduction-run', '--run-dir', str(directory),
                   '--pretrain-epochs', '1', '--cluster-epochs', '1', '--adapt-epochs', '1',
                   '--selection-rounds', '1', '--adapt-classifiers', classifiers, '--direction', direction]
        command.extend(['--seed-tta-input', tta_input])
        if resume:
            command.append('--resume')
        old_hook = sys.excepthook
        try:
            with patch.object(sys, 'argv', command), patch.object(torch.Tensor, 'to', cpu_to), \
                 patch.object(torch.Tensor, 'cuda', lambda tensor, *args, **kwargs: tensor), \
                 patch('load_data.Load_Data.load_P_SEED', side_effect=load), \
                 patch('load_data.Load_Data.load_P_DEAP', side_effect=load), \
                 patch('compute_clusters.Compute_Clusters', FakeClusters), \
                 patch('audit_seed_tta.cache_filtered_windows') as filtered_cache, \
                 patch.object(ExperimentRun, 'save', save), \
                 patch('transfer_evaluation.evaluate_dataset', return_value={
                     'with_pc_tta': {'accuracy': 0.5}, 'subject_mean_accuracy': 0.5}) as evaluation, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                if interrupt:
                    with self.assertRaises(KeyboardInterrupt):
                        runpy.run_path('main.py', run_name='__main__')
                else:
                    with self.assertRaises(SystemExit) as completion:
                        runpy.run_path('main.py', run_name='__main__')
                    self.assertEqual(completion.exception.code, 0)
        finally:
            sys.excepthook = old_hook
        evidence['evaluation_dataset'] = evaluation.call_args.args[1] if evaluation.called else None
        evidence['evaluation_options'] = evaluation.call_args.kwargs if evaluation.called else {}
        evidence['filtered_cache_called'] = filtered_cache.called
        return evidence

    def test_filtered_seed_cache_is_used_only_for_seed_target(self):
        previous_threads = torch.get_num_threads(); torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                seed = self.execute(root/'seed', direction='deap-to-seed', tta_input='filtered')
                self.assertTrue(seed['filtered_cache_called'])
                self.assertEqual(seed['evaluation_options']['raw_directory'], root/'seed'/'filtered-seed-signals')
                deap = self.execute(root/'deap', direction='seed-to-deap', tta_input='filtered')
                self.assertFalse(deap['filtered_cache_called'])
                self.assertNotIn('raw_directory', deap['evaluation_options'])
        finally:
            torch.set_num_threads(previous_threads)

    def test_all_phases_and_resume_after_adaptation_epoch(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                evidence = self.execute(root / 'continuous')
                torch.testing.assert_close(evidence['before_c2'], evidence['after_c2'], rtol=0, atol=0)
                continuous = torch.load(root / 'continuous' / 'latest.pt', weights_only=False)
                for stage in ('pretraining', 'source_clustering', 'adaptation'):
                    with self.subTest(stage=stage):
                        directory = root / stage
                        self.execute(directory, interrupt=True, interrupt_stage=stage)
                        interrupted = torch.load(directory / 'latest.pt', weights_only=False)
                        self.assertEqual(interrupted['stage'], stage)
                        self.assertEqual(interrupted['next_epoch'], 1)
                        self.execute(directory, resume=True)
                        resumed = torch.load(directory / 'latest.pt', weights_only=False)
                        self.assertEqual(resumed['stage'], 'complete')
                        self.assertEqual(continuous['steps'], resumed['steps'])
                        self.assertEqual(resumed['steps']['adaptation'], 6)
                        for name in ('G', 'C1', 'C2'):
                            for key, value in continuous['models'][name].items():
                                torch.testing.assert_close(value, resumed['models'][name][key], rtol=0, atol=0)
                        self.assertEqual(json.loads((directory / 'results.json').read_text())['protocol'],
                                         'transductive_all_target_subjects')
                both = self.execute(root / 'both', classifiers='both', direction='deap-to-seed')
                self.assertFalse(torch.equal(both['before_c2'], both['after_c2']))
                self.assertEqual(both['evaluation_dataset'], 'SEED')
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
