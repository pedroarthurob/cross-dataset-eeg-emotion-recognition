import contextlib
import io
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import reproduce


class PreflightGateTests(unittest.TestCase):
    def test_stored_labels_must_match_raw_trials_not_only_valid_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'data' / 'DEAP' / 'preprocessed'
            directory.mkdir(parents=True)
            features = np.tile(np.arange(160, dtype=np.float32), (4, 1))
            for name in ('PSD', 'DE'):
                np.save(directory / f'{name}_sub_01.npy', features)
            np.save(directory / 'labels_sub_01.npy', np.array([[1], [1], [9], [9]], dtype=np.float32))
            np.save(directory / 'Data_Orig_sub_01.npy', np.zeros((4, 32, 256), dtype=np.float32))
            with (root / 'data' / 'DEAP' / 's01.dat').open('wb') as stream:
                pickle.dump({'data': np.zeros((2, 32, 896)), 'labels': np.array([[1], [5]])}, stream)
            with self.assertRaisesRegex(ValueError, 'não correspondem à origem'):
                reproduce.dataset_manifest(root)

    def test_default_preflight_never_launches_training(self):
        report = {'DEAP': {'matches_paper_count': True}, 'SEED': {'matches_paper_count': False}}
        with patch.object(sys, 'argv', ['reproduce.py']), \
             patch('reproduce.dataset_manifest', return_value=report), \
             patch('reproduce.importlib.metadata.version', return_value='test'), \
             patch('reproduce.os.execv') as launch, contextlib.redirect_stdout(io.StringIO()):
            reproduce.main()
        launch.assert_not_called()

    def test_strict_paper_counts_block_start_when_different(self):
        report = {'DEAP': {'matches_paper_count': True}, 'SEED': {'matches_paper_count': False}}
        with patch.object(sys, 'argv', ['reproduce.py', '--start', '--strict-paper-counts']), \
             patch('reproduce.dataset_manifest', return_value=report), \
             patch('reproduce.importlib.metadata.version', return_value='test'), \
             patch('reproduce.os.execv') as launch, contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as failure:
                reproduce.main()
        self.assertEqual(failure.exception.code, 2)
        launch.assert_not_called()

    def test_explicit_start_uses_full_authors_epoch_budgets(self):
        report = {'DEAP': {'matches_paper_count': True}, 'SEED': {'matches_paper_count': False}}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(sys, 'argv', ['reproduce.py', '--start', '--run-dir', temporary]), \
             patch('reproduce.dataset_manifest', return_value=report), \
             patch('reproduce.importlib.metadata.version', return_value='test'), \
             patch('reproduce.os.execv') as launch, contextlib.redirect_stdout(io.StringIO()):
            reproduce.main()
        command = launch.call_args.args[1]
        self.assertIn('--reproduction-run', command)
        self.assertNotIn('--smoke-adaptation', command)
        self.assertEqual(command[command.index('--pretrain-epochs') + 1], '20')
        self.assertEqual(command[command.index('--adapt-epochs') + 1], '10')


    def test_recovered_start_forwards_reference_and_preserves_manifest(self):
        report = {'DEAP': {'matches_paper_count': True}, 'SEED': {'matches_paper_count': False}}
        recovery = {'status': 'verified', 'manifest_sha256': 'fixture'}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'recovery'; source.mkdir()
            (source / 'participant_ratings.csv').write_text('fixture')
            (source / 'manifest.json').write_text('{"fixture": true}')
            run = root / 'new-run'
            with patch.object(sys, 'argv', ['reproduce.py', '--start', '--deap-recovery', str(source),
                                           '--run-dir', str(run)]), \
                 patch('reproduce.dataset_manifest', return_value=report), \
                 patch('reproduce.importlib.metadata.version', return_value='test'), \
                 patch('recover_deap.verify_recovery', return_value=recovery), \
                 patch('audit_data.audit_labels', return_value={'different_valence_trials': 426}), \
                 patch('audit_data.derive_label_overlay', return_value={'directory': str(run / 'labels')}) as derive, \
                 patch('reproduce.os.execv') as launch, contextlib.redirect_stdout(io.StringIO()):
                reproduce.main()
            command = launch.call_args.args[1]
            self.assertEqual(command[command.index('--deap-label-dir') + 1], str(run / 'labels'))
            self.assertEqual(Path(derive.call_args.args[0]), source / 'participant_ratings.csv')
            self.assertEqual((run / 'deap-recovery-manifest.json').read_bytes(),
                             (source / 'manifest.json').read_bytes())
            # A different recovery cannot resume the prior run.
            with patch.object(sys, 'argv', ['reproduce.py', '--start', '--resume', '--deap-recovery',
                                           str(source), '--run-dir', str(run)]), \
                 patch('reproduce.dataset_manifest', return_value=report), \
                 patch('reproduce.importlib.metadata.version', return_value='test'), \
                 patch('recover_deap.verify_recovery', return_value={'status': 'verified', 'manifest_sha256': 'changed'}), \
                 patch('audit_data.audit_labels', return_value={'different_valence_trials': 426}), \
                 patch('reproduce.os.execv') as launch, contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                reproduce.main()
            launch.assert_not_called()

    def test_nonempty_run_directory_is_preserved_without_checkpoint(self):
        report = {'DEAP': {'matches_paper_count': True}, 'SEED': {'matches_paper_count': False}}
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / 'valuable-results.json'
            marker.write_text('keep')
            with patch.object(sys, 'argv', ['reproduce.py', '--start', '--run-dir', temporary]), \
                 patch('reproduce.dataset_manifest', return_value=report), \
                 patch('reproduce.importlib.metadata.version', return_value='test'), \
                 patch('reproduce.os.execv') as launch, contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                reproduce.main()
            launch.assert_not_called()
            self.assertEqual(marker.read_text(), 'keep')



if __name__ == '__main__':
    unittest.main()
