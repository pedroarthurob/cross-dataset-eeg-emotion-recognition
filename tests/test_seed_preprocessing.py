"""Regression checks for SEED window order, disk outputs and feature equivalence."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import signal
from scipy.io import savemat
import torch

import data_processor
from data_processor import Data_Processor


CHANNELS = [0, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27,
            29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 52, 54, 58, 59, 60]
FEATURE_NAMES = ('PSD', 'DE', 'labels', 'Data_Orig')


def fake_features(windows):
    """Make the integration test independent of a CUDA runtime."""
    assert windows.device.type == 'cpu'
    assert windows.dtype == torch.float32
    values = windows.numpy()
    means = np.repeat(values.mean(axis=-1), 5, axis=1)
    first_points = np.repeat(values[:, :, 0], 5, axis=1)
    return means, first_points


class SeedDiskOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root / 'data' / 'SEED'
        self.input.mkdir(parents=True)
        self.output = self.root / 'outputs'
        self.subjects = ['1', '2']
        self.sessions = ['1', '2']
        self.labels = np.tile(np.array([-1, 0, 1], dtype=np.int16), 5)
        savemat(self.input / 'label.mat', {'label': self.labels.reshape(1, -1)})
        self.expected = {}
        b, a = signal.butter(3, [0.3 * 2 / 200, 50 * 2 / 200], btype='bandpass')
        time_points = np.arange(801, dtype=np.float64)[None, :]
        channels = np.arange(62, dtype=np.float64)[:, None]
        for subject in self.subjects:
            raw_windows, filtered_windows, labels = [], [], []
            for session in self.sessions:
                trials = {}
                for trial in range(15):
                    offset = int(subject) * 100 + int(session) * 10 + trial
                    values = (np.sin(time_points * (channels + 1) / 100)
                              + channels / 10 + offset + time_points / 10000)
                    trials[f'eeg{trial + 1}'] = values
                    selected = values[CHANNELS]
                    filtered = signal.filtfilt(b, a, selected).astype(np.float32)
                    for start in (0, 200, 400):
                        raw_windows.append(selected[:, start:start + 400].astype(np.float32))
                        filtered_windows.append(filtered[:, start:start + 400])
                        labels.append([self.labels[trial] + 1])
                savemat(self.input / f'{subject}_{session}.mat', trials)
            raw = np.stack(raw_windows)
            filtered = torch.from_numpy(np.stack(filtered_windows))
            psd, de = fake_features(filtered)
            self.expected[subject] = (psd, de, np.asarray(labels, dtype=np.float32), raw)

    def run_processor(self, **kwargs):
        events = []
        processor = Data_Processor()
        with patch.object(data_processor, '__file__', str(self.root / 'data_processor.py')):
            with patch.object(processor, '_calculate_seed_features', side_effect=fake_features) as feature_call:
                result = processor.Load_SEED(
                    self.subjects, self.sessions, 400, 200,
                    output_dir=self.output, progress=lambda *event: events.append(event),
                    batch_size=2, **kwargs)
        self.assertTrue(feature_call.called)
        self.assertTrue(all(call.args[0].shape[0] <= 2 for call in feature_call.call_args_list))
        return result, events

    def assert_outputs(self):
        for subject in self.subjects:
            for name, expected in zip(FEATURE_NAMES, self.expected[subject]):
                actual = np.load(self.output / f'{name}_sub_{subject}.npy',
                                 mmap_mode='r', allow_pickle=False)
                self.assertEqual(actual.dtype, np.dtype('float32'))
                self.assertEqual(actual.shape, expected.shape)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_subject_outputs_and_cpu_return_preserve_order(self):
        result, events = self.run_processor()
        self.assert_outputs()
        self.assertEqual(len(result), 3)
        for index, actual in enumerate(result):
            self.assertIsInstance(actual, torch.Tensor)
            self.assertEqual(actual.device.type, 'cpu')
            expected = np.concatenate([self.expected[sub][index] for sub in self.subjects])
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-6)
        # Each trial has exactly three windows: the endpoint stays strict (<).
        for subject in self.subjects:
            subject_events = [event for event in events if str(event[0]) == subject]
            self.assertTrue(subject_events)
            self.assertEqual(subject_events[-1][-1], 90)
            for session in self.sessions:
                for trial in range(1, 16):
                    completed = [event for event in subject_events
                                 if str(event[1]) == session and event[2] == trial
                                 and event[3] == event[4]]
                    self.assertTrue(completed, (subject, session, trial))
                    self.assertEqual(completed[-1][3:5], (3, 3))

    def test_disk_only_processing_avoids_aggregate_return(self):
        result, _ = self.run_processor(return_data=False)
        self.assertIsNone(result)
        self.assert_outputs()


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class SeedCudaFeatureTests(unittest.TestCase):
    def test_batched_features_match_original_window_calculation(self):
        generator = torch.Generator().manual_seed(439)
        windows = torch.randn((3, 32, 400), generator=generator, dtype=torch.float32)
        windows *= torch.tensor([0.01, 1.0, 100.0]).reshape(-1, 1, 1)
        processor = Data_Processor()
        expected = [processor.Calculate_PSD_DE(window.to('cuda'), 200, 200,
                                              [1, 4, 8, 14, 31], [4, 8, 14, 31, 50])
                    for window in windows]
        actual = processor._calculate_seed_features(windows)
        for index, values in enumerate(actual):
            expected_values = np.stack([pair[index].cpu().numpy() for pair in expected])
            self.assertEqual(values.dtype, np.dtype('float32'))
            self.assertEqual(values.shape, (3, 160))
            np.testing.assert_allclose(values, expected_values, rtol=2e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
