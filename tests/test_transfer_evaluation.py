import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data_processor import Data_Processor
from model import Model
from transfer_evaluation import (augmentation_mask, binary_target_labels, evaluate_dataset,
                                 normalize_features, predict_with_tta, upstream_psd)


class TransferEvaluationTests(unittest.TestCase):
    def test_normalization_matches_original_float32_row_formula(self):
        values = np.random.default_rng(3).uniform(0.001, 1e8, (4, 160)).astype(np.float32)
        expected = np.stack([((row - row.min()) / (row.max() - row.min())) * 2 - 1 for row in values])
        np.testing.assert_array_equal(normalize_features(values), expected)

    def test_binary_target_labels_and_neutral_alignment(self):
        keep, labels = binary_target_labels('SEED', [2, 1, 0, 2])
        np.testing.assert_array_equal(keep, [True, False, True, True])
        np.testing.assert_array_equal(labels, [1, 0, 1])
        _, labels = binary_target_labels('DEAP', [0, 1, 4.5, 4.6, 9])
        np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1])

    def test_both_confidence_filters_are_required(self):
        probabilities = torch.tensor([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]])
        first = torch.tensor([[0., 0.], [3., 0.], [3., 0.]])
        mask = augmentation_mask(probabilities, first, torch.zeros_like(first), 1.0)
        torch.testing.assert_close(mask, torch.tensor([False, True, False]))

    def test_vectorized_spectrum_matches_published_window_formula_on_cpu(self):
        generator = torch.Generator().manual_seed(42)
        original_to = torch.Tensor.to
        def cpu_transfer(tensor, *args, **kwargs):
            if args and args[0] == 'cuda':
                return tensor
            return original_to(tensor, *args, **kwargs)
        for fs in (128, 200, 256, 384):
            windows = torch.randn((2, 32, fs * 2), generator=generator)
            with patch.object(torch.Tensor, 'to', cpu_transfer):
                expected = np.stack([Data_Processor().Calculate_PSD_DE(
                    window, fs, fs, [1, 4, 8, 14, 31], [4, 8, 14, 31, 50])[0].numpy()
                    for window in windows])
            np.testing.assert_allclose(upstream_psd(windows, fs), expected, rtol=2e-6, atol=1e-6)

    def test_tta_augments_only_rows_passing_both_filters(self):
        factory = Model()
        networks = [factory.Generator(), factory.Classifier(2), factory.Classifier(2)]
        for network in networks:
            network.eval()
        features = np.tile(np.arange(160, dtype=np.float32), (3, 1))
        raw = np.stack([np.full((32, 256), fill, dtype=np.float32) for fill in (10, 20, 30)])
        seen = []
        def spectrum(windows, fs):
            seen.append(windows.cpu().numpy().copy())
            return np.tile(np.arange(160, dtype=np.float32), (len(windows), 1))
        with patch('transfer_evaluation.augmentation_mask', return_value=torch.tensor([False, True, False])), \
             patch('transfer_evaluation.torch.normal', side_effect=lambda **kwargs: torch.zeros(kwargs['size'])), \
             patch('transfer_evaluation.upstream_psd', side_effect=spectrum):
            before, after, count = predict_with_tta(networks, features, raw, 128, 1.0)
        self.assertEqual(count, 1)
        self.assertEqual(len(seen), 5)
        for transformed in seen:
            self.assertEqual(len(transformed), 1)
            self.assertAlmostEqual(float(transformed.mean()), 20, delta=0.1)
        np.testing.assert_array_equal(before[[0, 2]], after[[0, 2]])

    def test_evaluation_keeps_tail_and_neutral_signal_alignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw = np.stack([np.full((32, 400), index, dtype=np.float32) for index in range(5)])
            np.save(directory / 'PSD_sub_1.npy', np.tile(np.arange(160, dtype=np.float32), (5, 1)))
            np.save(directory / 'labels_sub_1.npy', np.array([[0], [1], [2], [0], [2]], dtype=np.float32))
            np.save(directory / 'Data_Orig_sub_1.npy', raw)
            seen = []
            def predict(networks, features, signals, *args):
                indices = signals[:, 0, 0].astype(int)
                seen.extend(indices.tolist())
                labels = np.isin(indices, [2, 4]).astype(int)
                return labels, labels, 0
            networks = [torch.nn.Linear(1, 1) for _ in range(3)]
            with patch('transfer_evaluation.predict_with_tta', side_effect=predict):
                result = evaluate_dataset(networks, 'SEED', directory, ['1'], 1.0, batch_size=3)
            self.assertEqual(seen, [0, 2, 3, 4])
            self.assertEqual(result['with_pc_tta']['samples'], 4)
            self.assertEqual(result['with_pc_tta']['accuracy'], 1)
            self.assertTrue(all(network.training for network in networks))

    def test_undefined_normalization_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'normalização indefinida'):
            normalize_features(np.ones((2, 160)))


@unittest.skipUnless(torch.cuda.is_available(), 'GPU verification awaits a CUDA-enabled terminal')
class TransferCudaTests(unittest.TestCase):
    def test_spectrum_matches_original_on_cuda(self):
        generator = torch.Generator().manual_seed(42)
        for fs in (128, 200, 256, 384):
            window = torch.randn((32, fs * 2), generator=generator).cuda()
            expected, _ = Data_Processor().Calculate_PSD_DE(
                window, fs, fs, [1, 4, 8, 14, 31], [4, 8, 14, 31, 50])
            actual = upstream_psd(window.unsqueeze(0), fs)
            np.testing.assert_allclose(actual[0], expected.numpy(), rtol=2e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
