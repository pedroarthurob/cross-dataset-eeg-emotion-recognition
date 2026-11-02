"""Check the SEED binary training labels without changing saved datasets."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import load_data
from load_data import Load_Data


class SeedLabelTests(unittest.TestCase):
    def test_binary_labels_preserve_sample_alignment_and_saved_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'data' / 'SEED' / 'preprocessed'
            output.mkdir(parents=True)
            originals = {}
            for subject, labels in [('1', [2, 1, 0]), ('2', [1, 0, 2])]:
                psd = np.arange(3 * 160, dtype=np.float32).reshape(3, 160) + int(subject) * 1000
                for name, values in [('PSD', psd), ('DE', -psd),
                                     ('labels', np.array(labels, dtype=np.float32).reshape(-1, 1))]:
                    path = output / f'{name}_sub_{subject}.npy'
                    np.save(path, values)
                    originals[path] = path.read_bytes()
            with patch.object(load_data, '__file__', str(root / 'load_data.py')):
                psd, de, labels = Load_Data().load_P_SEED(['1', '2'])
            np.testing.assert_array_equal(labels, [[1], [0], [0], [1]])
            self.assertEqual(labels.dtype, np.int64)
            np.testing.assert_array_equal(psd[:, 0], [1000, 1320, 2160, 2320])
            np.testing.assert_array_equal(de, -psd)
            self.assertEqual(tuple(torch.nn.functional.one_hot(torch.from_numpy(labels.ravel()), 2).shape), (4, 2))
            for path, contents in originals.items():
                self.assertEqual(path.read_bytes(), contents)

    def test_invalid_labels_are_rejected_before_filtering(self):
        for invalid in (3, -1, np.nan, 0.5):
            with self.subTest(label=invalid), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                output = root / 'data' / 'SEED' / 'preprocessed'
                output.mkdir(parents=True)
                for name in ('PSD', 'DE'):
                    np.save(output / f'{name}_sub_1.npy', np.ones((2, 160), dtype=np.float32))
                np.save(output / 'labels_sub_1.npy', np.array([[0], [invalid]]))
                with patch.object(load_data, '__file__', str(root / 'load_data.py')):
                    with self.assertRaisesRegex(ValueError, 'Rótulos SEED inesperados'):
                        Load_Data().load_P_SEED(['1'])


if __name__ == '__main__':
    unittest.main()
