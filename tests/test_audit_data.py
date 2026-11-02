from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import audit_data
from transfer_evaluation import binary_target_labels


class LabelReferenceTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([{'Participant_id': subject, 'Trial': 41-video,
                              'Experiment_id': video, 'Valence': 2 if video <= 20 else 8,
                              'Arousal': 5, 'Dominance': 5, 'Liking': 5}
                             for subject in range(1, 33) for video in range(40, 0, -1)])

    def test_reference_maps_video_identity_not_presentation_order_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / 'ratings.csv'; self.frame().to_csv(path, index=False)
            directory = root / 'data' / 'DEAP' / 'preprocessed'; directory.mkdir(parents=True)
            for subject in range(1, 33):
                np.save(directory / f'labels_sub_{subject:02d}.npy', np.full((2320, 1), 7, dtype=np.float32))
            with patch.object(audit_data, 'ROOT', root):
                audit_data.derive_label_overlay(path, root / 'overlay')
            reference = np.load(root / 'overlay' / 'labels_sub_01.npy')
            _, truth = binary_target_labels('DEAP', reference)
            np.testing.assert_equal(truth, np.repeat([0, 1], 1160))
            np.testing.assert_equal(np.load(directory / 'labels_sub_01.npy'), 7)
            np.save(root / 'overlay' / 'labels_sub_01.npy', np.ones((2320, 1)))
            with patch.object(audit_data, 'ROOT', root), self.assertRaisesRegex(ValueError, 'differs'):
                audit_data.derive_label_overlay(path, root / 'overlay')

    def test_duplicate_subject_video_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            frame = self.frame(); frame.iloc[0] = frame.iloc[1]
            path = Path(temporary) / 'ratings.csv'; frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'unique'):
                audit_data.reference_ratings(path)
