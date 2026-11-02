import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import recover_deap


def metadata_rows():
    return [
        {"Participant_id": s, "Experiment_id": v, "Trial": 41-v,
         "Valence": 8 if (s-1)*40+v <= 808 else 2,
         "Arousal": 5, "Dominance": 6, "Liking": 7}
        for s in range(1, 33) for v in range(40, 0, -1)
    ]


class RecoveryTests(unittest.TestCase):
    def test_video_order_is_used_instead_of_presentation_order(self):
        rows = metadata_rows()
        for row in rows:
            row["Valence"] = 2 if row["Experiment_id"] <= 20 else 8
        values = recover_deap.ratings_from_rows(rows)["01"]
        np.testing.assert_array_equal(values[:, 0], [2]*20+[8]*20)

    def test_bad_metadata_is_rejected(self):
        for kind in ("duplicate", "trial", "nonfinite", "range", "fractional"):
            with self.subTest(kind=kind):
                rows = metadata_rows()
                if kind == "duplicate":
                    rows[0] = rows[1].copy()
                elif kind == "trial":
                    rows[0]["Trial"] = rows[1]["Trial"]
                elif kind == "nonfinite":
                    rows[0]["Valence"] = float("nan")
                elif kind == "range":
                    rows[0]["Valence"] = 0
                else:
                    rows[0]["Participant_id"] = 1.5
                with self.assertRaises(ValueError):
                    recover_deap.ratings_from_rows(rows)

    def fixture(self, root):
        directory = root / "recovered"
        (directory / "trial-labels").mkdir(parents=True)
        metadata = b"test metadata"
        (directory / "participant_ratings.xls").write_bytes(metadata)
        rows = metadata_rows()
        with (directory / "participant_ratings.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for subject, values in recover_deap.ratings_from_rows(rows).items():
            np.save(directory / "trial-labels" / f"labels_sub_{subject}.npy", values)
            np.save(directory / f"labels_sub_{subject}.npy",
                    np.repeat(values[:, 0], 58).astype(np.float32).reshape(2320, 1))
        originals = {}
        for subject in range(1, 33):
            for name in [f"data/DEAP/s{subject:02d}.dat"] + [
                f"data/DEAP/preprocessed/{kind}_sub_{subject:02d}.npy"
                for kind in ("PSD", "DE", "labels", "Data_Orig")
            ]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"original fixture")
                originals[name] = recover_deap.sha256(path)
        outputs = {p.relative_to(directory).as_posix(): recover_deap.sha256(p)
                   for p in directory.rglob("*") if p.is_file()}
        manifest = {"schema": 1, "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
                    "originals": originals, "outputs": outputs}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        return directory, manifest

    def test_recovery_verifies_labels_and_detects_modified_originals(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, manifest = self.fixture(root)
            with patch.object(recover_deap, "METADATA_SHA256", manifest["metadata_sha256"]):
                result = recover_deap.verify_recovery(directory, root)
                self.assertEqual(result["source_hashes_checked"], 160)
                self.assertEqual(result["positive_windows"], 46864)
                (root / "data/DEAP/s02.dat").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Original data changed"):
                    recover_deap.verify_recovery(directory, root)

    def test_label_tampering_is_rejected_even_with_updated_output_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, manifest = self.fixture(root)
            path = directory / "labels_sub_01.npy"
            np.save(path, np.full((2320, 1), 2, dtype=np.float32))
            manifest["outputs"][path.name] = recover_deap.sha256(path)
            (directory / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(recover_deap, "METADATA_SHA256", manifest["metadata_sha256"]):
                with self.assertRaisesRegex(ValueError, "window labels differ"):
                    recover_deap.verify_recovery(directory, root)

    def test_incomplete_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, manifest = self.fixture(root)
            manifest["originals"].pop("data/DEAP/s01.dat")
            (directory / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(recover_deap, "METADATA_SHA256", manifest["metadata_sha256"]):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    recover_deap.verify_recovery(directory, root)

    def test_existing_recovery_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "preserve.txt"
            marker.write_text("keep")
            with self.assertRaises(FileExistsError):
                recover_deap.recover(root / "absent.xls", root)
            self.assertEqual(marker.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()

