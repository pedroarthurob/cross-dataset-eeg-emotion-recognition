"""Recover DEAP annotations without rewriting signals or historical outputs.

Generation needs xlrd 2.0.2 (requirements-recovery.txt); verification only needs
NumPy. Published recovery directories are immutable: existing paths are refused.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data/DEAP/recovered-labels-v1"
METADATA_SHA256 = "e3269144e3018848760b0f1a7b2301912cee402012911f427728e3a04bbdfb94"
COLUMNS = ("Valence", "Arousal", "Dominance", "Liking")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ratings_from_rows(rows):
    if len(rows) != 1280:
        raise ValueError("Expected exactly 1280 participant/video ratings.")
    indexed = {}
    for row in rows:
        subject, video, trial = (float(row[k]) for k in ("Participant_id", "Experiment_id", "Trial"))
        if any(not v.is_integer() for v in (subject, video, trial)):
            raise ValueError("Participant, video and trial identifiers must be integers.")
        subject, video, trial = int(subject), int(video), int(trial)
        if not (1 <= subject <= 32 and 1 <= video <= 40 and 1 <= trial <= 40):
            raise ValueError("Participant, video or trial identifier outside expected range.")
        key = subject, video
        if key in indexed:
            raise ValueError("Duplicate participant/video identity.")
        indexed[key] = row
    ratings = {}
    for subject in range(1, 33):
        ordered = [indexed[subject, video] for video in range(1, 41)]
        if sorted(int(float(r["Trial"])) for r in ordered) != list(range(1, 41)):
            raise ValueError("Presentation trials must be a permutation of 1..40.")
        values = np.array([[float(r[c]) for c in COLUMNS] for r in ordered], dtype=np.float64)
        if not np.isfinite(values).all() or ((values < 1) | (values > 9)).any():
            raise ValueError("Ratings must be finite and within 1..9.")
        ratings[f"{subject:02d}"] = values
    return ratings


def load_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return ratings_from_rows(list(csv.DictReader(stream)))


def verified_child(base, name):
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("Manifest path escapes its directory.")
    return path


def verify_recovery(directory=DEFAULT_OUTPUT, root=ROOT, check_sources=True):
    directory, root = Path(directory).resolve(), Path(root).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or manifest["metadata_sha256"] != METADATA_SHA256:
        raise ValueError("Unknown recovery schema or metadata provenance.")
    expected_outputs = {"participant_ratings.xls", "participant_ratings.csv"} | {
        f"{prefix}labels_sub_{subject:02d}.npy"
        for prefix in ("", "trial-labels/") for subject in range(1, 33)
    }
    expected_originals = {
        f"data/DEAP/s{subject:02d}.dat" for subject in range(1, 33)
    } | {
        f"data/DEAP/preprocessed/{name}_sub_{subject:02d}.npy"
        for name in ("PSD", "DE", "labels", "Data_Orig") for subject in range(1, 33)
    }
    if set(manifest["outputs"]) != expected_outputs or set(manifest["originals"]) != expected_originals:
        raise ValueError("Incomplete recovery manifest.")
    if sha256(directory / "participant_ratings.xls") != METADATA_SHA256:
        raise ValueError("Recovered metadata no longer matches the audited spreadsheet.")
    for name, expected in manifest["outputs"].items():
        if sha256(verified_child(directory, name)) != expected:
            raise ValueError(f"Recovered file changed: {name}")
    ratings = load_csv(directory / "participant_ratings.csv")
    positive = 0
    for subject, values in ratings.items():
        trial = np.load(directory / "trial-labels" / f"labels_sub_{subject}.npy", allow_pickle=False)
        windows = np.load(directory / f"labels_sub_{subject}.npy", allow_pickle=False)
        expected = np.repeat(values[:, 0], 58).astype(np.float32).reshape(2320, 1)
        if trial.dtype != np.float64 or not np.array_equal(trial, values):
            raise ValueError(f"Recovered trial labels differ from metadata: {subject}")
        if windows.dtype != np.float32 or not np.array_equal(windows, expected):
            raise ValueError(f"Recovered window labels differ from metadata: {subject}")
        positive += int((windows > 4.5).sum())
    if positive != 46864:
        raise ValueError("Unexpected recovered positive-class count.")
    if check_sources:
        for name, expected in manifest["originals"].items():
            if sha256(verified_child(root, name)) != expected:
                raise ValueError(f"Original data changed since recovery: {name}")
    return {"status": "verified", "participants": 32, "trials": 1280,
            "windows": 74240, "positive_windows": positive,
            "negative_windows": 74240 - positive,
            "source_hashes_checked": len(manifest["originals"]) if check_sources else 0,
            "manifest_sha256": sha256(directory / "manifest.json")}


def recover(metadata, directory=DEFAULT_OUTPUT, root=ROOT):
    metadata, directory, root = Path(metadata).resolve(), Path(directory).resolve(), Path(root).resolve()
    # No merging or overwriting; repeated invocations use --verify.
    if directory.exists():
        raise FileExistsError(f"Recovery already exists; use --verify: {directory}")
    if directory == metadata or directory in metadata.parents:
        raise ValueError("Recovery directory must not contain its metadata input.")
    metadata_bytes = metadata.read_bytes()
    if hashlib.sha256(metadata_bytes).hexdigest() != METADATA_SHA256:
        raise ValueError("Metadata SHA-256 differs from the audited Kaggle spreadsheet.")
    try:
        import xlrd
    except ImportError as error:
        raise RuntimeError("Generation requires xlrd==2.0.2; see requirements-recovery.txt.") from error
    sheet = xlrd.open_workbook(file_contents=metadata_bytes).sheet_by_index(0)
    headers = sheet.row_values(0)
    rows = [dict(zip(headers, sheet.row_values(i))) for i in range(1, sheet.nrows)]
    ratings = ratings_from_rows(rows)
    rows.sort(key=lambda r: (int(r["Participant_id"]), int(r["Experiment_id"])))
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "status": "reconstructed_from_audited_metadata_not_officially_authenticated",
        "metadata_sha256": METADATA_SHA256,
        "metadata_source": str(metadata),
        "metadata_url": "https://www.kaggle.com/datasets/manh123df/deap-dataset",
        "mapping": "Participant_id, Experiment_id (video identity); never presentation Trial",
        "trial_columns": list(COLUMNS),
        "window_mapping": {"baseline_samples": 384, "window_samples": 256,
                           "step_samples": 128, "windows_per_trial": 58,
                           "condition": "start + window_size < post_baseline_length"},
        "binary_rule": "positive iff Valence > 4.5; saved labels remain continuous ratings",
        "originals": {}, "outputs": {}, "subjects": [],
    }
    with tempfile.TemporaryDirectory(prefix=".deap-recovery-", dir=directory.parent) as temp:
        staging = Path(temp)
        (staging / "trial-labels").mkdir()
        (staging / "participant_ratings.xls").write_bytes(metadata_bytes)
        with (staging / "participant_ratings.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        for subject, expected in ratings.items():
            raw_path = root / "data/DEAP" / f"s{subject}.dat"
            raw_bytes = raw_path.read_bytes()
            raw_hash = hashlib.sha256(raw_bytes).hexdigest()
            raw = pickle.loads(raw_bytes, encoding="latin1")
            del raw_bytes
            data, actual = raw["data"], raw["labels"]
            if data.shape != (40, 40, 8064) or actual.shape != (40, 4):
                raise ValueError(f"Unexpected DEAP shapes: {subject}")
            transformed = expected.copy()
            selected = (expected[:, 0] > 5) & (expected[:, 1] > 5)
            if subject != "01":
                transformed[selected, :2] = 9 - transformed[selected, :2]
            if not np.allclose(actual, transformed, rtol=0, atol=1e-8):
                raise ValueError(f"Raw labels no longer match the audited transformation: {subject}")
            manifest["originals"][raw_path.relative_to(root).as_posix()] = raw_hash
            preprocessed = root / "data/DEAP/preprocessed"
            for name in ("PSD", "DE", "labels", "Data_Orig"):
                path = preprocessed / f"{name}_sub_{subject}.npy"
                manifest["originals"][path.relative_to(root).as_posix()] = sha256(path)
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                shape = (2320, 32, 256) if name == "Data_Orig" else (2320, 1 if name == "labels" else 160)
                if array.shape != shape or array.dtype != np.float32:
                    raise ValueError(f"Unexpected preprocessed shape/dtype: {path}")
                if name == "Data_Orig":
                    for t in range(40):
                        for w in (0, 57):
                            segment = data[t, :32, 384+w*128:384+w*128+256].astype(np.float32)
                            if not np.array_equal(array[t*58+w], segment):
                                raise ValueError(f"Window/trial correspondence failed: {subject}/{t}/{w}")
                elif not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite preprocessed values: {path}")
                if name == "labels":
                    old = np.repeat(actual[:, 0], 58).astype(np.float32).reshape(2320, 1)
                    if not np.array_equal(array, old):
                        raise ValueError(f"Historical window labels differ from raw input: {subject}")
                del array
            np.save(staging / "trial-labels" / f"labels_sub_{subject}.npy", expected, allow_pickle=False)
            windows = np.repeat(expected[:, 0], 58).astype(np.float32).reshape(2320, 1)
            np.save(staging / f"labels_sub_{subject}.npy", windows, allow_pickle=False)
            different = (~np.isclose(actual, expected, rtol=0, atol=1e-8)).sum(axis=0).tolist()
            flips = int(((actual[:, 0] > 4.5) != (expected[:, 0] > 4.5)).sum())
            manifest["subjects"].append({"subject": subject, "changed_components": different,
                                         "class_flips_trials": flips, "class_flips_windows": flips * 58})
            print(f"s{subject}: recovered; {flips} class changes; original hashes recorded.", flush=True)
            del raw, data, actual
        changes = sum(r["class_flips_trials"] for r in manifest["subjects"])
        if changes != 426:
            raise ValueError(f"Unexpected total number of class changes: {changes}")
        manifest["summary"] = {"changed_trials": changes, "changed_windows": changes * 58,
                               "all_sampled_signal_windows_equal": True, "sampled_signal_windows": 2560}
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                manifest["outputs"][path.relative_to(staging).as_posix()] = sha256(path)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Re-read every original and verify every derived label before publication.
        result = verify_recovery(staging, root)
        if directory.exists():
            raise FileExistsError(f"Destination appeared during recovery: {directory}")
        staging.rename(directory)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "diagnostics/deap-provenance-20261021/kaggle-participant_ratings.xls")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Verify recovered labels and all original hashes; no writes.")
    args = parser.parse_args()
    result = verify_recovery(args.output) if args.verify else recover(args.metadata, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

