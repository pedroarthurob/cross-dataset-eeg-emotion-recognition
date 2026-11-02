"""Audit mirrored DEAP labels against explicit CSV metadata and sampled raw EEG.

Metadata supplied here is an external reference, not silently declared official.
Derived label files never overwrite the original data or preprocessing outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat
import torch

from data_processor import Data_Processor

ROOT = Path(__file__).resolve().parent


def reference_ratings(path):
    frame = pd.read_csv(path)
    columns = ['Valence', 'Arousal', 'Dominance', 'Liking']
    if len(frame) != 1280 or frame.duplicated(['Participant_id', 'Experiment_id']).any():
        raise ValueError('Metadata must contain exactly 32 x 40 unique subject/video ratings.')
    ratings = {}
    for subject in range(1, 33):
        rows = frame[frame.Participant_id == subject].sort_values('Experiment_id')
        if rows.Experiment_id.tolist() != list(range(1, 41)):
            raise ValueError('Metadata must cover video identities 1..40 for every subject.')
        values = rows[columns].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 1).any() or (values > 9).any():
            raise ValueError('Reference ratings must be finite and within 1..9.')
        ratings[f'{subject:02d}'] = values
    return ratings


def derive_label_overlay(csv_path, directory):
    ratings = reference_ratings(csv_path)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for subject, values in ratings.items():
        stored = np.load(ROOT / 'data' / 'DEAP' / 'preprocessed' / f'labels_sub_{subject}.npy')
        if stored.shape != (2320, 1):
            raise ValueError('Reference mapping expects 40 trials x 58 windows in video order.')
        labels = np.repeat(values[:, 0], 58).astype(np.float32).reshape(-1, 1)
        destination = directory / f'labels_sub_{subject}.npy'
        if destination.exists():
            if not np.array_equal(np.load(destination), labels):
                raise ValueError('Existing reference overlay differs; use another directory.')
        else:
            np.save(destination, labels)
    return {'reference_csv_sha256': hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
            'mapping': 'Experiment_id (video identity), 58 consecutive windows per trial',
            'directory': str(directory.resolve()), 'status': 'external_metadata_reference_experiment'}


def audit_labels(csv_path):
    references = reference_ratings(csv_path)
    rows = []
    for subject, expected in references.items():
        with (ROOT / 'data' / 'DEAP' / f's{subject}.dat').open('rb') as stream:
            actual = pickle.load(stream, encoding='latin1')['labels']
        same = np.isclose(actual, expected, atol=.00001)
        inverse = np.isclose(actual, 9 - expected, atol=.00001)
        rows.append({'subject': subject, 'different_valence_trials': int((~same[:, 0]).sum()),
                     'different_binary_trials': int(((actual[:, 0] > 4.5) != (expected[:, 0] > 4.5)).sum()),
                     'components_unexplained_by_identity_or_nine_minus': int((~same & ~inverse).sum()),
                     'different_components': (~same).sum(axis=0).tolist(),
                     'reference_positive_trials': int((expected[:, 0] > 4.5).sum())})
    return {'reference_csv_sha256': hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
            'different_valence_trials': sum(r['different_valence_trials'] for r in rows),
            'different_binary_windows': 58 * sum(r['different_binary_trials'] for r in rows),
            'reference_positive_windows': 58 * sum(r['reference_positive_trials'] for r in rows),
            'subjects': rows}


def audit_features():
    processor = Data_Processor()
    records = []
    channels = [0, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27,
                29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 52, 54, 58, 59, 60]
    for dataset, subjects in (('DEAP', [f'{i:02d}' for i in range(1, 33)]),
                              ('SEED', [str(i) for i in range(1, 16)])):
        for subject in subjects:
            directory = ROOT / 'data' / dataset
            outputs = {key: np.load(directory / 'preprocessed' / f'{key}_sub_{subject}.npy', mmap_mode='r')
                       for key in ('PSD', 'DE', 'Data_Orig')}
            if dataset == 'DEAP':
                with (directory / f's{subject}.dat').open('rb') as stream:
                    data = pickle.load(stream, encoding='latin1')['data']
                trial = int(subject) % 40
                original = data[trial, :32, 384:]
                filtered = original.astype(np.float32)
                base, count, size, step = trial * 58, 58, 256, 128
            else:
                session = 1 + int(subject) % 3
                trial = (int(subject) * 7) % 15
                base = 0
                for previous in range(1, session):
                    base += sum(len(range(0, shape[1] - 400, 200)) for _, shape, _ in
                                whosmat(directory / f'{subject}_{previous}.mat'))
                path = directory / f'{subject}_{session}.mat'
                variables = whosmat(path)
                base += sum(len(range(0, shape[1] - 400, 200)) for _, shape, _ in variables[:trial])
                name, shape, _ = variables[trial]
                original = loadmat(path, variable_names=[name])[name][channels]
                filtered = processor.filter_signal(original, 200, .3, 50).astype(np.float32)
                count, size, step = len(range(0, shape[1] - 400, 200)), 400, 200
            for offset in (0, count // 2, count - 1):
                start = offset * step
                raw = original[:, start:start + size].astype(np.float32)
                signal = torch.as_tensor(filtered[:, start:start + size], device='cuda')
                # Literal scalar implementation, not the optimized helper under audit.
                psd, de = processor.Calculate_PSD_DE(signal, step, step, [1, 4, 8, 14, 31], [4, 8, 14, 31, 50])
                row = base + offset
                record = {'dataset': dataset, 'subject': subject, 'row': row,
                          'raw_exact': bool(np.array_equal(outputs['Data_Orig'][row], raw)),
                          'psd_max_abs_delta': float(np.max(np.abs(outputs['PSD'][row] - psd.cpu().numpy()))),
                          'de_max_abs_delta': float(np.max(np.abs(outputs['DE'][row] - de.cpu().numpy())))}
                records.append(record)
            print('feature_audit', dataset, subject, flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output', default='diagnostics/audit-20261018/data-audit.json')
    parser.add_argument('--features', action='store_true')
    args = parser.parse_args()
    report = {'labels': audit_labels(args.reference)}
    if args.features:
        report['features'] = audit_features()
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
