"""Frozen exploratory FRA/GER logistic comparison. Default stage never trains."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '4'

import argparse
from collections import Counter, deque
from datetime import datetime
import fcntl
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import warnings
from importlib.metadata import version

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/fra-ger-logistic-v1'
SUMMARY = ROOT / 'results/fra-ger-logistic-v1'
sys.path.insert(0, str(ROOT / 'tools'))
from audit_received_eeg import NumpyOnly, workbook

BANDS = ('delta', 'theta', 'alpha', 'beta', 'gamma')
DATASETS = ('FRA', 'GER')
CONDITIONS = ('fra_full', 'ger_full', 'mixed_full', 'fra_equal', 'ger_equal', 'mixed_equal')
LABELS = np.array([0, 1, 2])
SPLIT_SEED = 2026110601
SAMPLE_SEED = 2026110602
BOOTSTRAP_SEED = 2026110603


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Existing artifact preserved: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    if temp.exists():
        raise FileExistsError(f'Incomplete artifact preserved: {temp}')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.rename(path)


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def environment():
    return {'python': platform.python_version(), **{p: version(p) for p in
        ('numpy', 'scipy', 'scikit-learn', 'joblib', 'threadpoolctl')}}


def input_files():
    result = []
    for dataset in DATASETS:
        base = ROOT / 'data' / ('SEED-' + dataset)
        dirs = sorted(base.glob('02*/02*/eeg_used_1s'))
        if len(dirs) != 1:
            raise ValueError(f'Expected exactly one 1s feature directory: {base}')
        paths = sorted(dirs[0].glob('*.npz'), key=lambda p: tuple(map(int, p.stem.split('_'))))
        expected = {(i, s) for i in range(1, 9) for s in
                    range(1, 4 if dataset == 'FRA' or i <= 4 else 3)}
        if {tuple(map(int, p.stem.split('_'))) for p in paths} != expected:
            raise ValueError(f'Unexpected participant/session inventory: {dataset}')
        result.extend(paths)
        result.extend([base / ('French_information.xlsx' if dataset == 'FRA' else 'German_information.xlsx'),
                       dirs[0].parent / 'reading_eeg_feature.py'])
    return result


def channel_names(path):
    book = workbook(path)
    rows = book['sheets'][2]['rows']
    names = [row.get('B' + str(i)) for i, row in enumerate(rows[1:], 2)]
    if len(names) != 62 or len(set(names)) != 62 or None in names:
        raise ValueError('Expected 62 unique documented channel names')
    return names


def make_splits():
    rng = np.random.RandomState(SPLIT_SEED)
    assignments = {d: np.array_split(rng.permutation(np.arange(1, 9)), 4) for d in DATASETS}
    return [{'fold': k, 'datasets': {d: {
        'test': sorted(map(int, assignments[d][k])),
        'train': [i for i in range(1, 9) if i not in assignments[d][k]]}
        for d in DATASETS}} for k in range(4)]


def validate_splits(splits):
    if len(splits) != 4:
        raise ValueError('Four folds required')
    for dataset in DATASETS:
        seen = []
        for k, fold in enumerate(splits):
            entry = fold['datasets'][dataset]
            tr, te = set(entry['train']), set(entry['test'])
            assert fold['fold'] == k and len(tr) == 6 and len(te) == 2
            assert not tr & te and tr | te == set(range(1, 9))
            seen.extend(te)
        assert sorted(seen) == list(range(1, 9))


def assemble_bands(features):
    if set(features) != set(BANDS):
        raise ValueError('Unexpected band keys')
    matrices = [features[b] for b in BANDS]
    for matrix in matrices:
        if not isinstance(matrix, np.ndarray) or matrix.dtype.kind not in 'fiu' or matrix.ndim != 2 or matrix.shape[1] != 62:
            raise ValueError('Expected numeric [windows,62] band')
        if not np.isfinite(matrix).all():
            raise ValueError('Non-finite feature')
    if len({m.shape for m in matrices}) != 1:
        raise ValueError('Bands have different shapes')
    return np.hstack(matrices).astype(np.float64, copy=False)


def load_data(manifest):
    arrays, labels, datasets, people, sessions, partitions, source_rows, file_ids = ([] for _ in range(8))
    file_table = []
    for item in manifest:
        path = ROOT / item['path']
        if path.suffix != '.npz':
            continue
        dataset = 'FRA' if 'SEED-FRA' in path.parts else 'GER'
        person, session = map(int, path.stem.split('_'))
        file_id = len(file_table)
        file_table.append(item['path'])
        with np.load(path, allow_pickle=False) as packed:
            if set(packed.files) != {'train_data', 'test_data', 'train_label', 'test_label'}:
                raise ValueError('Unexpected NPZ fields')
            for partition_id, partition in enumerate(('train', 'test')):
                raw = packed[partition + '_data']
                if raw.shape != () or raw.dtype.kind != 'S' or raw.nbytes > 100_000_000:
                    raise ValueError('Unexpected serialized feature container')
                features = NumpyOnly(io.BytesIO(raw.tobytes())).load()
                x = assemble_bands(features)
                y = packed[partition + '_label']
                if y.ndim != 1 or len(y) != len(x) or not np.isin(y, LABELS).all():
                    raise ValueError('Unexpected labels or length mismatch')
                arrays.append(x)
                labels.append(y.astype(np.int64))
                n = len(y)
                datasets.append(np.full(n, dataset, dtype='U3'))
                people.append(np.full(n, person, dtype=np.int16))
                sessions.append(np.full(n, session, dtype=np.int16))
                partitions.append(np.full(n, partition_id, dtype=np.int8))
                source_rows.append(np.arange(n, dtype=np.int32))
                file_ids.append(np.full(n, file_id, dtype=np.int16))
    data = {key: np.concatenate(parts) for key, parts in zip(
        ('x', 'y', 'dataset', 'person', 'session', 'source_partition', 'source_row', 'file_id'),
        (arrays, labels, datasets, people, sessions, partitions, source_rows, file_ids))}
    data['file_table'] = file_table
    assert data['x'].shape == (151080, 310)
    return data


def balanced_order(data, indices, seed):
    """Round robin people, then sessions; never examines x or y."""
    rng = np.random.RandomState(seed)
    people = rng.permutation(np.unique(data['person'][indices]))
    streams = []
    for person in people:
        person_rows = indices[data['person'][indices] == person]
        session_ids = rng.permutation(np.unique(data['session'][person_rows]))
        session_streams = [deque(rng.permutation(person_rows[data['session'][person_rows] == s]).tolist())
                           for s in session_ids]
        person_order = []
        while session_streams:
            remaining = []
            for stream in session_streams:
                person_order.append(stream.popleft())
                if stream:
                    remaining.append(stream)
            session_streams = remaining
        streams.append(deque(person_order))
    ordered = []
    while streams:
        remaining = []
        for stream in streams:
            ordered.append(stream.popleft())
            if stream:
                remaining.append(stream)
        streams = remaining
    return np.asarray(ordered, dtype=np.int64)


def training_pools(data, fold):
    available = {d: np.flatnonzero((data['dataset'] == d) &
        np.isin(data['person'], fold['datasets'][d]['train'])) for d in DATASETS}
    n = 2 * (min(map(len, available.values())) // 2)
    orders = {d: balanced_order(data, available[d], SAMPLE_SEED + 100 * fold['fold'] + i)
              for i, d in enumerate(DATASETS)}
    pools = {'fra_full': available['FRA'], 'ger_full': available['GER'],
             'mixed_full': np.concatenate([available[d] for d in DATASETS]),
             'fra_equal': orders['FRA'][:n], 'ger_equal': orders['GER'][:n],
             'mixed_equal': np.concatenate([orders[d][:n // 2] for d in DATASETS])}
    assert len({len(pools[c]) for c in CONDITIONS if c.endswith('equal')}) == 1
    for condition, indices in pools.items():
        assert len(indices) == len(np.unique(indices)) and len(indices) > 0
        for d in DATASETS:
            assert not set(data['person'][indices][data['dataset'][indices] == d]) & set(fold['datasets'][d]['test'])
    return pools


def test_rows(data, fold):
    return np.flatnonzero(np.logical_or.reduce([(data['dataset'] == d) &
        np.isin(data['person'], fold['datasets'][d]['test']) for d in DATASETS]))


def class_weights(y):
    counts = np.bincount(y, minlength=3)
    if np.any(counts == 0):
        raise ValueError('Missing training class')
    return {k: len(y) / (3 * int(counts[k])) for k in range(3)}


def freeze():
    if (HERE / 'design-lock.json').exists():
        raise FileExistsError('Frozen design already exists')
    if any((OUT / s).exists() for s in ('fits', 'models-lock.json', 'predictions', 'results.json')):
        raise FileExistsError('Existing execution artifacts preserved')
    files = input_files()
    channels = [channel_names(p) for p in files if p.suffix == '.xlsx']
    assert channels[0] == channels[1]
    manifest = [{'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files]
    splits = make_splits()
    validate_splits(splits)
    protocol = {'id': 'fra-ger-logistic-v1', 'prepared_on': '2026-11-06',
        'authorization': 'User explicitly requested preparation and execution in this chat',
        'features': {'representation': 'provider DE, 1s only', 'bands': BANDS,
                     'channels': channels[0], 'flatten': 'band-major', 'dimensions': 310},
        'classes': {'0': 'negative', '1': 'neutral', '2': 'positive'},
        'conditions': CONDITIONS, 'split_seed': SPLIT_SEED, 'sample_seed': SAMPLE_SEED,
        'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_resamples': 10000,
        'model': {'C': 1.0, 'solver': 'lbfgs', 'penalty': 'l2', 'fit_intercept': True,
                  'tol': 1e-4, 'max_iter': 2000, 'random_state': SPLIT_SEED},
        'weights': 'inverse training class frequency n/(3*n_class)',
        'normalization': 'StandardScaler fit only on effective training pool',
        'hyperparameter_selection': False, 'cpu_threads': 4, 'learned_fits': 24, 'majority_baselines': 24,
        'primary_metric': 'mean participant three-class balanced accuracy, separately by dataset',
        'environment': environment(),
        'limitations': ['8 people per base; shared stimuli and overlapping fold training sets',
                        'Exact provider DE extraction not fully recovered',
                        'Exploratory; not causal culture/language evidence; not comparable to old binary PSD scores']}
    save(HERE / 'protocol.json', protocol)
    save(HERE / 'splits.json', splits)
    save(HERE / 'input-manifest.json', manifest)
    locked = list(HERE.glob('*.py')) + [HERE / f for f in
             ('README.md', 'protocol.json', 'splits.json', 'input-manifest.json')] + [ROOT / 'tools/audit_received_eeg.py']
    save(HERE / 'design-lock.json', {'created_at': now(), 'training_started': False,
         'files': {str(p.relative_to(ROOT)): digest(p) for p in sorted(locked)}})
    print('New design frozen; no training in freeze.', flush=True)


def verify():
    lock = json.loads((HERE / 'design-lock.json').read_text())
    for name, expected in lock['files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Changed frozen file: ' + name)
    p = json.loads((HERE / 'protocol.json').read_text())
    if environment() != p['environment']:
        raise ValueError('Frozen environment differs')
    manifest = json.loads((HERE / 'input-manifest.json').read_text())
    if {str(p.relative_to(ROOT)) for p in input_files()} != {m['path'] for m in manifest}:
        raise ValueError('Input inventory changed')
    for item in manifest:
        if digest(ROOT / item['path']) != item['sha256']:
            raise ValueError('Input hash differs: ' + item['path'])
    splits = json.loads((HERE / 'splits.json').read_text())
    validate_splits(splits)
    return p, splits, manifest


def preflight(p, splits, data):
    counts = []
    for fold in splits:
        pools = training_pools(data, fold)
        counts.append({'fold': fold['fold'], 'training_windows': {c: len(i) for c, i in pools.items()},
            'test_windows': {d: int(np.sum(data['dataset'][test_rows(data, fold)] == d)) for d in DATASETS}})
        for indices in pools.values():
            class_weights(data['y'][indices])
    result = {'stage': 'preflight', 'training_started': False, 'shape': list(data['x'].shape),
              'participants': {d: sorted(map(int, np.unique(data['person'][data['dataset'] == d]))) for d in DATASETS},
              'folds': counts, 'learned_fits': 24, 'majority_baselines': 24,
              'design_sha256': digest(HERE / 'design-lock.json')}
    if not (OUT / 'preflight.json').exists():
        save(OUT / 'preflight.json', result)
    print(json.dumps(result, indent=2), flush=True)


def validate_artifact_lock(name):
    lock = json.loads((OUT / name).read_text())
    if lock['design_sha256'] != digest(HERE / 'design-lock.json'):
        raise ValueError('Different execution design')
    for file, expected in lock['files'].items():
        if digest(OUT / file) != expected:
            raise ValueError('Artifact changed: ' + file)
    return lock


def train(p, splits, data):
    if (OUT / 'models-lock.json').exists():
        validate_artifact_lock('models-lock.json')
        print('All models already frozen; no retraining.')
        return
    start = time.monotonic()
    model_entries = []
    for fold in splits:
        pools = training_pools(data, fold)
        for condition in CONDITIONS:
            folder = OUT / 'fits' / condition / ('fold' + str(fold['fold']))
            if (folder / 'done.json').exists():
                done = json.loads((folder / 'done.json').read_text())
                assert done['design_sha256'] == digest(HERE / 'design-lock.json')
                for file, expected in done['files'].items():
                    assert digest(folder / file) == expected
                model_entries.append(done)
                continue
            if folder.exists():
                raise FileExistsError('Incomplete fit preserved for inspection: ' + str(folder))
            folder.mkdir(parents=True)
            indices = pools[condition]
            fit_start = time.monotonic()
            print(f'{now()} fit {len(model_entries)+1}/24 {condition} fold={fold["fold"]} n={len(indices)}', flush=True)
            y = data['y'][indices]
            weights = class_weights(y)
            scaler = StandardScaler()
            x = scaler.fit_transform(data['x'][indices])
            model = LogisticRegression(**p['model'], class_weight=weights)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(x, y)
            assert np.array_equal(model.classes_, LABELS)
            if not np.isfinite(model.coef_).all():
                raise ValueError('Non-finite learned coefficients')
            majority = int(np.argmax(np.bincount(y, minlength=3)))
            np.save(folder / 'training-rows.npy', indices, allow_pickle=False)
            joblib.dump({'scaler': scaler, 'model': model, 'majority': majority}, folder / 'model.joblib')
            training_counts = Counter(f'{data["dataset"][i]}:{data["person"][i]}:session{data["session"][i]}' for i in indices)
            done = {'condition': condition, 'fold': fold['fold'], 'path': str(folder.relative_to(OUT)),
                'status': 'complete', 'design_sha256': digest(HERE / 'design-lock.json'),
                'n_training': len(indices), 'class_counts': np.bincount(y, minlength=3).tolist(),
                'class_weights': weights, 'majority': majority, 'iterations': model.n_iter_.tolist(),
                'training_people_sessions': dict(sorted(training_counts.items())),
                'seconds': time.monotonic() - fit_start, 'finished_at': now(),
                'files': {f: digest(folder / f) for f in ('model.joblib', 'training-rows.npy')}}
            save(folder / 'done.json', done)
            model_entries.append(done)
            del x, model, scaler
    assert len(model_entries) == 24
    files = [OUT / e['path'] / f for e in model_entries for f in ('model.joblib', 'training-rows.npy', 'done.json')]
    save(OUT / 'models-lock.json', {'design_sha256': digest(HERE / 'design-lock.json'),
         'models': model_entries, 'new_train_call_seconds': time.monotonic() - start,
         'frozen_at': now(), 'files': {str(f.relative_to(OUT)): digest(f) for f in files}})
    print('All 24 models frozen before test prediction.', flush=True)


def predict(p, splits, data):
    lock = validate_artifact_lock('models-lock.json')
    if (OUT / 'predictions-lock.json').exists():
        validate_artifact_lock('predictions-lock.json')
        print('All predictions already frozen.')
        return
    saved = []
    for entry in lock['models']:
        target = OUT / 'predictions' / entry['condition'] / ('fold' + str(entry['fold']) + '.npz')
        if target.exists():
            raise FileExistsError('Existing unlocked predictions preserved: ' + str(target))
        rows = test_rows(data, splits[entry['fold']])
        trained = joblib.load(OUT / entry['path'] / 'model.joblib')
        probabilities = trained['model'].predict_proba(trained['scaler'].transform(data['x'][rows]))
        assert probabilities.shape == (len(rows), 3) and np.isfinite(probabilities).all()
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, rows=rows, probabilities=probabilities,
                            majority=np.full(len(rows), trained['majority'], dtype=np.int8))
        saved.append(target)
    save(OUT / 'predictions-lock.json', {'design_sha256': digest(HERE / 'design-lock.json'),
        'models_lock_sha256': digest(OUT / 'models-lock.json'), 'scores_computed': False,
        'frozen_at': now(), 'files': {str(f.relative_to(OUT)): digest(f) for f in saved}})
    print('All 24 prediction files frozen; no test scores computed by predict.', flush=True)


def metrics(y, predicted):
    matrix = confusion_matrix(y, predicted, labels=LABELS)
    counts = matrix.sum(axis=1)
    recalls = [float(matrix[i, i] / counts[i]) if counts[i] else None for i in range(3)]
    eligible = bool(np.all(counts > 0))
    return {'n': len(y), 'class_counts': counts.tolist(), 'confusion': matrix.tolist(),
        'recalls': recalls, 'balanced_accuracy': float(np.mean(recalls)) if eligible else None,
        'accuracy': float(accuracy_score(y, predicted)),
        'macro_f1': float(f1_score(y, predicted, labels=LABELS, average='macro', zero_division=0)),
        'predicted_fractions': (np.bincount(predicted, minlength=3) / len(y)).tolist()}


def paired_bootstrap(deltas):
    values = np.asarray(deltas, dtype=np.float64)
    if len(values) == 0:
        return None, None
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    samples = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), np.percentile(samples, [2.5, 97.5]).tolist()


def score(p, splits, data):
    model_lock = validate_artifact_lock('models-lock.json')
    prediction_lock = validate_artifact_lock('predictions-lock.json')
    assert prediction_lock['models_lock_sha256'] == digest(OUT / 'models-lock.json')
    if (OUT / 'results.json').exists() or SUMMARY.exists():
        raise FileExistsError('Existing evaluation preserved')
    persons, session_metrics, pooled, summaries = [], [], [], []
    for condition in CONDITIONS:
        predictions, baselines = np.full(len(data['y']), -1, dtype=np.int64), np.full(len(data['y']), -1, dtype=np.int64)
        seen = np.zeros(len(data['y']), dtype=np.int8)
        for fold in splits:
            with np.load(OUT / 'predictions' / condition / ('fold' + str(fold['fold']) + '.npz'), allow_pickle=False) as saved:
                rows = saved['rows']
                assert np.array_equal(rows, test_rows(data, fold))
                predictions[rows] = np.argmax(saved['probabilities'], axis=1)
                baselines[rows] = saved['majority']
                seen[rows] += 1
        assert np.all(seen == 1) and np.all(predictions >= 0)
        for dataset in DATASETS:
            for model_name, predicted in [('logistic', predictions), ('majority', baselines)]:
                cohort = np.flatnonzero(data['dataset'] == dataset)
                pooled.append({'condition': condition, 'dataset': dataset, 'model': model_name,
                               **metrics(data['y'][cohort], predicted[cohort])})
                group = []
                for person in range(1, 9):
                    rows = cohort[data['person'][cohort] == person]
                    result = {'condition': condition, 'dataset': dataset, 'person': person,
                              'model': model_name, **metrics(data['y'][rows], predicted[rows])}
                    persons.append(result)
                    group.append(result)
                    for session in np.unique(data['session'][rows]):
                        subset = rows[data['session'][rows] == session]
                        session_metrics.append({'condition': condition, 'dataset': dataset, 'person': person,
                            'session': int(session), 'model': model_name, **metrics(data['y'][subset], predicted[subset])})
                eligible = [g['balanced_accuracy'] for g in group if g['balanced_accuracy'] is not None]
                summaries.append({'condition': condition, 'dataset': dataset, 'model': model_name,
                    'mean_person_BA': float(np.mean(eligible)) if eligible else None,
                    'SD_between_people': float(np.std(eligible, ddof=1)) if len(eligible) > 1 else None,
                    'eligible_people': len(eligible), 'total_people': len(group),
                    'mean_person_accuracy': float(np.mean([g['accuracy'] for g in group])),
                    'mean_person_macro_f1': float(np.mean([g['macro_f1'] for g in group]))})
    contrasts = []
    lookup = {(g['condition'], g['dataset'], g['model'], g['person']): g for g in persons}
    for dataset in DATASETS:
        for regime in ('full', 'equal'):
            for single in ('fra', 'ger'):
                differences = {}
                for person in range(1, 9):
                    mixed = lookup[('mixed_' + regime, dataset, 'logistic', person)]['balanced_accuracy']
                    alone = lookup[(single + '_' + regime, dataset, 'logistic', person)]['balanced_accuracy']
                    if mixed is not None and alone is not None:
                        differences[str(person)] = mixed - alone
                delta, interval = paired_bootstrap(list(differences.values()))
                contrasts.append({'dataset': dataset, 'regime': regime,
                    'contrast': 'mixed_' + regime + ' minus ' + single + '_' + regime,
                    'primary': single.upper() == dataset, 'difference': delta,
                    'descriptive_interval': interval, 'n_people': len(differences),
                    'improved': sum(v > 1e-6 for v in differences.values()),
                    'worsened': sum(v < -1e-6 for v in differences.values()),
                    'person_differences': differences})
    results = {'protocol': p['id'], 'scored_at': now(), 'predictions_lock_sha256': digest(OUT / 'predictions-lock.json'),
        'summaries': summaries, 'participants': persons, 'sessions': session_metrics, 'pooled': pooled,
        'contrasts': contrasts, 'fit_seconds_sum': sum(e['seconds'] for e in model_lock['models']),
        'all_fits_converged': True, 'limitations': p['limitations']}
    save(OUT / 'results.json', results)
    SUMMARY.mkdir()
    save(SUMMARY / 'results.json', results)
    import csv
    for filename, records in [('metric-summary.csv', summaries), ('participant-metrics.csv', persons), ('contrasts.csv', contrasts)]:
        fields = [k for k in records[0] if not isinstance(records[0][k], (dict, list))]
        with (SUMMARY / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(records)
    print('Complete OOF evaluation saved; no further fitting or model selection.', flush=True)
    print(json.dumps({'summaries': summaries, 'primary_contrasts': [c for c in contrasts if c['primary']]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('freeze', 'preflight', 'train', 'predict', 'score'), default='preflight')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == 'freeze':
            freeze()
            return
        p, splits, manifest = verify()
        data = load_data(manifest)
        if not (OUT / 'row-provenance.npz').exists():
            np.savez_compressed(OUT / 'row-provenance.npz', **{k: v for k, v in data.items() if k not in ('x', 'y', 'file_table')})
            save(OUT / 'source-file-table.json', data['file_table'])
        with threadpool_limits(limits=4):
            {'preflight': preflight, 'train': train, 'predict': predict, 'score': score}[args.stage](p, splits, data)


if __name__ == '__main__':
    main()
