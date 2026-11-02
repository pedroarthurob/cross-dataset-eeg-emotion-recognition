"""Explicit stages: preflight (default), train, predict, score. No automatic training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '4'
import argparse
import json
import random
import time
import warnings
from pathlib import Path
import sys
import numpy as np
import joblib
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from threadpoolctl import threadpool_limits
from prepare import ROOT, HERE, OUT, digest, save, verify
sys.path.insert(0, str(ROOT))
from domain_alignment import align_features
from transfer_evaluation import normalize_features, binary_target_labels


def load(data, people):
    xs, ys, gs, rows = [], [], [], []
    for person in people:
        folder = 'recovered-labels-v1' if data == 'DEAP' else 'preprocessed'
        raw_y = np.load(ROOT / f'data/{data}/{folder}/labels_sub_{person}.npy')
        keep, y = binary_target_labels(data, raw_y)
        raw = np.load(ROOT / f'data/{data}/preprocessed/PSD_sub_{person}.npy')
        assert raw.shape == (len(keep), 160) and np.isfinite(raw).all()
        x = raw[keep]
        if data == 'SEED':
            x = align_features(x, 'deap')
        xs.append(normalize_features(x)); ys.append(y)
        gs.append(np.full(len(y), f'{data}:{person}'))
        rows.append(np.flatnonzero(keep))
    return tuple(np.concatenate(v) for v in (xs, ys, gs, rows))


def subset(data, people):
    mask = np.isin(data[2], people)
    return tuple(a[mask] for a in data)


def sample_ids(groups, n, seed):
    """Label-blind balanced participant quotas, sampling training windows only."""
    assert 0 < n <= len(groups)
    rng = np.random.RandomState(seed)
    people = rng.permutation(np.unique(groups))
    queues = [rng.permutation(np.flatnonzero(groups == p)) for p in people]
    ordered = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    return np.asarray(ordered[:n], dtype=np.int64)


def combine(parts):
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def training_pool(data, condition, seed):
    n = 2 * (min(len(v[1]) for v in data.values()) // 2)
    names = ['DEAP', 'SEED'] if condition.startswith('mixed') else [condition.split('_')[0].upper()]
    parts = []
    for name in names:
        v = data[name]
        if condition.endswith('equal'):
            ids = sample_ids(v[2], n // len(names), seed)
            v = tuple(a[ids] for a in v)
        parts.append(v)
    return combine(parts)


def metric(y, pred):
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else None,
            'macro_f1': float(f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)),
            'confusion': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            'positive_fraction': float(np.mean(pred)),
            'recall': [float(np.mean(pred[y == k] == k)) if np.any(y == k) else None for k in [0, 1]]}


def by_person(y, pred, groups):
    return {str(g): metric(y[groups == g], pred[groups == g]) for g in np.unique(groups)}


def selection_score(records):
    values = []
    for dataset in ['DEAP', 'SEED']:
        items = [m['balanced_accuracy'] for record in records for person, m in record.items()
                 if person.startswith(dataset + ':') and m['balanced_accuracy'] is not None]
        assert items
        values.append(float(np.mean(items)))
    return float(np.mean(values))


def network(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.nn.Sequential(torch.nn.Linear(160, 128), torch.nn.ReLU(), torch.nn.Dropout(.2),
           torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(.2), torch.nn.Linear(64, 2)).cuda()


@torch.no_grad()
def neural_scores(net, x):
    net.eval()
    return np.concatenate([net(b).cpu().numpy() for b in
        torch.as_tensor(x, device='cuda', dtype=torch.float32).split(4096)]).astype('float64')


def prediction(model, x, model_id):
    if model_id == 'mlp':
        return neural_scores(model, x)
    if model_id == 'linear_svm':
        return model.decision_function(x).astype('float64')
    if model_id == 'majority':
        return np.tile([1-model, model], (len(x), 1)).astype('float64')
    return model.predict_proba(x).astype('float64')


def decisions(scores):
    assert np.isfinite(scores).all()
    return (scores > 0).astype('int64') if scores.ndim == 1 else scores.argmax(1)


def fit(path, model_spec, candidate, seed, train, validation=None, epochs=None):
    """Resume only completed atomic fit records; interrupted fit restarts identically."""
    done = path / 'done.json'
    if done.exists():
        return json.loads(done.read_text())
    path.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model_id = model_spec['id']
    scaler = StandardScaler().fit(train[0])
    x = scaler.transform(train[0]).astype('float32'); y = train[1]
    vx = scaler.transform(validation[0]).astype('float32') if validation is not None else None
    counts = np.bincount(y, minlength=2)
    assert (counts > 0).all()
    history = []
    try:
        if model_id == 'mlp':
            net = network(seed)
            opt = torch.optim.Adam(net.parameters(), lr=candidate['learning_rate'], weight_decay=.0005)
            tx = torch.as_tensor(x, device='cuda'); ty = torch.as_tensor(y, device='cuda')
            weights = torch.as_tensor(len(y)/(2*counts), dtype=torch.float32, device='cuda')
            torch.cuda.reset_peak_memory_stats()
            for epoch in range(1, (epochs or 30) + 1):
                net.train()
                for ids in torch.randperm(len(y), device='cuda').split(256):
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.cross_entropy(net(tx[ids]), ty[ids], weight=weights)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite loss')
                    loss.backward(); opt.step()
                if validation is not None:
                    scores = prediction(net, vx, model_id)
                    history.append(by_person(validation[1], decisions(scores), validation[2]))
                print(path.name, 'epoch', epoch, flush=True)
            model = net
            torch.save(net.cpu().state_dict(), path / 'model.pt')
            memory = int(torch.cuda.max_memory_allocated())
        else:
            constructors = {'logistic': LogisticRegression, 'linear_svm': LinearSVC, 'random_forest': RandomForestClassifier}
            model = int(counts[1] > counts[0]) if model_id == 'majority' else constructors[model_id](
                **model_spec['fixed'], **candidate, random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                if model_id != 'majority':
                    model.fit(x, y)
            if validation is not None:
                scores = prediction(model, vx, model_id)
                history.append(by_person(validation[1], decisions(scores), validation[2]))
            joblib.dump(model, path / 'model.joblib')
            memory = None
        joblib.dump(scaler, path / 'scaler.joblib')
        # Per-person validation metrics for every epoch are retained for selection;
        # held-out test scores are saved separately by the predict stage.
        save(path / 'training-rows.json', {'counts': {str(g): int(np.sum(train[2] == g)) for g in np.unique(train[2])},
             'rows_sha256': __import__('hashlib').sha256(train[2].tobytes()+train[3].tobytes()).hexdigest(),
             'class_counts': counts.tolist(), 'candidate': candidate, 'seed': seed, 'epochs': epochs,
             'effective_parameters': model.get_params() if hasattr(model, 'get_params') else model_spec})
        result = {'status': 'complete', 'seconds': time.monotonic()-start, 'history': history,
                  'peak_gpu_bytes': memory, 'model_id': model_id}
    except (ConvergenceWarning, ValueError) as error:
        result = {'status': 'failed', 'error': repr(error), 'seconds': time.monotonic()-start, 'history': []}
    save(done, result)
    return result


def preflight(p, s):
    pools = {d: load(d, v['development']) for d, v in s.items()}
    counts = {}
    for stage in [-1, 0, 1, 2]:
        data = pools if stage == -1 else {d: subset(v, [d+':'+x for x in s[d]['folds'][stage]['train']]) for d, v in pools.items()}
        counts[str(stage)] = {c: len(training_pool(data, c, p['sampling_seed'])[1]) for c in p['conditions']}
        equal = [counts[str(stage)][c] for c in p['conditions'] if c.endswith('equal')]
        assert len(set(equal)) == 1
    print(json.dumps({'stage': 'preflight', 'training_started': False, 'training_window_counts': counts,
                      'test_subject_counts': {d: len(v['test']) for d, v in s.items()},
                      'planned_fits': 330, 'cuda_available': torch.cuda.is_available()}, indent=2))


def train(p, s):
    if (OUT / 'models-lock.json').exists():
        verify_models(); print('All models already frozen; no retraining.'); return
    assert torch.cuda.is_available(), 'CUDA required for this planned execution'
    OUT.mkdir(parents=True, exist_ok=True)
    design = digest(HERE / 'design-lock.json')
    state_path = OUT / 'execution.json'
    if state_path.exists():
        assert json.loads(state_path.read_text())['design_sha256'] == design
    else:
        save(state_path, {'design_sha256': design, 'started_unix': time.time(), 'command': sys.argv})
    data = {d: load(d, v['development']) for d, v in s.items()}
    entries = []
    for condition in p['conditions']:
        for spec in p['models']:
            candidates = []
            if spec['id'] != 'majority':
                for k, candidate in enumerate(spec['candidates']):
                    runs = []
                    for fold in range(3):
                        tr = {d: subset(v, [d+':'+i for i in s[d]['folds'][fold]['train']]) for d, v in data.items()}
                        va = combine([subset(v, [d+':'+i for i in s[d]['folds'][fold]['validation']]) for d, v in data.items()])
                        pool = training_pool(tr, condition, p['sampling_seed'])
                        for seed in (p['selection_seeds'] if spec['stochastic'] else [8]):
                            path = OUT / 'selection' / condition / spec['id'] / f'c{k}-fold{fold}-seed{seed}'
                            runs.append(fit(path, spec, candidate, seed, pool, va))
                    if all(r['status'] == 'complete' for r in runs):
                        for epoch in range(len(runs[0]['history'])):
                            candidates.append((selection_score([r['history'][epoch] for r in runs]), k, epoch+1))
                if not candidates:
                    save(OUT / 'failures' / f'{condition}-{spec["id"]}.json', {'error': 'No eligible candidate'})
                    continue
                best = candidates[0]
                for item in candidates[1:]:
                    if item[0] > best[0] + p['tie_tolerance']:
                        best = item
                score, k, epoch = best
            else:
                score, k, epoch = None, 0, 1
            save(OUT / 'choices' / condition / f'{spec["id"]}.json', {'candidate': k, 'epoch': epoch, 'development_score': score})
            pool = training_pool(data, condition, p['sampling_seed'])
            for seed in (p['final_seeds'] if spec['stochastic'] else [8]):
                path = OUT / 'final' / condition / spec['id'] / f'seed{seed}'
                result = fit(path, spec, spec['candidates'][k], seed, pool, epochs=epoch)
                if result['status'] == 'complete':
                    entries.append({'condition': condition, 'model': spec['id'], 'seed': seed,
                                    'path': str(path.relative_to(OUT))})
    # Complete reporting requires all 6*13 refits, with no silently dropped seeds.
    if len(entries) != 78:
        save(OUT / 'incomplete.json', {'completed_refits': len(entries), 'expected': 78})
        raise RuntimeError('Incomplete experiment: inspect recorded failures; do not score a partial ranking')
    paths = [f for f in (OUT / 'final').rglob('*') if f.is_file()]
    paths += list((OUT / 'choices').rglob('*.json'))
    save(OUT / 'models-lock.json', {'design_sha256': design, 'models': entries,
         'files': {str(f.relative_to(OUT)): digest(f) for f in paths}})


def verify_models():
    lock = json.loads((OUT / 'models-lock.json').read_text())
    assert lock['design_sha256'] == digest(HERE / 'design-lock.json')
    for name, sha in lock['files'].items():
        assert digest(OUT / name) == sha, name
    return lock


def predict(p, s):
    lock = verify_models()
    assert not (OUT / 'results.json').exists(), 'Scored results already exist; preserve them'
    tests = {d: load(d, v['test']) for d, v in s.items()}
    paths = []
    for entry in lock['models']:
        path = OUT / entry['path']; mid = entry['model']
        scaler = joblib.load(path / 'scaler.joblib')
        if mid == 'mlp':
            model = network(entry['seed'])
            model.load_state_dict(torch.load(path / 'model.pt', map_location='cuda', weights_only=True))
        else:
            model = joblib.load(path / 'model.joblib')
        for dataset, data in tests.items():
            dest = OUT / 'predictions' / entry['path'] / f'{dataset}.npz'
            if not dest.exists():
                start = time.monotonic()
                scores = prediction(model, scaler.transform(data[0]).astype('float32'), mid)
                decisions(scores)  # finite check only, no metrics
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, scores=scores, groups=data[2], rows=data[3],
                                    seconds=time.monotonic()-start)
                tmp.replace(dest)
            paths.append(dest)
    save(OUT / 'predictions-lock.json', {'models_lock_sha256': digest(OUT / 'models-lock.json'),
         'files': {str(f.relative_to(OUT)): digest(f) for f in paths}})


def score(p, s):
    lock = verify_models()
    plock = json.loads((OUT / 'predictions-lock.json').read_text())
    assert plock['models_lock_sha256'] == digest(OUT / 'models-lock.json')
    for name, sha in plock['files'].items():
        assert digest(OUT / name) == sha
    assert not (OUT / 'results.json').exists(), 'Existing results preserved'
    tests = {d: load(d, v['test']) for d, v in s.items()}
    results = []
    for entry in lock['models']:
        for dataset, data in tests.items():
            file = OUT / 'predictions' / entry['path'] / f'{dataset}.npz'
            saved = np.load(file)
            assert np.array_equal(saved['groups'], data[2]) and np.array_equal(saved['rows'], data[3])
            pred = decisions(saved['scores'])
            people = by_person(data[1], pred, data[2])
            eligible = [m['balanced_accuracy'] for m in people.values() if m['balanced_accuracy'] is not None]
            results.append({**entry, 'test_dataset': dataset, 'pooled': metric(data[1], pred), 'participants': people,
                            'mean_person_BA': float(np.mean(eligible)) if eligible else None,
                            'eligible_people': len(eligible), 'predict_seconds': float(saved['seconds'])})
    summaries = []
    for condition in p['conditions']:
        for spec in p['models']:
            for dataset in tests:
                rs = [r for r in results if r['condition'] == condition and r['model'] == spec['id'] and r['test_dataset'] == dataset]
                vals = [r['mean_person_BA'] for r in rs if r['mean_person_BA'] is not None]
                summaries.append({'condition': condition, 'model': spec['id'], 'dataset': dataset,
                                  'mean_person_BA': float(np.mean(vals)) if vals else None,
                                  'seed_SD': float(np.std(vals, ddof=1)) if len(vals)>1 else None})
    contrasts = []
    for spec in p['models']:
        for dataset in tests:
            for regime in ['full', 'equal']:
                for single in ['deap', 'seed']:
                    names = [f'mixed_{regime}', f'{single}_{regime}']
                    person_means = []
                    for condition in names:
                        rs = [r for r in results if r['condition']==condition and r['model']==spec['id'] and r['test_dataset']==dataset]
                        person_means.append({g: np.mean([r['participants'][g]['balanced_accuracy'] for r in rs])
                            for g in rs[0]['participants'] if rs[0]['participants'][g]['balanced_accuracy'] is not None})
                    people = sorted(person_means[0].keys() & person_means[1].keys())
                    delta = np.array([person_means[0][g]-person_means[1][g] for g in people])
                    estimate, interval = bootstrap_delta(delta)
                    contrasts.append({'model': spec['id'], 'dataset': dataset, 'contrast': ' minus '.join(names),
                                      'difference': estimate, 'descriptive_interval': interval,
                                      'n_participants': len(delta)})
    baseline_contrasts = []
    for condition in p['conditions']:
        for dataset in tests:
            base = next(r for r in results if r['condition']==condition and r['test_dataset']==dataset and r['model']=='majority')
            for spec in p['models'][1:]:
                rs = [r for r in results if r['condition']==condition and r['test_dataset']==dataset and r['model']==spec['id']]
                deltas = [np.mean([r['participants'][g]['balanced_accuracy'] for r in rs])-m['balanced_accuracy']
                          for g, m in base['participants'].items() if m['balanced_accuracy'] is not None]
                estimate, interval = bootstrap_delta(np.asarray(deltas))
                baseline_contrasts.append({'condition': condition, 'dataset': dataset, 'model': spec['id'],
                    'difference_from_majority': estimate, 'descriptive_interval': interval, 'n_participants': len(deltas)})
    save(OUT / 'results.json', {'runs': results, 'summaries': summaries, 'mixture_contrasts': contrasts,
         'baseline_contrasts': baseline_contrasts,
         'limitations': 'Only 6 DEAP and 3 SEED held-out people, one split, historically exposed datasets; descriptive intervals, not population evidence.'})


def bootstrap_delta(delta):
    if len(delta) == 0:
        return None, None
    rng = np.random.RandomState(20261028)
    boots = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(1)
    return float(delta.mean()), np.percentile(boots, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['preflight', 'train', 'predict', 'score'], default='preflight')
    args = parser.parse_args()
    p, s = verify()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with threadpool_limits(limits=4):
        {'preflight': preflight, 'train': train, 'predict': predict, 'score': score}[args.stage](p, s)


if __name__ == '__main__':
    main()
