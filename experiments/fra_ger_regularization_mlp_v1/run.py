"""Exploratory nested participant validation; default preflight never trains."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '4'
import argparse
import copy
from collections import Counter
from contextlib import contextmanager
import csv
import fcntl
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import warnings

import joblib
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/fra-ger-regularization-mlp-v1'
SUMMARY = ROOT / 'results/fra-ger-regularization-mlp-v1'
BASE_HERE = ROOT / 'experiments/fra_ger_logistic_v1'
spec = importlib.util.spec_from_file_location('fra_ger_base_reader', BASE_HERE / 'run.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
save, digest, now = base.save, base.digest, base.now
CONDITIONS, DATASETS = base.CONDITIONS, base.DATASETS
C_VALUES = [0.0001, 0.01, 1.0]
DECAYS = [0.01, 0.001]
INNER_SEEDS = [8, 18]
FINAL_SEEDS = [8, 18, 28]
MAX_EPOCHS = 30


def nested_splits(outer):
    result = []
    for fold in outer:
        rng = np.random.RandomState(2026110701 + fold['fold'])
        divided = {d: np.array_split(rng.permutation(sorted(fold['datasets'][d]['train'])), 2) for d in DATASETS}
        inner = [{'fold': 100 + 10 * fold['fold'] + j, 'inner': j,
                  'datasets': {d: {'train': sorted(map(int, divided[d][1-j])),
                                   'test': sorted(map(int, divided[d][j]))} for d in DATASETS}}
                 for j in range(2)]
        result.append({'outer': copy.deepcopy(fold), 'inner': inner})
    validate_nested(result)
    return result


def validate_nested(splits):
    base.validate_splits([s['outer'] for s in splits])
    for item in splits:
        for d in DATASETS:
            seen = []
            outside = set(item['outer']['datasets'][d]['test'])
            development = set(item['outer']['datasets'][d]['train'])
            for inner in item['inner']:
                tr, va = set(inner['datasets'][d]['train']), set(inner['datasets'][d]['test'])
                assert len(tr) == len(va) == 3 and not tr & va
                assert tr | va == development and not (tr | va) & outside
                seen.extend(va)
            assert sorted(seen) == sorted(development)


def environment():
    return {**base.environment(), 'torch': torch.__version__}


def freeze():
    if (HERE / 'design-lock.json').exists():
        raise FileExistsError('New design already frozen')
    old_p, outer, manifest = base.verify()
    splits = nested_splits(outer)
    protocol = {'id': 'fra-ger-regularization-mlp-v1', 'prepared_on': '2026-11-07',
        'authorization': 'User explicitly requested stronger regularization and small neural net with participant validation',
        'exploratory': True, 'prior_test_results_already_seen': True,
        'conditions': list(CONDITIONS), 'features': old_p['features'], 'classes': old_p['classes'],
        'environment': environment(), 'logistic_candidates_C': C_VALUES, 'mlp_candidates_weight_decay': DECAYS,
        'inner_seeds': INNER_SEEDS, 'final_seeds': FINAL_SEEDS, 'max_epochs': MAX_EPOCHS,
        'mlp': {'dimensions': [310, 64, 3], 'dropout': 0.3, 'lr': 0.001, 'batch_size': 512},
        'logistic': old_p['model'], 'tie_tolerance': 1e-6, 'bootstrap_seed': 2026110702,
        'selection': 'equal mean of per-base mean participant validation BA across both inner folds and seeds',
        'epoch_selection': 'one common epoch/configuration per outer fold and condition; earliest epoch on tie',
        'budget': {'logistic_selection': 144, 'logistic_final': 24, 'mlp_selection': 192,
                   'mlp_final': 72, 'total_learned': 432, 'majority_baselines': 24},
        'stop_rule': 'report complete grid; no test-driven expansion',
        'limitations': old_p['limitations'] + ['Extension motivated after seeing prior scores; same outer participants',
            'Only 3 people/base in each inner validation fold; selected configurations may be unstable']}
    save(HERE / 'protocol.json', protocol)
    save(HERE / 'splits.json', splits)
    save(HERE / 'input-manifest.json', manifest)
    paths = list(HERE.glob('*.py')) + [HERE / f for f in ('README.md','protocol.json','splits.json','input-manifest.json')]
    paths += [ROOT / path for path in json.loads((BASE_HERE / 'design-lock.json').read_text())['files']]
    paths += [BASE_HERE / 'design-lock.json']
    save(HERE / 'design-lock.json', {'created_at': now(), 'training_started': False,
        'files': {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(paths))}})
    print('New extension frozen. No training in freeze.', flush=True)


def verify():
    lock = json.loads((HERE / 'design-lock.json').read_text())
    for file, expected in lock['files'].items():
        if digest(ROOT / file) != expected:
            raise ValueError('Changed frozen dependency: ' + file)
    p = json.loads((HERE / 'protocol.json').read_text())
    assert environment() == p['environment']
    _, outer, old_manifest = base.verify()
    manifest = json.loads((HERE / 'input-manifest.json').read_text())
    assert manifest == old_manifest
    splits = json.loads((HERE / 'splits.json').read_text())
    validate_nested(splits)
    assert [s['outer'] for s in splits] == outer
    return p, splits, manifest


def person_scores(data, rows, y, pred):
    people = {}
    per_base = {}
    for d in DATASETS:
        local_d = np.flatnonzero(data['dataset'][rows] == d)
        values = []
        for person in np.unique(data['person'][rows][local_d]):
            local = local_d[data['person'][rows][local_d] == person]
            cm = np.zeros((3, 3), dtype=np.int64)
            np.add.at(cm, (y[local], pred[local]), 1)
            counts = cm.sum(axis=1)
            ba = float(np.mean(np.diag(cm) / counts)) if np.all(counts) else None
            people[f'{d}:{int(person)}'] = ba
            if ba is not None:
                values.append(ba)
        if values:
            per_base[d] = float(np.mean(values))
    selection = float(np.mean(list(per_base.values()))) if set(per_base) == set(DATASETS) else None
    return {'participants': people, 'per_base': per_base, 'selection_score': selection}


def choose(records, family, tolerance=1e-6):
    candidates = C_VALUES if family == 'logistic' else DECAYS
    best = None
    for candidate in candidates:
        runs = [r for r in records if r['candidate'] == candidate]
        expected = 2 if family == 'logistic' else 4
        assert len(runs) == expected and all(r['status'] == 'complete' for r in runs)
        epochs = 1 if family == 'logistic' else MAX_EPOCHS
        for epoch in range(epochs):
            scores = [r['history'][epoch]['validation']['selection_score'] for r in runs]
            if any(s is None for s in scores):
                raise ValueError('Both bases required in validation')
            value = float(np.mean(scores))
            if best is None or value > best['validation_score'] + tolerance:
                best = {'family': family, 'candidate': candidate, 'epoch': epoch+1,
                        'validation_score': value, 'validation_fits': [r['path'] for r in runs]}
    return best


class SmallNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(310, 64), torch.nn.ReLU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(64, 3))

    def forward(self, x):
        return self.network(x)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def net_logits(net, x):
    net.eval()
    return torch.cat([net(chunk) for chunk in x.split(4096)], dim=0)


def tensor_scores(net, x, y, weights, data, rows):
    logits = net_logits(net, x)
    loss = float(torch.nn.functional.cross_entropy(logits, y, weight=weights).item())
    result = person_scores(data, rows, y.cpu().numpy(), logits.argmax(1).cpu().numpy())
    result['weighted_loss'] = loss
    return result


def fit(folder, job, data, rows, validation, p, epochs):
    if (folder / 'done.json').exists():
        record = json.loads((folder / 'done.json').read_text())
        assert record['design_sha256'] == digest(HERE / 'design-lock.json') and record['job'] == job
        for file, expected in record['files'].items():
            assert digest(folder / file) == expected
        return record
    if folder.exists():
        raise FileExistsError('Incomplete fit preserved for inspection: ' + str(folder))
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    print(f'{now()} {job["stage"]} outer={job["outer"]} {job["condition"]} {job["family"]} candidate={job["candidate"]} inner={job["inner"]} seed={job["seed"]} n={len(rows)} epochs={epochs}', flush=True)
    weights_dict = base.class_weights(data['y'][rows])
    scaler = StandardScaler()
    x = scaler.fit_transform(data['x'][rows])
    y = data['y'][rows]
    xv = scaler.transform(data['x'][validation]) if validation is not None else None
    history = []
    if job['family'] == 'logistic':
        model = LogisticRegression(**{**p['logistic'], 'C': job['candidate']}, class_weight=weights_dict)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(x, y)
        assert np.isfinite(model.coef_).all()
        entry = {'epoch': 1, 'train': person_scores(data, rows, y, model.predict(x))}
        if validation is not None:
            entry['validation'] = person_scores(data, validation, data['y'][validation], model.predict(xv))
        history.append(entry)
        payload = {'family': 'logistic', 'model': model, 'scaler': scaler}
        iterations = model.n_iter_.tolist()
    else:
        assert torch.cuda.is_available()
        seed_everything(job['seed'])
        device = torch.device('cuda')
        tx = torch.as_tensor(x, dtype=torch.float32, device=device)
        ty = torch.as_tensor(y, dtype=torch.long, device=device)
        tv = torch.as_tensor(xv, dtype=torch.float32, device=device) if xv is not None else None
        yv = torch.as_tensor(data['y'][validation], dtype=torch.long, device=device) if validation is not None else None
        weights = torch.tensor([weights_dict[i] for i in range(3)], dtype=torch.float32, device=device)
        net = SmallNet().to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=job['candidate'])
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, epochs+1):
            net.train()
            order = torch.randperm(len(tx), device=device)
            loss_sum, denominator = 0.0, 0.0
            for batch in order.split(512):
                logits = net(tx[batch])
                loss = torch.nn.functional.cross_entropy(logits, ty[batch], weight=weights)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                denom = float(weights[ty[batch]].sum().item())
                loss_sum += float(loss.item()) * denom
                denominator += denom
            with torch.no_grad():
                entry = {'epoch': epoch, 'train_minibatch_weighted_loss': loss_sum / denominator,
                         'train': tensor_scores(net, tx, ty, weights, data, rows)}
                if validation is not None:
                    entry['validation'] = tensor_scores(net, tv, yv, weights, data, validation)
            history.append(entry)
        assert all(torch.isfinite(v).all() for v in net.state_dict().values())
        payload = {'family': 'mlp', 'state_dict': {k: v.detach().cpu() for k, v in net.state_dict().items()},
                   'scaler': scaler, 'epochs': epochs}
        iterations = [epochs]
        peak = int(torch.cuda.max_memory_allocated())
        del net, optimizer, tx, ty, tv, yv, weights
    counts = np.bincount(y, minlength=3)
    payload['majority'] = int(np.argmax(counts))
    joblib.dump(payload, folder / 'model.joblib')
    np.save(folder / 'training-rows.npy', rows, allow_pickle=False)
    files = ['model.joblib', 'training-rows.npy']
    if validation is not None:
        np.save(folder / 'validation-rows.npy', validation, allow_pickle=False)
        files.append('validation-rows.npy')
    record = {'status': 'complete', 'job': job, 'candidate': job['candidate'], 'family': job['family'],
        'path': folder.relative_to(OUT).as_posix(), 'design_sha256': digest(HERE / 'design-lock.json'),
        'n_training': len(rows), 'class_counts': counts.tolist(), 'class_weights': weights_dict,
        'history': history, 'iterations': iterations, 'majority': payload['majority'],
        'seconds': time.monotonic() - t0, 'finished_at': now(),
        'peak_gpu_bytes': peak if job['family'] == 'mlp' else None,
        'files': {f: digest(folder / f) for f in files}}
    save(folder / 'done.json', record)
    return record


def preflight(p, splits, data):
    assert torch.cuda.is_available(), 'CUDA required for planned MLP execution'
    counts = []
    for item in splits:
        outside = base.test_rows(data, item['outer'])
        stages = [('outer', item['outer'])] + [(f'inner{i}', f) for i, f in enumerate(item['inner'])]
        for stage, fold in stages:
            val = base.test_rows(data, fold)
            pools = base.training_pools(data, fold)
            if stage.startswith('inner'):
                assert not np.intersect1d(val, outside).size
            for rows in pools.values():
                assert not np.intersect1d(rows, val).size and not np.intersect1d(rows, outside).size
                base.class_weights(data['y'][rows])
            counts.append({'outer': item['outer']['fold'], 'stage': stage,
                'windows': {c: len(rows) for c, rows in pools.items()}, 'evaluation_windows': len(val)})
    report = {'training_started': False, 'cuda': torch.cuda.get_device_name(0), 'shape': list(data['x'].shape),
              'budget': p['budget'], 'counts': counts}
    if not (OUT / 'preflight.json').exists():
        save(OUT / 'preflight.json', report)
    print(json.dumps(report, indent=2), flush=True)


def artifact_lock(filename):
    lock = json.loads((OUT / filename).read_text())
    assert lock['design_sha256'] == digest(HERE / 'design-lock.json')
    for file, expected in lock['files'].items():
        if digest(OUT / file) != expected:
            raise ValueError('Changed artifact: ' + file)
    return lock


def train(p, splits, data):
    if (OUT / 'models-lock.json').exists():
        artifact_lock('models-lock.json')
        print('All final models already frozen; no training.')
        return
    records, finals, selections = [], [], []
    for item in splits:
        outer = item['outer']
        outer_id = outer['fold']
        inner_pools = [base.training_pools(data, f) for f in item['inner']]
        outer_pools = base.training_pools(data, outer)
        validations = [base.test_rows(data, f) for f in item['inner']]
        for condition in CONDITIONS:
            for family, candidates in [('logistic', C_VALUES), ('mlp', DECAYS)]:
                selected_runs = []
                for candidate_id, candidate in enumerate(candidates):
                    for inner_id in range(2):
                        for seed in ([8] if family == 'logistic' else INNER_SEEDS):
                            job = {'stage': 'selection', 'outer': outer_id, 'condition': condition, 'family': family,
                                   'candidate': candidate, 'inner': inner_id, 'seed': seed}
                            path = OUT / 'selection' / f'outer{outer_id}' / condition / family / f'c{candidate_id}-inner{inner_id}-seed{seed}'
                            record = fit(path, job, data, inner_pools[inner_id][condition], validations[inner_id], p,
                                         1 if family == 'logistic' else MAX_EPOCHS)
                            selected_runs.append(record)
                            records.append(record)
                chosen = choose(selected_runs, family)
                selection = {'outer': outer_id, 'condition': condition, **chosen}
                selection_path = OUT / 'selections' / f'outer{outer_id}' / condition / (family + '.json')
                if selection_path.exists():
                    assert json.loads(selection_path.read_text()) == selection
                else:
                    save(selection_path, selection)
                selections.append(selection)
                for seed in ([8] if family == 'logistic' else FINAL_SEEDS):
                    job = {'stage': 'final', 'outer': outer_id, 'condition': condition, 'family': family,
                           'candidate': chosen['candidate'], 'inner': None, 'seed': seed}
                    folder = OUT / 'fits' / f'outer{outer_id}' / condition / family / f'seed{seed}'
                    record = fit(folder, job, data, outer_pools[condition], None, p,
                                 chosen['epoch'] if family == 'mlp' else 1)
                    finals.append(record)
                    records.append(record)
        print(f'{now()} COMPLETED outer {outer_id+1}/4; finished fits {len(records)}/432', flush=True)
    assert len(records) == 432 and len(finals) == 96 and len(selections) == 48
    paths = [OUT / r['path'] / f for r in records for f in list(r['files']) + ['done.json']]
    paths += sorted((OUT / 'selections').rglob('*.json'))
    save(OUT / 'models-lock.json', {'design_sha256': digest(HERE / 'design-lock.json'),
        'frozen_at': now(), 'models': [{'path': r['path'], 'job': r['job']} for r in finals],
        'completed_fits': 432, 'selections': selections,
        'files': {path.relative_to(OUT).as_posix(): digest(path) for path in paths}})
    print('All 96 final models frozen before external predictions.', flush=True)


def predict(p, splits, data):
    lock = artifact_lock('models-lock.json')
    if (OUT / 'predictions-lock.json').exists():
        artifact_lock('predictions-lock.json')
        return
    files = []
    for entry in lock['models']:
        job = entry['job']
        target = OUT / 'predictions' / f'outer{job["outer"]}' / job['condition'] / f'{job["family"]}-seed{job["seed"]}.npz'
        if target.exists():
            raise FileExistsError('Existing unlocked prediction preserved: ' + str(target))
        rows = base.test_rows(data, splits[job['outer']]['outer'])
        saved = joblib.load(OUT / entry['path'] / 'model.joblib')
        x = saved['scaler'].transform(data['x'][rows])
        if job['family'] == 'logistic':
            probs = saved['model'].predict_proba(x)
        else:
            net = SmallNet().cuda()
            net.load_state_dict(saved['state_dict'])
            with torch.no_grad():
                probs = net_logits(net, torch.as_tensor(x, dtype=torch.float32, device='cuda')).softmax(1).cpu().numpy()
            del net
        assert np.isfinite(probs).all() and probs.shape == (len(rows), 3)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, rows=rows, probabilities=probs,
            majority=np.full(len(rows), saved['majority'], dtype=np.int8))
        files.append(target)
    save(OUT / 'predictions-lock.json', {'design_sha256': digest(HERE / 'design-lock.json'),
        'models_lock_sha256': digest(OUT / 'models-lock.json'), 'frozen_at': now(), 'scores_computed': False,
        'files': {path.relative_to(OUT).as_posix(): digest(path) for path in files}})
    print('All 96 external prediction files frozen, before scores.', flush=True)


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None
    rng = np.random.RandomState(2026110702)
    boots = rng.choice(values, size=(10000, len(values)), replace=True).mean(1)
    return float(values.mean()), np.percentile(boots, [2.5,97.5]).tolist()


def score(p, splits, data):
    models = artifact_lock('models-lock.json')
    plock = artifact_lock('predictions-lock.json')
    assert plock['models_lock_sha256'] == digest(OUT / 'models-lock.json')
    if (OUT / 'results.json').exists() or SUMMARY.exists():
        raise FileExistsError('Existing scores preserved')
    people, sessions, pooled = [], [], []
    for condition in CONDITIONS:
        for family, seeds in [('logistic',[8]), ('mlp',FINAL_SEEDS), ('majority',[8])]:
            for seed in seeds:
                pred = np.full(len(data['y']), -1, dtype=np.int64)
                coverage = np.zeros(len(pred), dtype=np.int8)
                for item in splits:
                    fold = item['outer']['fold']
                    filename = f'{family if family != "majority" else "logistic"}-seed{seed}.npz'
                    with np.load(OUT / 'predictions' / f'outer{fold}' / condition / filename, allow_pickle=False) as packed:
                        rows = packed['rows']
                        assert np.array_equal(rows, base.test_rows(data, item['outer']))
                        pred[rows] = packed['majority'] if family == 'majority' else packed['probabilities'].argmax(1)
                        coverage[rows] += 1
                assert np.all(coverage == 1) and np.all(pred >= 0)
                for d in DATASETS:
                    cohort = np.flatnonzero(data['dataset'] == d)
                    pooled.append({'condition': condition, 'family': family, 'seed': seed, 'dataset': d,
                                   **base.metrics(data['y'][cohort], pred[cohort])})
                    for person in range(1,9):
                        rows = cohort[data['person'][cohort] == person]
                        people.append({'condition': condition, 'family': family, 'seed': seed, 'dataset': d,
                                       'person': person, **base.metrics(data['y'][rows], pred[rows])})
                        for session in np.unique(data['session'][rows]):
                            subset = rows[data['session'][rows] == session]
                            sessions.append({'condition': condition, 'family': family, 'seed': seed, 'dataset': d,
                                'person': person, 'session': int(session), **base.metrics(data['y'][subset], pred[subset])})
    person_means, summaries = [], []
    for condition in CONDITIONS:
        for family in ('logistic','mlp','majority'):
            for d in DATASETS:
                rs = [r for r in people if r['condition'] == condition and r['family'] == family and r['dataset'] == d]
                seeds = sorted({r['seed'] for r in rs})
                means = []
                for person in range(1,9):
                    group = [r for r in rs if r['person'] == person]
                    eligible = [r['balanced_accuracy'] for r in group if r['balanced_accuracy'] is not None]
                    mean = {'condition': condition, 'family': family, 'dataset': d, 'person': person,
                        'balanced_accuracy': float(np.mean(eligible)) if len(eligible) == len(group) else None,
                        'accuracy': float(np.mean([r['accuracy'] for r in group])),
                        'macro_f1': float(np.mean([r['macro_f1'] for r in group]))}
                    means.append(mean)
                    person_means.append(mean)
                vals = [r['balanced_accuracy'] for r in means if r['balanced_accuracy'] is not None]
                seed_means = {str(seed): float(np.mean([r['balanced_accuracy'] for r in rs if r['seed'] == seed and r['balanced_accuracy'] is not None])) for seed in seeds}
                summaries.append({'condition': condition, 'family': family, 'dataset': d,
                    'mean_person_BA': float(np.mean(vals)) if vals else None, 'eligible_people': len(vals),
                    'seed_means': seed_means, 'seed_SD': float(np.std(list(seed_means.values()), ddof=1)) if len(seeds)>1 else None,
                    'SD_between_people': float(np.std(vals, ddof=1)) if len(vals)>1 else None,
                    'mean_person_accuracy': float(np.mean([r['accuracy'] for r in means])),
                    'mean_person_macro_f1': float(np.mean([r['macro_f1'] for r in means]))})
    lookup = {(r['condition'],r['family'],r['dataset'],r['person']):r['balanced_accuracy'] for r in person_means}
    contrasts = []
    for family in ('logistic','mlp'):
        for d in DATASETS:
            for regime in ('full','equal'):
                for single in ('fra','ger'):
                    differences = {str(i): lookup[(f'mixed_{regime}',family,d,i)]-lookup[(f'{single}_{regime}',family,d,i)]
                        for i in range(1,9) if lookup[(f'mixed_{regime}',family,d,i)] is not None and lookup[(f'{single}_{regime}',family,d,i)] is not None}
                    delta, interval = bootstrap(list(differences.values()))
                    contrasts.append({'kind':'mixing','family':family,'dataset':d,'regime':regime,
                        'contrast':f'mixed_{regime} minus {single}_{regime}', 'primary':single.upper()==d,
                        'difference':delta,'descriptive_interval':interval,'person_differences':differences,
                        'improved':sum(v>1e-6 for v in differences.values()),'worsened':sum(v < -1e-6 for v in differences.values())})
    for condition in CONDITIONS:
        for d in DATASETS:
            differences = {str(i): lookup[(condition,'mlp',d,i)]-lookup[(condition,'logistic',d,i)] for i in range(1,9)}
            delta, interval = bootstrap(list(differences.values()))
            contrasts.append({'kind':'model','dataset':d,'condition':condition,'contrast':'mlp minus selected logistic',
                'difference':delta,'descriptive_interval':interval,'person_differences':differences})
    previous_path = ROOT / 'results/fra-ger-logistic-v1/results.json'
    previous = json.loads(previous_path.read_text())
    prior_lookup = {(r['condition'],r['dataset'],r['person']):r['balanced_accuracy'] for r in previous['participants'] if r['model']=='logistic'}
    for condition in CONDITIONS:
        for d in DATASETS:
            differences = {str(i): lookup[(condition,'logistic',d,i)]-prior_lookup[(condition,d,i)] for i in range(1,9)}
            delta, interval = bootstrap(list(differences.values()))
            contrasts.append({'kind':'prior','dataset':d,'condition':condition,'contrast':'selected logistic minus prior C=1',
                'difference':delta,'descriptive_interval':interval,'person_differences':differences})
    completed = [json.loads(path.read_text()) for directory in ('selection','fits') for path in (OUT/directory).rglob('done.json')]
    assert len(completed)==432 and len(people)==480 and len(person_means)==288
    result = {'protocol':p['id'],'scored_at':now(),'predictions_lock_sha256':digest(OUT/'predictions-lock.json'),
        'prior_results_sha256':digest(previous_path),'summaries':summaries,'participants':people,
        'participant_seed_means':person_means,'sessions':sessions,'pooled':pooled,'contrasts':contrasts,
        'selected':models['selections'],'fit_seconds_sum':sum(r['seconds'] for r in completed),
        'completed_fits':len(completed),'limitations':p['limitations']}
    save(OUT/'results.json',result)
    SUMMARY.mkdir()
    save(SUMMARY/'results.json',result)
    for name, rows in [('metric-summary.csv',summaries),('participant-metrics.csv',people),
                       ('participant-seed-means.csv',person_means),('contrasts.csv',contrasts),('selected-configurations.csv',models['selections'])]:
        fields = sorted({k for row in rows for k,v in row.items() if not isinstance(v,(list,dict))})
        with (SUMMARY/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print('Complete extension scored; no further training or selection.',flush=True)
    print(json.dumps(summaries,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('freeze','preflight','train','predict','score'),default='preflight')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='freeze':
            freeze();return
        p,splits,manifest=verify()
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        data=base.load_data(manifest)
        with threadpool_limits(limits=4):
            {'preflight':preflight,'train':train,'predict':predict,'score':score}[args.stage](p,splits,data)


if __name__=='__main__':
    main()
