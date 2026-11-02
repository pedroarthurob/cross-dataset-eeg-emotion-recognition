"""Frozen development-only repeated participant partitions; no held-out evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '4'
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import joblib
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/main_comparison_v2'))
import run as original
from prepare import digest, save, verify as verify_original
OUT = ROOT / 'diagnostics/mixing-robustness-v1'
PARTITION_SEEDS = [2026110201, 2026110202, 2026110203]
CONDITIONS = ['deap_equal', 'seed_equal', 'mixed_equal']


def make_splits(source):
    result = []
    for seed in PARTITION_SEEDS:
        banks = {}
        for dataset, data in source.items():
            ids = sorted(data['development'], key=int)
            order = np.random.RandomState(seed).permutation(ids).tolist()
            banks[dataset] = [{'fold': k, 'validation': held.tolist(),
                'train': [p for p in order if p not in held]}
                for k, held in enumerate(np.array_split(order, 3))]
        result.append({'split_seed': seed, 'datasets': banks})
    return result


def validate_splits(partitions, source):
    assert partitions == make_splits(source)
    for dataset, data in source.items():
        signatures = []
        original_signature = frozenset(frozenset(f['validation']) for f in data['folds'])
        for partition in partitions:
            folds = partition['datasets'][dataset]
            assert sorted(p for f in folds for p in f['validation']) == sorted(data['development'])
            for fold in folds:
                tr, va, test = map(set, [fold['train'], fold['validation'], data['test']])
                assert not tr & va and not (tr | va) & test
                assert tr | va == set(data['development'])
            signatures.append(frozenset(frozenset(f['validation']) for f in folds))
        assert len(set(signatures)) == 3
        assert original_signature not in signatures


def freeze():
    assert not (HERE / 'design-lock.json').exists(), 'Existing design preserved'
    base, source = verify_original()
    partitions = make_splits(source)
    validate_splits(partitions, source)
    spec = next(s for s in base['models'] if s['id'] == 'mlp')
    protocol = {'id': 'mixing-robustness-v1', 'exploratory_after_main_comparison': True,
        'development_participants': {d: s['development'] for d, s in source.items()},
        'excluded_original_test': {d: s['test'] for d, s in source.items()},
        'partition_seeds': PARTITION_SEEDS, 'conditions': CONDITIONS,
        'initialization_seeds': [8, 18], 'learning_rates': [.001, .0003], 'epochs': 30,
        'sampling_seed': base['sampling_seed'], 'model': spec, 'environment': base['environment'],
        'planned_fits': 108, 'primary_epoch': 30,
        'selection': 'No LR, epoch or partition selection; report both LRs separately',
        'test_policy': 'No original held-out examples or predictions loaded for training or evaluation',
        'summary': 'Average seeds within person; OOF mean persons per bank per partition; paired mixture contrasts; descriptive across repeated same people',
        'max_cpu_threads': 4, 'parallel_gpu_jobs': 1}
    save(HERE / 'protocol.json', protocol)
    save(HERE / 'splits.json', partitions)
    paths = sorted(HERE.glob('*.py')) + [HERE / n for n in ['README.md', 'protocol.json', 'splits.json']]
    paths += [ROOT / n for n in ['experiments/main_comparison_v2/run.py',
        'experiments/main_comparison_v2/prepare.py', 'experiments/main_comparison_v2/design-lock.json',
        'domain_alignment.py', 'transfer_evaluation.py', 'data_processor.py']]
    for dataset, data in source.items():
        for person in data['development']:
            folder = 'recovered-labels-v1' if dataset == 'DEAP' else 'preprocessed'
            paths += [ROOT / f'data/{dataset}/{folder}/labels_sub_{person}.npy',
                      ROOT / f'data/{dataset}/preprocessed/PSD_sub_{person}.npy']
    save(HERE / 'design-lock.json', {'files': {str(p.relative_to(ROOT)): digest(p) for p in paths}})
    print('Frozen before training:', HERE / 'design-lock.json', flush=True)


def verify():
    base, source = verify_original()
    lock = json.loads((HERE / 'design-lock.json').read_text())
    for name, sha in lock['files'].items():
        assert digest(ROOT / name) == sha, f'Changed locked input: {name}'
    p = json.loads((HERE / 'protocol.json').read_text())
    s = json.loads((HERE / 'splits.json').read_text())
    validate_splits(s, source)
    assert p['planned_fits'] == len(list(jobs(p, s))) == 108
    assert p['epochs'] == p['primary_epoch'] == 30
    assert p['conditions'] == CONDITIONS and p['partition_seeds'] == PARTITION_SEEDS
    assert p['initialization_seeds'] == [8, 18] and p['learning_rates'] == [.001, .0003]
    assert p['model'] == next(m for m in base['models'] if m['id'] == 'mlp')
    assert p['development_participants'] == {d: v['development'] for d, v in source.items()}
    return p, s


def jobs(p, s):
    for repeat, partition in enumerate(s):
        for fold in range(3):
            for condition in p['conditions']:
                for lr_id, lr in enumerate(p['learning_rates']):
                    for seed in p['initialization_seeds']:
                        yield {'repeat': repeat, 'split_seed': partition['split_seed'], 'fold': fold,
                               'condition': condition, 'lr_id': lr_id, 'learning_rate': lr, 'seed': seed}


def job_path(job):
    return OUT / 'fits' / f"repeat{job['repeat']}" / f"fold{job['fold']}" / job['condition'] / f"lr{job['lr_id']}-seed{job['seed']}"


def load_development(p):
    for dataset, people in p['development_participants'].items():
        assert not set(people) & set(p['excluded_original_test'][dataset])
    return {d: original.load(d, people) for d, people in p['development_participants'].items()}


def fold_data(data, partition, fold):
    train = {d: original.subset(v, [d + ':' + x for x in partition['datasets'][d][fold]['train']])
             for d, v in data.items()}
    validation = original.combine([original.subset(v, [d + ':' + x for x in partition['datasets'][d][fold]['validation']])
                                   for d, v in data.items()])
    assert not set(validation[2]) & set(original.combine(list(train.values()))[2])
    return train, validation


def preflight(p, s):
    data = load_development(p)
    counts = []
    for repeat, partition in enumerate(s):
        for fold in range(3):
            train, va = fold_data(data, partition, fold)
            pools = {c: original.training_pool(train, c, p['sampling_seed']) for c in p['conditions']}
            sizes = {c: len(v[1]) for c, v in pools.items()}
            assert len(set(sizes.values())) == 1
            for condition, pool in pools.items():
                assert not set(pool[2]) & set(va[2])
                assert (np.bincount(pool[1], minlength=2) > 0).all()
                if condition == 'mixed_equal':
                    assert sum(np.char.startswith(pool[2], 'DEAP:')) == len(pool[1]) // 2
                else:
                    assert all(g.startswith(condition.split('_')[0].upper() + ':') for g in pool[2])
            counts.append({'repeat': repeat, 'fold': fold, 'windows': sizes,
                           'validation_people': len(np.unique(va[2]))})
    result = {'planned_fits': 108, 'cuda_available': torch.cuda.is_available(),
              'training_started': False, 'original_test_excluded': True, 'folds': counts}
    save(OUT / 'preflight.json', result)
    print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def scores(net, x, device):
    net.eval()
    return np.concatenate([net(b).cpu().numpy() for b in
        torch.as_tensor(x, dtype=torch.float32, device=device).split(4096)])


def evaluation_loss(logits, y, weights):
    return float(torch.nn.functional.cross_entropy(torch.as_tensor(logits, dtype=torch.float64),
        torch.as_tensor(y, dtype=torch.long), weight=torch.as_tensor(weights, dtype=torch.float64)))


def eligible_mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fit(path, job, train, validation, design, epochs=30, device='cuda', progress=None):
    done = path / 'done.json'
    if done.exists():
        result = json.loads(done.read_text())
        assert result['design_sha256'] == design and result['job'] == job
        assert result['status'] == 'complete', f'Failed fit preserved: {path}'
        assert len(result['history']) == epochs
        for name, sha in result['artifacts'].items():
            assert digest(path / name) == sha, path / name
        return result
    path.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    history = []
    try:
        assert not set(train[2]) & set(validation[2])
        scaler = StandardScaler().fit(train[0])
        x = scaler.transform(train[0]).astype('float32')
        vx = scaler.transform(validation[0]).astype('float32')
        y, vy = train[1], validation[1]
        counts = np.bincount(y, minlength=2)
        assert (counts > 0).all()
        weights = len(y) / (2 * counts)
        # Identical layers and initialization order to original.network; CPU is for synthetic tests only.
        original.random.seed(job['seed']); np.random.seed(job['seed']); torch.manual_seed(job['seed'])
        if device == 'cuda':
            torch.cuda.manual_seed_all(job['seed'])
            torch.cuda.reset_peak_memory_stats()
        net = torch.nn.Sequential(torch.nn.Linear(160, 128), torch.nn.ReLU(), torch.nn.Dropout(.2),
            torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(.2), torch.nn.Linear(64, 2)).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=job['learning_rate'], weight_decay=.0005)
        tx = torch.as_tensor(x, device=device); ty = torch.as_tensor(y, device=device)
        tw = torch.as_tensor(weights, dtype=torch.float32, device=device)
        for epoch in range(1, epochs + 1):
            net.train()
            loss_sum, weight_sum = 0., 0.
            for ids in torch.randperm(len(y), device=device).split(256):
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(net(tx[ids]), ty[ids], weight=tw)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                loss.backward(); opt.step()
                denominator = float(tw[ty[ids]].sum())
                loss_sum += float(loss.detach()) * denominator; weight_sum += denominator
            train_logits = scores(net, x, device)
            val_logits = scores(net, vx, device)
            tp = original.by_person(y, original.decisions(train_logits), train[2])
            vp = original.by_person(vy, original.decisions(val_logits), validation[2])
            history.append({'epoch': epoch, 'optimization_loss_dropout': loss_sum / weight_sum,
                'training_loss_eval': evaluation_loss(train_logits, y, weights),
                'validation_loss_eval': evaluation_loss(val_logits, vy, weights),
                'training_mean_person_BA': {d: eligible_mean([m['balanced_accuracy'] for person, m in tp.items()
                    if person.startswith(d + ':')])
                    for d in ['DEAP', 'SEED'] if any(g.startswith(d + ':') for g in tp)},
                'validation': vp})
            print(str(path.relative_to(OUT)) if path.is_relative_to(OUT) else str(path), 'epoch', epoch, flush=True)
            if progress is not None:
                save(OUT / 'progress.json', {**progress, 'epoch': epoch, 'updated_unix': time.time()})
        joblib.dump(scaler, path / 'scaler.joblib')
        torch.save(net.cpu().state_dict(), path / 'model.pt')
        save(path / 'training-rows.json', {'counts': {str(g): int(np.sum(train[2] == g)) for g in np.unique(train[2])},
            'rows_sha256': __import__('hashlib').sha256(train[2].tobytes() + train[3].tobytes()).hexdigest(),
            'class_counts': counts.tolist(), 'validation_people': sorted(np.unique(validation[2]).tolist())})
        result = {'status': 'complete', 'job': job, 'design_sha256': design,
            'seconds': time.monotonic() - started, 'history': history,
            'peak_gpu_bytes': int(torch.cuda.max_memory_allocated()) if device == 'cuda' else None,
            'artifacts': {n: digest(path / n) for n in ['scaler.joblib', 'model.pt', 'training-rows.json']}}
        save(done, result)
        return result
    except Exception as error:
        save(done, {'status': 'failed', 'job': job, 'design_sha256': design,
                    'seconds': time.monotonic() - started, 'error': repr(error)})
        raise


def train(p, s):
    assert torch.cuda.is_available(), 'Planned execution requires CUDA'
    OUT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for path in [OUT / 'runner.lock', ROOT / 'diagnostics/main-comparison-v2/train-runner.lock']:
            handle = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f'Another training process holds {path}')
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                args = proc.read_bytes().split(b'\0')
            except OSError:
                continue
            assert not (any(a.endswith(b'main_comparison_v2/run.py') for a in args) and b'train' in args), 'Original training is active'
        if (OUT / 'completed-lock.json').exists():
            verify_completed(p, s); print('All fits already complete; preserved.'); return
        design = digest(HERE / 'design-lock.json')
        state = OUT / 'execution.json'
        if state.exists():
            assert json.loads(state.read_text())['design_sha256'] == design
        else:
            save(state, {'design_sha256': design, 'started_unix': time.time(), 'command': sys.argv})
        data = load_development(p)
        current = None
        completed = 0
        for job in jobs(p, s):
            key = job['repeat'], job['fold']
            if key != current:
                fold_train, va = fold_data(data, s[job['repeat']], job['fold'])
                pools = {c: original.training_pool(fold_train, c, p['sampling_seed']) for c in p['conditions']}
                assert len({len(v[1]) for v in pools.values()}) == 1
                current = key
            progress = {'status': 'running', 'job': job, 'completed': completed, 'total': 108}
            save(OUT / 'progress.json', {**progress, 'epoch': 0, 'updated_unix': time.time()})
            fit(job_path(job), job, pools[job['condition']], va, design, progress=progress)
            completed += 1
        paths = [f for f in (OUT / 'fits').rglob('*') if f.is_file()]
        save(OUT / 'completed-lock.json', {'design_sha256': design, 'completed_unix': time.time(),
             'fits': completed, 'files': {str(f.relative_to(OUT)): digest(f) for f in paths}})
        save(OUT / 'progress.json', {'status': 'complete', 'completed': completed, 'total': 108,
                                   'updated_unix': time.time()})


def verify_completed(p, s):
    lock = json.loads((OUT / 'completed-lock.json').read_text())
    assert lock['design_sha256'] == digest(HERE / 'design-lock.json') and lock['fits'] == 108
    for name, sha in lock['files'].items():
        assert digest(OUT / name) == sha, name
    records = []
    for job in jobs(p, s):
        r = json.loads((job_path(job) / 'done.json').read_text())
        assert r['status'] == 'complete' and r['job'] == job and len(r['history']) == 30
        records.append(r)
    return records


def summarize(p, s):
    records = verify_completed(p, s)
    target = OUT / 'results.json'
    if target.exists():
        assert json.loads(target.read_text())['completed_lock_sha256'] == digest(OUT / 'completed-lock.json')
        print('Existing summary preserved.'); return
    people, summaries, contrasts = [], [], []
    for repeat in range(3):
        for lr in p['learning_rates']:
            for condition in p['conditions']:
                runs = [r for r in records if r['job']['repeat'] == repeat and
                        r['job']['learning_rate'] == lr and r['job']['condition'] == condition]
                collected = {}
                for r in runs:
                    for person, metrics in r['history'][29]['validation'].items():
                        collected.setdefault(person, []).append((r['job']['fold'], metrics))
                assert len(collected) == 38 and all(len(v) == 2 for v in collected.values())
                for person, values in collected.items():
                    assert len({f for f, _ in values}) == 1
                    metrics = {}
                    for name in ['balanced_accuracy', 'accuracy', 'macro_f1']:
                        vals = [m[name] for _, m in values if m[name] is not None]
                        metrics[name] = float(np.mean(vals)) if vals else None
                    people.append({'repeat': repeat, 'learning_rate': lr, 'condition': condition,
                                   'participant': person, 'dataset': person.split(':')[0],
                                   'fold': values[0][0], **metrics})
                for dataset in ['DEAP', 'SEED']:
                    rs = [r for r in people if r['repeat'] == repeat and r['learning_rate'] == lr
                          and r['condition'] == condition and r['dataset'] == dataset]
                    summaries.append({'repeat': repeat, 'learning_rate': lr, 'condition': condition,
                        'dataset': dataset, 'mean_person_BA': eligible_mean([r['balanced_accuracy'] for r in rs]),
                        'n_people': len(rs), 'eligible_people': sum(r['balanced_accuracy'] is not None for r in rs),
                        'fold_BA': [eligible_mean([r['balanced_accuracy'] for r in rs if r['fold'] == f]) for f in range(3)]})
            for dataset in ['DEAP', 'SEED']:
                mixed = {r['participant']: r for r in people if r['repeat'] == repeat and
                         r['learning_rate'] == lr and r['condition'] == 'mixed_equal' and r['dataset'] == dataset}
                for single in ['deap_equal', 'seed_equal']:
                    isolated = {r['participant']: r for r in people if r['repeat'] == repeat and
                        r['learning_rate'] == lr and r['condition'] == single and r['dataset'] == dataset}
                    ds = [(person, v['balanced_accuracy'] - isolated[person]['balanced_accuracy'], v['fold'])
                          for person, v in mixed.items() if v['balanced_accuracy'] is not None and
                          isolated[person]['balanced_accuracy'] is not None]
                    contrasts.append({'repeat': repeat, 'learning_rate': lr, 'dataset': dataset,
                        'contrast': 'mixed_equal minus ' + single, 'difference': eligible_mean([v for _, v, _ in ds]),
                        'n_people': len(ds), 'improved': sum(v > 1e-6 for _, v, _ in ds),
                        'worsened': sum(v < -1e-6 for _, v, _ in ds),
                        'fold_differences': [eligible_mean([v for _, v, f in ds if f == fold]) for fold in range(3)],
                        'participant_differences': {person: v for person, v, _ in ds}})
    assert len(people) == 684 and len(summaries) == 36 and len(contrasts) == 24
    save(target, {'completed_lock_sha256': digest(OUT / 'completed-lock.json'), 'primary_epoch': 30,
        'participants': people, 'summaries': summaries, 'contrasts': contrasts,
        'limitations': 'Exploratory development-only repeated partitions of the SAME 38 people; no independent test, no LR/epoch selection, no p-values.'})
    print('Development-only summary saved:', target, flush=True)


def monitor():
    os.environ['TZ'] = 'America/Fortaleza'; time.tzset()
    try:
        while True:
            print('\033[2J\033[H', end='')
            print('ESTABILIDADE DA MISTURA - 108 AJUSTES MLP - desenvolvimento apenas')
            records = [json.loads(p.read_text()) for p in (OUT / 'fits').rglob('done.json')]
            ok = sum(r['status'] == 'complete' for r in records)
            bad = len(records) - ok
            print(time.strftime('%d/%m/%Y %H:%M:%S'), '| Concluidos:', ok, '/108 | Falhas:', bad)
            state = OUT / 'execution.json'
            if state.exists():
                elapsed = int(time.time() - json.loads(state.read_text())['started_unix'])
                print(f'Tempo desde inicio: {elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}')
            status = OUT / 'progress.json'
            if status.exists():
                info = json.loads(status.read_text())
                print('Estado registrado:', info['status'], '| idade:', round(time.time()-info['updated_unix']), 's')
                if 'job' in info:
                    print('Ajuste:', json.dumps(info['job']), '| epoca:', info['epoch'], '/30')
            for repeat in range(3):
                print('Particao', repeat, ':', ', '.join(c + ' ' + str(sum(r['status'] == 'complete' and
                    r['job']['repeat'] == repeat and r['job']['condition'] == c for r in records)) + '/12' for c in CONDITIONS))
            if (OUT / 'runner-exit-code.txt').exists():
                print('Codigo de saida:', (OUT / 'runner-exit-code.txt').read_text().strip())
            if (OUT / 'results.json').exists():
                print('Resumo concluido: diagnostics/mixing-robustness-v1/results.json')
            if bad:
                for r in records:
                    if r['status'] != 'complete': print('FALHA:', r['job'], r.get('error'))
            print('\nFechar ESTA janela ou Ctrl+C encerra apenas o monitor. Atualizacao: 5 s.', flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['freeze', 'preflight', 'train', 'summarize', 'monitor'], default='preflight')
    args = parser.parse_args()
    if args.stage == 'monitor':
        monitor(); return
    if args.stage == 'freeze':
        freeze(); return
    p, s = verify()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    with threadpool_limits(limits=4):
        {'preflight': preflight, 'train': train, 'summarize': summarize}[args.stage](p, s)


if __name__ == '__main__':
    main()
