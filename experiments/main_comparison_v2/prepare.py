"""Create/verify the amended design. Does not fit models or calculate scores."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/main-comparison-v2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def splits():
    result = {}
    for name, ids, ntest in [('DEAP', [f'{i:02d}' for i in range(1, 33)], 6),
                             ('SEED', [str(i) for i in range(1, 16)], 3)]:
        order = np.random.RandomState(20261028).permutation(ids).tolist()
        test, dev = order[:ntest], order[ntest:]
        result[name] = {'test': test, 'development': dev, 'folds': []}
        for k, held in enumerate(np.array_split(dev, 3)):
            result[name]['folds'].append({'fold': k, 'validation': held.tolist(),
                'train': [p for p in dev if p not in held]})
    return result


def validate(p, s):
    assert s == splits()
    assert p['protocol_id'] == 'main-comparison-v2'
    assert len(p['conditions']) == 6
    assert p['budget']['maximum_fits'] == 330
    for name, data in s.items():
        assert not set(data['test']) & set(data['development'])
        assert len(set(data['test'] + data['development'])) == (32 if name == 'DEAP' else 15)
        held = [x for f in data['folds'] for x in f['validation']]
        assert sorted(held) == sorted(data['development'])
        for f in data['folds']:
            assert not set(f['train']) & set(f['validation'])
            assert set(f['train'] + f['validation']) == set(data['development'])
    models = p['models'][1:]
    selection = sum(len(m['candidates']) * 3 * (2 if m['stochastic'] else 1) for m in models)
    final = sum(5 if m['stochastic'] else 1 for m in models) + 1
    assert (selection + final) * len(p['conditions']) == 330


def verify():
    p = json.loads((HERE / 'protocol.json').read_text())
    s = json.loads((HERE / 'splits.json').read_text())
    validate(p, s)
    lock = json.loads((HERE / 'design-lock.json').read_text())
    for file, sha in lock['files'].items():
        assert digest(ROOT / file) == sha, f'Changed locked file: {file}'
    # Reuse and verify the audited input fingerprints, preserving v1 intact.
    ref = json.loads((ROOT / 'diagnostics/main-comparison-v1-plan/input-reference.json').read_text())
    for file, sha in ref['files'].items():
        assert digest(ROOT / file) == sha, f'Changed input: {file}'
    from importlib.metadata import version
    assert sys.version.split()[0] == p['environment']['python']
    for package, pinned in p['environment'].items():
        if package != 'python':
            assert version(package) == pinned
    return p, s


def freeze():
    assert not (HERE / 'design-lock.json').exists(), 'Existing design preserved'
    old = json.loads((HERE.parent / 'main_comparison_v1/protocol.json').read_text())
    p = {
        'protocol_id': 'main-comparison-v2', 'supersedes': 'v1 design only; no v1 model was trained',
        'question': 'Does joint DEAP+SEED supervised training improve unseen-participant emotion recognition?',
        'conditions': ['deap_full', 'seed_full', 'mixed_full', 'deap_equal', 'seed_equal', 'mixed_equal'],
        'features': old['features'], 'datasets': old['datasets'],
        'models': old['models'], 'environment': old['environment'],
        'split_seed': 20261028, 'selection_seeds': [8, 18], 'final_seeds': [8, 18, 28, 38, 48],
        'selection_metric': 'equal mean of DEAP and SEED mean-participant validation BA; SAME validation people for every condition',
        'validation_note': 'Both datasets supply development validation labels even for single-dataset fits. This is NOT label-free domain adaptation.',
        'sampling_seed': 20261029,
        'equal_budget': 'N=2*floor(min(available DEAP training windows, available SEED training windows)/2) in each fold/refit. Singles N, mixture N/2 per dataset; deterministic participant-round-robin sampling without labels or replacement.',
        'weighting': 'global training inverse class frequency only; no additional dataset/sample weights',
        'final_refit': 'development participants only; no held-out test participants',
        'test_policy': 'six DEAP and three SEED participants fixed before any fit; all conditions locked and all test predictions saved before scores',
        'metrics': old['metrics'],
        'budget': {'selection_per_condition': 42, 'final_per_condition_including_majority': 13,
                   'maximum_fits': 330, 'max_cpu_threads': 4, 'parallel_gpu_jobs': 1},
        'tie_tolerance': 1e-6,
        'failures': 'nonconverged or incomplete candidate ineligible; no grid expansion; failed final runs remain explicit and block complete report',
        'stop_rule': 'one fixed comparison and report; no further diagnostics or test-driven tuning',
    }
    p['models'][-1]['family'] = 'PyTorch supervised MLP; identical across training conditions'
    p['models'][-1]['epoch_selection'] = 'one epoch maximizing common development validation score across folds/seeds; same epoch for all final seeds'
    p['features']['channel_order'] = 'DEAP anatomical order; reorder SEED with align_features(order=deap)'
    p['metrics']['primary'] = 'per-dataset mean held-out-participant balanced accuracy by window'
    p['metrics']['paired_contrasts'] = 'mixed_full minus each single_full; mixed_equal minus each single_equal, same model and test dataset; learned versus condition majority'
    p['metrics']['p_values'] = False
    s = splits()
    validate(p, s)
    save(HERE / 'protocol.json', p)
    save(HERE / 'splits.json', s)
    paths = sorted(HERE.glob('*.py')) + [HERE / 'README.md', HERE / 'protocol.json', HERE / 'splits.json',
            ROOT / 'docs/main-comparison-protocol-v2.md',
            ROOT / 'diagnostics/main-comparison-v1-plan/input-reference.json']
    save(HERE / 'design-lock.json', {'training_started_at_freeze': False,
         'files': {str(f.relative_to(ROOT)): digest(f) for f in paths}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        freeze()
    p, s = verify()
    print(json.dumps({'status': 'verified', 'fits_planned': p['budget']['maximum_fits'],
                      'test_participants': {d: v['test'] for d, v in s.items()},
                      'training_executed_by_this_command': False}, indent=2))
