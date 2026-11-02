"""Analyze saved development validation only; never load held-out predictions/results."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/main_comparison_v2'))
from prepare import verify

SOURCE = ROOT / 'diagnostics/main-comparison-v2'
OUT = ROOT / 'diagnostics/main-comparison-v2-development-analysis-20261102'


def mean(values):
    values = [v for v in values if v is not None]
    return stats.mean(values) if values else None


def bank_metrics(records, epoch, dataset):
    people = {}
    for record in records:
        for person, metrics in record['history'][epoch - 1].items():
            if person.startswith(dataset + ':'):
                people.setdefault(person, []).append(metrics)
    return {person: {
        'balanced_accuracy': mean([m['balanced_accuracy'] for m in ms]),
        'accuracy': mean([m['accuracy'] for m in ms]),
        'macro_f1': mean([m['macro_f1'] for m in ms]),
        'positive_fraction': mean([m['positive_fraction'] for m in ms]),
        'true_positive_fraction': mean([(m['confusion'][1][0] + m['confusion'][1][1]) /
            sum(sum(row) for row in m['confusion']) for m in ms]),
        'seed_SD': stats.stdev([m['balanced_accuracy'] for m in ms])
            if len(ms) > 1 and all(m['balanced_accuracy'] is not None for m in ms) else None,
        'near_constant_seed_fraction': mean([float(m['positive_fraction'] <= .05 or
            m['positive_fraction'] >= .95) for m in ms]),
    } for person, ms in people.items()}


def main():
    protocol, splits = verify()
    OUT.mkdir(parents=True, exist_ok=True)
    curves, selected, files, choices = [], [], {}, []
    specs = {s['id']: s for s in protocol['models'] if s['id'] != 'majority'}
    for condition in protocol['conditions']:
        for model, spec in specs.items():
            path = SOURCE / 'choices' / condition / f'{model}.json'
            choice = json.loads(path.read_text())
            files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            choices.append({'condition': condition, 'model': model, **choice})
            loaded = {}
            for path in sorted((SOURCE / 'selection' / condition / model).glob('*/done.json')):
                candidate, fold, seed = map(int, re.fullmatch(r'c(\d+)-fold(\d+)-seed(\d+)', path.parent.name).groups())
                record = json.loads(path.read_text())
                assert record['status'] == 'complete'
                assert len(record['history']) == (30 if model == 'mlp' else 1)
                expected = {d + ':' + person for d, s in splits.items()
                            for person in s['folds'][fold]['validation']}
                assert all(set(epoch) == expected for epoch in record['history'])
                assert all(not set(epoch) & {d + ':' + person for d, s in splits.items()
                    for person in s['test']} for epoch in record['history'])
                loaded[candidate, fold, seed] = record
                files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            seeds = protocol['selection_seeds'] if spec['stochastic'] else [8]
            assert len(loaded) == len(spec['candidates']) * 3 * len(seeds)
            chosen = [loaded[choice['candidate'], fold, seed] for fold in range(3) for seed in seeds]
            bank_scores = []
            for dataset in splits:
                people = bank_metrics(chosen, choice['epoch'], dataset)
                assert len(people) == len(splits[dataset]['development'])
                bank_scores.append(mean([m['balanced_accuracy'] for m in people.values()]))
                for person, metrics in people.items():
                    fold = next(f['fold'] for f in splits[dataset]['folds'] if person.split(':')[1] in f['validation'])
                    selected.append({'condition': condition, 'model': model, 'dataset': dataset,
                                     'participant': person, 'fold': fold, 'candidate': choice['candidate'],
                                     'epoch': choice['epoch'], **metrics})
            assert abs(mean(bank_scores) - choice['development_score']) < 1e-12
            if model != 'mlp':
                continue
            for candidate in range(len(spec['candidates'])):
                for fold in [-1, 0, 1, 2]:
                    records = [r for (c, f, s), r in loaded.items() if c == candidate and (fold == -1 or f == fold)]
                    for epoch in range(1, 31):
                        for dataset in splits:
                            people = bank_metrics(records, epoch, dataset)
                            curves.append({'condition': condition, 'candidate': candidate,
                                'learning_rate': spec['candidates'][candidate]['learning_rate'],
                                'fold': fold, 'epoch': epoch, 'dataset': dataset,
                                'mean_person_BA': mean([m['balanced_accuracy'] for m in people.values()]),
                                'n_people': len(people)})
    assert len(selected) == 6 * 4 * 38
    summaries = []
    for choice in choices:
        for dataset in splits:
            rows = [r for r in selected if r['condition'] == choice['condition'] and
                    r['model'] == choice['model'] and r['dataset'] == dataset]
            values = [r['balanced_accuracy'] for r in rows if r['balanced_accuracy'] is not None]
            summaries.append({**choice, 'dataset': dataset, 'mean_person_BA': mean(values),
                'people_SD': stats.stdev(values), 'minimum': min(values), 'maximum': max(values),
                'above_50_count': sum(v > .5 for v in values), 'n_people': len(values),
                'mean_seed_SD': mean([r['seed_SD'] for r in rows]),
                'near_constant_fraction': mean([r['near_constant_seed_fraction'] for r in rows]),
                'fold_BA': [mean([r['balanced_accuracy'] for r in rows if r['fold'] == f]) for f in range(3)]})
    contrasts = []
    for regime in ['full', 'equal']:
        for model in specs:
            for dataset in splits:
                mixed = {r['participant']: r for r in selected if r['condition'] == 'mixed_' + regime and
                         r['model'] == model and r['dataset'] == dataset}
                for single in ['deap', 'seed']:
                    isolated = {r['participant']: r for r in selected if r['condition'] == single + '_' + regime and
                                r['model'] == model and r['dataset'] == dataset}
                    deltas = [(p, v['balanced_accuracy'] - isolated[p]['balanced_accuracy'], v['fold'])
                              for p, v in mixed.items() if v['balanced_accuracy'] is not None and
                              isolated[p]['balanced_accuracy'] is not None]
                    contrasts.append({'regime': regime, 'model': model, 'dataset': dataset, 'single': single,
                        'mean_delta': mean([v for _, v, _ in deltas]),
                        'fold_deltas': [mean([v for _, v, f in deltas if f == fold]) for fold in range(3)],
                        'improved': sum(v > 1e-6 for _, v, _ in deltas),
                        'worsened': sum(v < -1e-6 for _, v, _ in deltas),
                        'tied': sum(abs(v) <= 1e-6 for _, v, _ in deltas),
                        'n_people': len(deltas)})
    result = {'policy': 'Development validation only. Selected configurations/epochs reuse these labels; descriptive selection scores, not independent performance estimates. No held-out predictions or results read.',
              'choices': choices, 'curves': curves, 'summaries': summaries,
              'participants': selected, 'contrasts': contrasts}
    (OUT / 'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (OUT / 'input-hashes.json').write_text(json.dumps(files, indent=2) + '\n')
    for name, rows in [('curves', curves), ('participants', selected), ('contrasts', contrasts), ('summaries', summaries)]:
        with (OUT / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Saved development-only analysis:', OUT)
    print('Curves:', len(curves), 'Participant rows:', len(selected), 'Summaries:', len(summaries))
    for s in summaries:
        if s['model'] == 'mlp':
            print(s['condition'], s['dataset'], 'epoch', s['epoch'], 'BA', round(s['mean_person_BA']*100, 3),
                  'folds', [round(v*100, 3) for v in s['fold_BA']],
                  'people SD', round(s['people_SD']*100, 3), 'seed SD', round(s['mean_seed_SD']*100, 3),
                  'near-constant %', round(s['near_constant_fraction']*100, 1))


if __name__ == '__main__':
    main()
