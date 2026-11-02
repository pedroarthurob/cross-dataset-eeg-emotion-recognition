"""Audit frozen repeated-split results and derive descriptive development-only reports."""
import csv
import importlib.util
import json
from pathlib import Path
import statistics as stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mixing_robustness_runner', ROOT / 'experiments/mixing_robustness_v1/run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
OUT = ROOT / 'diagnostics/mixing-robustness-v1/analysis'


def main():
    p, splits = runner.verify()
    records = runner.verify_completed(p, splits)
    source = runner.OUT / 'results.json'
    result = json.loads(source.read_text())
    assert result['completed_lock_sha256'] == runner.digest(runner.OUT / 'completed-lock.json')
    assert len(result['summaries']) == 36 and len(result['participants']) == 684
    assert len(result['contrasts']) == 24
    forbidden = {d + ':' + x for d, ids in p['excluded_original_test'].items() for x in ids}
    for record in records:
        path = runner.job_path(record['job'])
        metadata = json.loads((path / 'training-rows.json').read_text())
        record['training_person_counts'] = {d: sum(g.startswith(d + ':') for g in metadata['counts']) for d in ['DEAP', 'SEED']}
        partition = splits[record['job']['repeat']]['datasets']
        fold = record['job']['fold']
        allowed_train = {d + ':' + x for d, fs in partition.items() for x in fs[fold]['train']}
        expected_val = {d + ':' + x for d, fs in partition.items() for x in fs[fold]['validation']}
        assert set(metadata['counts']) <= allowed_train
        assert not set(metadata['counts']) & forbidden
        assert not set(metadata['counts']) & expected_val
        for epoch in record['history']:
            assert set(epoch['validation']) == expected_val
            assert not set(epoch['validation']) & forbidden
    seed_results, curves, descriptive, people = [], [], [], []
    for repeat in range(3):
        for lr in p['learning_rates']:
            for condition in p['conditions']:
                runs = [r for r in records if r['job']['repeat'] == repeat and
                        r['job']['learning_rate'] == lr and r['job']['condition'] == condition]
                for dataset in ['DEAP', 'SEED']:
                    for seed in p['initialization_seeds']:
                        vals = [m['balanced_accuracy'] for r in runs if r['job']['seed'] == seed
                            for person, m in r['history'][29]['validation'].items()
                            if person.startswith(dataset + ':') and m['balanced_accuracy'] is not None]
                        seed_results.append({'repeat': repeat, 'learning_rate': lr, 'condition': condition,
                            'dataset': dataset, 'seed': seed, 'BA': stats.mean(vals)})
                    for epoch in range(30):
                        vals = [m['balanced_accuracy'] for r in runs for person, m in r['history'][epoch]['validation'].items()
                                if person.startswith(dataset + ':') and m['balanced_accuracy'] is not None]
                        training = [(r['history'][epoch]['training_mean_person_BA'].get(dataset),
                                     r['training_person_counts'][dataset]) for r in runs]
                        training = [(v, n) for v, n in training if v is not None and n]
                        curves.append({'repeat': repeat, 'learning_rate': lr, 'condition': condition,
                            'dataset': dataset, 'epoch': epoch + 1, 'validation_BA': stats.mean(vals),
                            'training_BA': sum(v * n for v, n in training) / sum(n for _, n in training) if training else None})
                    value = stats.mean(x['BA'] for x in seed_results if x['repeat'] == repeat and x['learning_rate'] == lr
                                       and x['condition'] == condition and x['dataset'] == dataset)
                    stored = next(s for s in result['summaries'] if s['repeat'] == repeat and s['learning_rate'] == lr
                                  and s['condition'] == condition and s['dataset'] == dataset)
                    assert abs(value - stored['mean_person_BA']) < 1e-12
    for c in result['contrasts']:
        single = c['contrast'].split(' minus ')[1]
        vals = []
        for person, stored in c['participant_differences'].items():
            def value(condition):
                rs = [m['balanced_accuracy'] for r in records if r['job']['repeat'] == c['repeat'] and
                      r['job']['learning_rate'] == c['learning_rate'] and r['job']['condition'] == condition
                      for g, m in r['history'][29]['validation'].items() if g == person]
                assert len(rs) == 2
                return stats.mean(rs)
            delta = value('mixed_equal') - value(single)
            assert abs(delta - stored) < 1e-12
            vals.append(delta)
        assert abs(stats.mean(vals) - c['difference']) < 1e-12
    for lr in p['learning_rates']:
        for dataset in ['DEAP', 'SEED']:
            for single in ['deap_equal', 'seed_equal']:
                cs = [c for c in result['contrasts'] if c['learning_rate'] == lr and c['dataset'] == dataset
                      and c['contrast'] == 'mixed_equal minus ' + single]
                assert len(cs) == 3
                averages = []
                for person in cs[0]['participant_differences']:
                    values = [c['participant_differences'][person] for c in cs]
                    row = {'learning_rate': lr, 'dataset': dataset, 'single': single, 'participant': person,
                           'mean_difference': stats.mean(values), 'repeat_differences': values,
                           'positive_repeats': sum(v > 1e-6 for v in values),
                           'negative_repeats': sum(v < -1e-6 for v in values)}
                    people.append(row); averages.append(row)
                ordered = sorted(averages, key=lambda x: x['mean_difference'], reverse=True)
                seed_deltas = []
                for repeat in range(3):
                    for seed in [8, 18]:
                        def seed_value(condition):
                            return next(x['BA'] for x in seed_results if x['repeat'] == repeat and x['seed'] == seed
                                and x['learning_rate'] == lr and x['dataset'] == dataset and x['condition'] == condition)
                        seed_deltas.append(seed_value('mixed_equal') - seed_value(single))
                descriptive.append({'learning_rate': lr, 'dataset': dataset, 'single': single,
                    'repeat_differences': [c['difference'] for c in cs],
                    'mean_difference': stats.mean(c['difference'] for c in cs),
                    'positive_folds': sum(v > 1e-6 for c in cs for v in c['fold_differences']),
                    'positive_repeat_seed_pairs': sum(v > 1e-6 for v in seed_deltas),
                    'repeat_seed_differences': seed_deltas,
                    'people_mean_positive': sum(x['mean_difference'] > 1e-6 for x in averages),
                    'people_mean_negative': sum(x['mean_difference'] < -1e-6 for x in averages),
                    'people_positive_all_repeats': sum(x['positive_repeats'] == 3 for x in averages),
                    'people_negative_all_repeats': sum(x['negative_repeats'] == 3 for x in averages),
                    'top_contribution_person': ordered[0]['participant'],
                    'mean_without_largest_contribution': stats.mean(x['mean_difference'] for x in ordered[1:]),
                    'mean_without_two_largest_contributions': stats.mean(x['mean_difference'] for x in ordered[2:]),
                    'n_people': len(averages)})
    OUT.mkdir(parents=True, exist_ok=True)
    analysis = {'source_results_sha256': runner.digest(source), 'summaries': result['summaries'],
        'contrasts': result['contrasts'], 'seed_results': seed_results,
        'curves': curves, 'descriptive': descriptive, 'participant_sensitivity': people,
        'duration_seconds': json.loads((runner.OUT / 'completed-lock.json').read_text())['completed_unix'] -
                            json.loads((runner.OUT / 'execution.json').read_text())['started_unix'],
        'policy': 'Epoch 30 fixed; LRs separate; repeated SAME development participants; descriptive, no p-values; original held-out test excluded.'}
    runner.save(OUT / 'analysis.json', analysis)
    for name, rows in [('summaries', result['summaries']), ('contrasts', result['contrasts']),
                       ('seed-results', seed_results), ('curves', curves), ('participant-sensitivity', people)]:
        with (OUT / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Audited 108 fits, original-test exclusion, all 36 summary scores and 24 paired contrasts.')
    for d in descriptive:
        print(json.dumps(d))
    for lr in p['learning_rates']:
        for condition in p['conditions']:
            for dataset in ['DEAP', 'SEED']:
                rs = [c for c in curves if c['learning_rate'] == lr and c['condition'] == condition
                      and c['dataset'] == dataset and c['epoch'] == 30]
                print('ENDPOINT', lr, condition, dataset, 'training',
                      stats.mean(x['training_BA'] for x in rs) if rs[0]['training_BA'] is not None else None,
                      'validation', stats.mean(x['validation_BA'] for x in rs))


if __name__ == '__main__':
    main()
