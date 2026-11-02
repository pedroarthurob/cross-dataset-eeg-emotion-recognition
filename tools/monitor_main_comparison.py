"""Read-only live terminal progress for the frozen main-comparison-v2 run."""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'diagnostics/main-comparison-v2'
CONDITIONS = ['deap_full', 'seed_full', 'mixed_full', 'deap_equal', 'seed_equal', 'mixed_equal']
MODELS = [('majority', 1), ('logistic', 10), ('linear_svm', 10), ('random_forest', 17), ('mlp', 17)]


def duration(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


def snapshot():
    records = []
    for path in OUT.glob('**/done.json'):
        try:
            records.append((path, json.loads(path.read_text())))
        except (OSError, ValueError):
            pass
    complete = sum(r['status'] == 'complete' for _, r in records)
    failed = sum(r['status'] != 'complete' for _, r in records)
    active = []
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = proc.read_bytes().split(b'\0')
            if any(a.endswith(b'main_comparison_v2/run.py') for a in args) and b'train' in args:
                active.append(proc.parent.name)
        except OSError:
            pass
    frozen = (OUT / 'models-lock.json').exists()
    status = 'CONCLUIDO: modelos congelados' if frozen else ('EM EXECUCAO' if active else 'PARADO / verificar log')
    execution = OUT / 'execution.json'
    elapsed = time.time() - json.loads(execution.read_text())['started_unix'] if execution.exists() else 0
    print('COMPARACAO DEAP / SEED / MISTURA - v2')
    print(time.strftime('%d/%m/%Y %H:%M:%S'), '|', status, '| PID:', ', '.join(active) or '-')
    print(f'Tempo decorrido: {duration(elapsed)} | Concluidos: {complete}/330 | Falhas: {failed}')
    print('[' + '#' * (complete * 40 // 330) + '.' * (40 - complete * 40 // 330) + f'] {complete / 330:.1%} dos ajustes')
    print('Ajustes tem duracoes diferentes; essa porcentagem nao representa tempo restante.\n')
    print(f'{"Condicao":<15}' + ''.join(f'{name:>15}' for name, _ in MODELS))
    for condition in CONDITIONS:
        cells = []
        for model, total in MODELS:
            subset = [r for p, r in records if p.parts[-4:-2] == (condition, model)]
            ok = sum(r['status'] == 'complete' for r in subset)
            bad = sum(r['status'] != 'complete' for r in subset)
            cells.append(f'{ok}/{total}' + (f' !{bad}' if bad else ''))
        print(f'{condition:<15}' + ''.join(f'{cell:>15}' for cell in cells))
    pending = [p for stage in ['selection', 'final'] for p in (OUT / stage).glob('*/*/*')
               if p.is_dir() and not (p / 'done.json').exists()]
    if active and pending:
        latest = max(pending, key=lambda p: p.stat().st_mtime)
        print('\nAjuste em andamento (diretorio aberto):', latest.relative_to(OUT))
    if records:
        path, record = max(records, key=lambda item: item[0].stat().st_mtime)
        print('Ultimo ajuste:', path.parent.relative_to(OUT), '|', record['status'], '|', duration(record['seconds']))
    for path, record in records:
        if record['status'] != 'complete':
            print('FALHA:', path.parent.relative_to(OUT), record.get('error', ''))
    log = OUT / 'train.log'
    if log.exists() and log.stat().st_size:
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 3000))
            tail = stream.read().decode(errors='replace').splitlines()[-5:]
        print('\nUltimas linhas do log:')
        print('\n'.join(tail))
    print('\nAtualiza a cada 5 s. Ctrl+C ou fechar ESTA janela encerra apenas o monitor.')


def main():
    os.environ['TZ'] = 'America/Fortaleza'
    if hasattr(time, 'tzset'):
        time.tzset()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    try:
        while True:
            if not args.once:
                print('\033[2J\033[H', end='', flush=True)
            snapshot()
            if args.once:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
