"""Inspect the reproduction prerequisites; training requires explicit --start."""
import argparse
import importlib.metadata
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat, whosmat

ROOT = Path(__file__).resolve().parent
PAPER_COUNTS = {'DEAP': 74240, 'SEED': 99630}


def dataset_manifest(root):
    report = {}
    for dataset, subjects, width in (('DEAP', [f'{i:02d}' for i in range(1, 33)], 256),
                                     ('SEED', [str(i) for i in range(1, 16)], 400)):
        rows, binary_total = [], 0
        for subject in subjects:
            directory = root / 'data' / dataset / 'preprocessed'
            arrays = {name: np.load(directory / f'{name}_sub_{subject}.npy', mmap_mode='r', allow_pickle=False)
                      for name in ('PSD', 'DE', 'labels', 'Data_Orig')}
            count = len(arrays['labels'])
            shapes = {'PSD': (count, 160), 'DE': (count, 160),
                      'labels': (count, 1), 'Data_Orig': (count, 32, width)}
            for name, array in arrays.items():
                if array.shape != shapes[name] or array.dtype != np.float32:
                    raise ValueError(f'{dataset}/{subject}/{name}: formato inesperado.')
                # Check all compact features/labels; raw signals are streamed during evaluation.
                if name != 'Data_Orig' and not np.isfinite(array).all():
                    raise ValueError(f'{dataset}/{subject}/{name}: valores não finitos.')
            labels = np.asarray(arrays['labels']).ravel()
            if dataset == 'SEED':
                if not np.isin(labels, (0, 1, 2)).all():
                    raise ValueError(f'Rótulos SEED inválidos: {subject}')
                binary = int(np.isin(labels, (0, 2)).sum())
            else:
                if ((labels < 0) | (labels > 9)).any():
                    raise ValueError(f'Valência DEAP inválida: {subject}')
                binary = count
            # Check stored labels against raw inputs, not just shape or range.
            if dataset == 'DEAP':
                with (root / 'data' / 'DEAP' / f's{subject}.dat').open('rb') as stream:
                    original = pickle.load(stream, encoding='latin1')
                windows = len(range(0, original['data'].shape[-1] - 384 - 256, 128))
                expected = np.repeat(original['labels'][:, 0], windows).astype(np.float32)
                del original
            else:
                trial_labels = loadmat(root / 'data' / 'SEED' / 'label.mat')['label'].ravel() + 1
                parts = []
                for session in (1, 2, 3):
                    variables = whosmat(root / 'data' / 'SEED' / f'{subject}_{session}.mat')
                    if len(variables) != 15:
                        raise ValueError(f'Número de ensaios SEED inesperado: {subject}/{session}')
                    for index, (name, shape, _) in enumerate(variables):
                        if not name.endswith(f'eeg{index + 1}'):
                            raise ValueError(f'Ordem de ensaios SEED inesperada: {name}')
                        parts.append(np.full(len(range(0, shape[1] - 400, 200)), trial_labels[index], dtype=np.float32))
                expected = np.concatenate(parts)
            if not np.array_equal(labels, expected):
                raise ValueError(f'Rótulos pré-processados não correspondem à origem: {dataset}/{subject}')
            if (np.ptp(arrays['PSD'], axis=1) == 0).any():
                raise ValueError(f'Características PSD constantes: {dataset}/{subject}')
            binary_total += binary
            fingerprints = {}
            for name in arrays:
                path = directory / f'{name}_sub_{subject}.npy'
                info = path.stat()
                fingerprints[name] = {'bytes': info.st_size}
                if name == 'Data_Orig':
                    fingerprints[name]['mtime_ns'] = info.st_mtime_ns
                else:
                    fingerprints[name]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({'subject': subject, 'windows': count, 'binary_windows': binary,
                         'raw_label_alignment_verified': True,
                         'labels_below_nominal_one': int((labels < 1).sum()) if dataset == 'DEAP' else 0,
                         'fingerprints': fingerprints})
        report[dataset] = {'subjects': rows, 'binary_windows': binary_total,
                           'paper_binary_windows': PAPER_COUNTS[dataset],
                           'matches_paper_count': binary_total == PAPER_COUNTS[dataset]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true', help='Iniciar o experimento longo; omitido = apenas conferir.')
    parser.add_argument('--direction', choices=('seed-to-deap', 'deap-to-seed'), default='seed-to-deap')
    parser.add_argument('--adapt-classifiers', choices=('original', 'both'), default='original',
                        help='original preserva o código dos autores; both segue a atualização do Algoritmo 1.')
    parser.add_argument('--seed', type=int, default=8)
    parser.add_argument('--run-dir')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--phase-audit', action='store_true', help='Salvar diagnósticos e modelos por fase sem mudar o treinamento.')
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument('--deap-recovery', type=Path, help='Verified recovery directory created by recover_deap.py.')
    labels.add_argument('--deap-label-reference', help='CSV externo para experimento separado com rótulos DEAP de referência.')
    parser.add_argument('--seed-channel-order', choices=('native', 'deap'), default='native')
    parser.add_argument('--seed-tta-input', choices=('filtered', 'legacy'), default='filtered')
    parser.add_argument('--strict-paper-counts', action='store_true')
    parser.add_argument('--report', help='Salvar também o relatório da conferência em JSON.')
    args = parser.parse_args()
    recovery = None
    if args.deap_recovery:
        from recover_deap import verify_recovery
        recovery = verify_recovery(args.deap_recovery, ROOT)
        args.deap_label_reference = str(args.deap_recovery.resolve() / 'participant_ratings.csv')
    if args.run_dir is None:
        suffix = '-deap-recovered-v1' if recovery else ''
        args.run_dir = f'diagnostics/reproduction/{args.direction}-seed{args.seed}{suffix}'
    manifest = dataset_manifest(ROOT)
    versions = {}
    for package in ('torch', 'numpy', 'scipy', 'scikit-learn', 'pandas', 'matplotlib', 'seaborn'):
        versions[package] = importlib.metadata.version(package)
    report = {'datasets': manifest, 'versions': versions, 'training_started': False,
              'python': sys.version,
              'direction': args.direction, 'adapt_classifiers': args.adapt_classifiers,
              'seed_channel_order': args.seed_channel_order,
              'seed_tta_input': args.seed_tta_input,
              'scope': 'published_implementation_reproduction_attempt_with_documented_differences',
              'paper': 'https://arxiv.org/html/2411.12852v1',
              'known_differences': [
                  'SEED: artigo informa 99630; arquivos locais têm 102600. Rótulos do participante 1 coincidem com o artefato publicado.',
                  'FFT: código publicado usa n=fs numa janela de 2*fs; definição preservada.',
                  'Código usa discrepância softmax L1 no pré-treino, artigo descreve distância Euclidiana.',
                  'Estatísticas do código usam o primeiro terço dos lotes e acertos; isso difere das médias descritas no texto.',
                  'Há valências DEAP abaixo do mínimo nominal 1 nos arquivos de origem; o limiar 4.5 é preservado.',
                  'Lotes parciais e tratamento de classes vazias têm correções de execução documentadas.',
                  'original congela parâmetros de C2 na adaptação; Algoritmo 1 descreve os dois classificadores.',
              ]}
    report['deap_recovery'] = recovery
    if recovery:
        report['known_differences'] = [
            item for item in report['known_differences']
            if not item.startswith('Há valências DEAP')
        ] + ['DEAP: avaliações reconstruídas da planilha auditada; arquivos históricos preservados. Autenticação oficial integral pendente.']
    report['deap_label_reference'] = None
    if args.deap_label_reference:
        from audit_data import audit_labels
        report['deap_label_reference'] = audit_labels(args.deap_label_reference)
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.strict_paper_counts and not all(row['matches_paper_count'] for row in manifest.values()):
        parser.exit(2, 'Contagens diferentes do artigo: reprodução estrita bloqueada.\n')
    if not args.start:
        print('Conferência concluída. Nenhum treinamento iniciado. Use --start somente com a máquina pronta.')
        return
    directory = Path(args.run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    prior = directory / 'preflight.json'
    if args.resume:
        if not prior.exists():
            parser.error('Retomada exige o preflight.json da execução original.')
        previous = json.loads(prior.read_text())
        if previous['datasets'] != report['datasets']:
            parser.error('Dados diferentes dos registrados na execução original.')
        if previous['versions'] != report['versions'] or previous['python'] != report['python']:
            parser.error('Ambiente diferente do registrado na execução original.')
        if previous.get('deap_recovery') != report['deap_recovery']:
            parser.error('Recovery manifest differs from the original run; use a new directory.')
        if previous.get('deap_label_reference') != report['deap_label_reference']:
            parser.error('Referência de rótulos diferente da execução original.')
    else:
        if any(directory.iterdir()):
            parser.error('Diretório de execução não está vazio. Use --resume ou outro diretório.')
        prior.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        if args.deap_recovery:
            (directory / 'deap-recovery-manifest.json').write_bytes(
                (args.deap_recovery / 'manifest.json').read_bytes())
        preprocessing = directory / 'preprocessing-source'
        preprocessing.mkdir(exist_ok=True)
        for name in ('data_processor.py', 'preprocess_seed.py', 'preprocess_deap.py'):
            (preprocessing / name).write_bytes((ROOT / name).read_bytes())
    command = [sys.executable, str(ROOT / 'main.py'), '--reproduction-run',
               '--direction', args.direction, '--adapt-classifiers', args.adapt_classifiers,
               '--seed', str(args.seed), '--run-dir', str(directory),
               '--pretrain-epochs', '20', '--cluster-epochs', '10',
               '--adapt-epochs', '10', '--selection-rounds', '5']
    if args.resume:
        command.append('--resume')
    if args.phase_audit:
        command.append('--phase-audit')
    command.extend(['--seed-channel-order', args.seed_channel_order])
    command.extend(['--seed-tta-input', args.seed_tta_input])
    if args.deap_label_reference:
        from audit_data import derive_label_overlay
        overlay = derive_label_overlay(args.deap_label_reference, directory / 'label-overrides' / 'DEAP')
        (directory / 'label-reference.json').write_text(json.dumps(overlay, indent=2) + '\n')
        (directory / 'reference-ratings.csv').write_bytes(Path(args.deap_label_reference).read_bytes())
        command.extend(['--deap-label-dir', overlay['directory']])
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
