"""Preprocess SEED with progress and validated, resumable participant outputs."""
import argparse
from datetime import datetime
import faulthandler
import os
from pathlib import Path
import tempfile
import time
import traceback

import numpy as np
from scipy.io import whosmat
from preprocess_deap import is_lfs_pointer

DATA_DIR = Path(__file__).resolve().parent / 'data' / 'SEED'
NAMES = ('PSD', 'DE', 'labels', 'Data_Orig')


def expected_windows(subject):
    total = 0
    for session in range(1, 4):
        path = DATA_DIR / f'{subject}_{session}.mat'
        if not path.is_file() or is_lfs_pointer(path):
            raise ValueError(f'Entrada ausente ou ponteiro LFS: {path}')
        variables = whosmat(path)
        if len(variables) != 15:
            raise ValueError(f'Esperados 15 ensaios: {path}')
        for name, shape, _ in variables:
            if len(shape) != 2 or shape[0] != 62:
                raise ValueError(f'Formato inesperado: {path}, {name}, {shape}')
            # Preserve the original routine\'s strict window boundary.
            total += len(range(0, max(0, shape[1] - 400), 200))
    return total


def validate_outputs(directory, subject, count):
    shapes = ((count, 160), (count, 160), (count, 1), (count, 32, 400))
    for name, shape in zip(NAMES, shapes):
        path = directory / f'{name}_sub_{subject}.npy'
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.shape != shape or array.dtype != np.dtype('float32'):
            raise ValueError(f'Formato inesperado: {path}: {array.shape}, {array.dtype}')
        for start in range(0, count, 64):
            block = array[start:start + 64]
            if not np.isfinite(block).all():
                raise ValueError(f'Valores não finitos: {path}')
            if name == 'labels' and not np.isin(block, [0, 1, 2]).all():
                raise ValueError(f'Rótulos inesperados: {path}')
        del array


def process_subject(subject, position, total_subjects, batch_size=32):
    count = expected_windows(subject)
    output = DATA_DIR / 'preprocessed'
    paths = [output / f'{name}_sub_{subject}.npy' for name in NAMES]
    existing = [p for p in paths if p.exists() and not is_lfs_pointer(p)]
    if len(existing) == 4:
        validate_outputs(output, subject, count)
        print(f'[{position}/{total_subjects}] Participante {subject}: saídas válidas; pulando.', flush=True)
        return
    if existing:
        raise ValueError(f'Participante {subject}: saída incompleta; arquivos preservados para revisão.')
    from data_processor import Data_Processor
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA indisponível. Execute em um terminal WSL com acesso à GPU.')
    torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    last_report = 0

    def progress(sub, session, trial, done, trial_total, completed):
        nonlocal last_report
        elapsed = time.monotonic() - started
        if elapsed - last_report < 10 and done != trial_total:
            return
        last_report = elapsed
        eta = elapsed / completed * (count - completed)
        print(f'{datetime.now().astimezone().isoformat(timespec="seconds")} '
              f'[{position}/{total_subjects}] Participante {sub} | sessão {session}/3 | '
              f'ensaio {trial}/15 | janelas {completed}/{count} ({100*completed/count:.1f}%) | '
              f'decorrido {elapsed/60:.1f} min | restante estimado {eta/60:.1f} min | '
              f'pico CUDA {torch.cuda.max_memory_allocated()/2**20:.1f} MiB '
              f'(reservado {torch.cuda.max_memory_reserved()/2**20:.1f} MiB)', flush=True)

    print(f'[{position}/{total_subjects}] Iniciando participante {subject}: {count} janelas; '
          f'GPU {torch.cuda.get_device_name(0)}; lote {batch_size}; PID {os.getpid()}.', flush=True)
    with tempfile.TemporaryDirectory(prefix=f'.sub-{subject}-', dir=output) as staging:
        staging = Path(staging)
        Data_Processor().Load_SEED([str(subject)], ['1', '2', '3'], 400, 200,
                                   output_dir=staging, progress=progress,
                                   batch_size=batch_size, return_data=False)
        validate_outputs(staging, subject, count)
        for destination in paths:
            if destination.exists() and not is_lfs_pointer(destination):
                raise ValueError(f'Arquivo existente preservado: {destination}')
        for destination in paths:
            (staging / destination.name).replace(destination)
    print(f'Participante {subject}: concluído e validado em {(time.monotonic()-started)/60:.1f} min.', flush=True)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Janelas por lote na GPU (padrão: 32).')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--subject', type=int, choices=range(1, 16), metavar='1..15')
    selection.add_argument('--all', action='store_true')
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('--batch-size deve ser positivo')
    subjects = list(range(1, 16)) if args.all else [args.subject]
    failures = []
    for position, subject in enumerate(subjects, 1):
        try:
            process_subject(subject, position, len(subjects), args.batch_size)
        except (OSError, ValueError, RuntimeError) as error:
            traceback.print_exc()
            print(f'Participante {subject}: ERRO: {error}', flush=True)
            failures.append(str(subject))
    if failures:
        parser.exit(1, f'Falha nos participantes: {", ".join(failures)}\n')
    print(f'Concluído: {len(subjects)} participantes com saídas válidas.', flush=True)


if __name__ == '__main__':
    main()
