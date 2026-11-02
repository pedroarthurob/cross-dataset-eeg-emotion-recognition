"""Run the original DEAP preprocessing, skipping validated existing outputs."""
import argparse
from pathlib import Path
import tempfile

import numpy as np


DATA_DIR = Path(__file__).resolve().parent / "data" / "DEAP"
SHAPES = {
    "PSD": (2320, 160),
    "DE": (2320, 160),
    "labels": (2320, 1),
    "Data_Orig": (2320, 32, 256),
}


def is_lfs_pointer(path):
    with path.open("rb") as stream:
        return stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


def validate_outputs(directory, subject):
    """Check all four arrays without loading all signal windows into RAM."""
    for name, shape in SHAPES.items():
        path = directory / f"{name}_sub_{subject}.npy"
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if array.shape != shape or array.dtype != np.dtype("float32"):
                raise ValueError(f"Formato inesperado: {path} ({array.shape}, {array.dtype})")
            for start in range(0, shape[0], 64):
                if not np.isfinite(array[start:start + 64]).all():
                    raise ValueError(f"Valores não finitos: {path}")
        finally:
            del array


def process_subject(subject):
    output = DATA_DIR / "preprocessed"
    paths = [output / f"{name}_sub_{subject}.npy" for name in SHAPES]
    real_files = [path for path in paths if path.exists() and not is_lfs_pointer(path)]
    if len(real_files) == len(paths):
        validate_outputs(output, subject)
        print(f"s{subject}: já processado; quatro arquivos válidos, pulando.")
        return
    if real_files:
        raise ValueError(f"s{subject}: saída incompleta; arquivos existentes preservados. Revise manualmente.")
    raw = DATA_DIR / f"s{subject}.dat"
    if not raw.is_file() or is_lfs_pointer(raw):
        raise ValueError(f"Dados originais ausentes ou ponteiro Git LFS: {raw}")

    # Import only when processing is needed; skipping does not require CUDA.
    from data_processor import Data_Processor
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("O pré-processamento original exige PyTorch com CUDA disponível.")
    output.mkdir(parents=True, exist_ok=True)
    # Publish only after the original routine has completed and all arrays validate.
    with tempfile.TemporaryDirectory(prefix=f".s{subject}-", dir=output) as staging:
        staging = Path(staging)
        print(f"s{subject}: iniciando pré-processamento original (janela 256, passo 128).")
        Data_Processor().Load_DEAP([subject], 256, 128, output_dir=staging)
        validate_outputs(staging, subject)
        for destination in paths:
            if destination.exists() and not is_lfs_pointer(destination):
                raise ValueError(f"Arquivo existente preservado: {destination}")
        for destination in paths:
            (staging / destination.name).replace(destination)
    print(f"s{subject}: concluído; quatro arquivos salvos em {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--subject", type=int, choices=range(1, 33),
                        metavar="1..32", help="Participante DEAP (por exemplo, 02).")
    selection.add_argument("--all", action="store_true",
                           help="Processar todos os participantes disponíveis, pulando saídas válidas.")
    args = parser.parse_args()
    subjects = [f"{args.subject:02d}"] if not args.all else [
        f"{subject:02d}" for subject in range(1, 33)
        if (DATA_DIR / f"s{subject:02d}.dat").is_file()
        and not is_lfs_pointer(DATA_DIR / f"s{subject:02d}.dat")
    ]
    if not subjects:
        parser.exit(1, "Erro: nenhum dado original DEAP disponível.\n")
    failures = []
    for subject in subjects:
        try:
            process_subject(subject)
        except (OSError, ValueError, RuntimeError) as error:
            if not args.all:
                parser.exit(1, f"Erro: {error}\n")
            failures.append(subject)
            print(f"s{subject}: erro: {error}", flush=True)
    if failures:
        parser.exit(1, f"Falha nos participantes: {', '.join(failures)}\n")
    print(f"Concluído: {len(subjects)} participantes com saídas válidas.")


if __name__ == "__main__":
    main()
