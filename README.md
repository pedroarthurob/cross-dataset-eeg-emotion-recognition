# Comparing Machine Learning Models for EEG Emotion Recognition

## Overview

This undergraduate thesis (TCC) investigates machine learning approaches for emotion recognition from EEG signals using DEAP and SEED. The work documents a local reproduction attempt and compares supervised training on DEAP, SEED, and their concatenation under participant-separated protocols.

The main comparison and a development-only robustness extension are complete. Joint training did not consistently improve the original held-out test. The extension found a small, heterogeneous benefit on SEED development participants. These results do not establish successful reproduction of the paper.

## Current results and project documentation

- [Resumo em português](docs/project-summary.md).
- [Current main protocol](docs/main-comparison-current.md) and [complete main-comparison results](docs/main-comparison-v2-results-20261102.md).
- [Development validation analysis](docs/main-comparison-v2-development-analysis-20261102.md).
- [Repeated participant partitions: protocol](experiments/mixing_robustness_v1/README.md) and [results](docs/mixing-robustness-v1-results-20261102.md).
- [Closure of reproduction diagnostics](docs/diagnostics-closure-20261026.md).
- Machine-readable summaries are under `results/`. They contain aggregate evaluation metrics, not EEG signals, features, training examples, model weights, or per-window predictions.
- [Publication scope and reproduction requirements](docs/publication.md).

**Datasets and training artifacts are not distributed here.** Obtain datasets through their providers and follow their terms. Runtime outputs belong in `diagnostics/`, which is ignored except for the small historical input fingerprint reference required by the frozen protocol. Existing protocol hashes describe the original local inputs; a clean clone needs the matching external inputs and the documented environment before preflight can pass.

## Installation

From the repository root, use Linux or WSL2, Python **3.10** (reference: 3.10.12), and an NVIDIA GPU with a CUDA-capable driver. The code requires CUDA.

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expect `2.3.1+cu121`, `12.1`, and `True`. Requirements pin PyTorch/CUDA and the numerical and plotting dependencies. For pip, replace the first command with `python3.10 -m venv .venv` and the install command with `python -m pip install -r requirements.txt`.

## Datasets

- [DEAP (official)](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html): obtain the preprocessed Python release (`s01.dat`–`s32.dat`, 128 Hz).
- [SEED (official)](https://bcmi.sjtu.edu.cn/home/seed/): obtain the 200 Hz EEG `.mat` files and `label.mat`. Map session filenames to `X_1.mat`, `X_2.mat`, and `X_3.mat` for participants `X=1..15`, preserving session order and contents.
- [DEAP on Kaggle](https://www.kaggle.com/datasets/manh123df/deap-dataset): the **third-party mirror** used when the official page was unavailable. Follow the dataset providers' access and usage terms.

Download the mirror archive and extract without overwriting existing participants:

```bash
mkdir -p data/DEAP
curl --fail --location --output data/deap-dataset.zip \
  https://www.kaggle.com/api/v1/datasets/download/manh123df/deap-dataset
unzip -j -n data/deap-dataset.zip '*.dat' -d data/DEAP/
```

If Kaggle requires authentication, download the ZIP through its website. Expected layout:

```text
data/
├── DEAP/
│   ├── s01.dat ... s32.dat
│   └── preprocessed/  # PSD_sub_XX.npy, DE_sub_XX.npy,
│                      # labels_sub_XX.npy, Data_Orig_sub_XX.npy
└── SEED/
    ├── label.mat
    ├── 1_1.mat ... 15_3.mat
    └── preprocessed/  # Same prefixes; participant IDs 1..15
```

## Recovered DEAP labels: recommended reproduction path

The Kaggle DAT labels disagree with the participant ratings metadata. Recovery
completed on 24 October 2026: all 1,280 trial ratings were reconstructed, affecting
426 trials / 24,708 windows. EEG, PSD, DE, historical labels and prior results
are preserved. The version lives in `data/DEAP/recovered-labels-v1/`, with the
source spreadsheet, trial/window labels and a hash manifest.

Use the recovered version explicitly for the next reproduction:

```bash
python recover_deap.py --verify
python reproduce.py --deap-recovery data/DEAP/recovered-labels-v1 \
  --report diagnostics/deap-recovery-20261024/preflight.json
```

Neither command starts training. See the [recovery and reproduction guide](docs/deap-recovery.md)
for the full-run commands, separate output directories, resumption and rebuilding
the recovery. The recovered labels are verified against the audited metadata;
official authentication of all EEG signals remains pending. The label problem
is addressed. Both full runs finished on 24 October 2026: [results and interpretation](docs/reproduction-recovered-results.md). Balanced accuracy remained near 50% in both directions, so useful cross-dataset performance has not been reproduced.
The [25 October investigation](docs/investigation-20261025.md) documents controlled classifier/channel experiments, the actual loss-gradient audit, and reconciliation of every SEED trial and preprocessed label.
Further controls cover [differentiable prototype losses](docs/prototype-control-20261025.md). A [historical SEED protocol audit](docs/historical-seed-protocol-20261025.md) found that the November 2024 loader selected **negative and neutral**, exactly matching the paper's reported 99,630 windows. This historical task must not be presented as negative-versus-positive recognition.

Running `reproduce.py` without a label option still uses the **historical labels**.
Keep that path for historical comparisons. Do not rerun signal preprocessing
to apply the recovery, and do not resume an old-label checkpoint as a recovered run.

## Usage

Run from the repository root with the environment activated. Process one DEAP participant at a time; valid existing outputs are skipped, partial outputs stop with an error, and original data are preserved. SEED is not required:

```bash
python preprocess_deap.py --subject 02
```

Process all locally available DEAP participants, skipping validated existing outputs:

```bash
python -u preprocess_deap.py --all
```

The batch continues after individual failures and exits with an error listing failed participants. Rerun the same command to resume; incomplete outputs are preserved for manual review.

For SEED, process all 15 participants with live progress and a saved log:

```bash
set -o pipefail
python -u preprocess_seed.py --all 2>&1 | tee -a preprocess_seed.log
```

Use `--subject 1` to process only participant 1. SEED uses 400-sample windows
and a 200-sample step, preserving the original filtering, frequency bands,
200-point FFT and labels. Results are written directly to disk-backed `.npy`
arrays; only a small batch of windows is sent to the GPU. The default batch
size is 32; use `--batch-size 8` to reduce GPU memory further. Progress includes session,
trial, participant window count, elapsed time, and estimated remaining time for
the current participant, plus peak allocated and reserved CUDA memory.
Four outputs are validated before publication. Complete,
valid participants are skipped on rerun; partial outputs are preserved for review.
Raw MATLAB inputs are preserved. Ctrl+C interrupts the run; rerun to resume from
the first unfinished participant.

The reproduction launcher checks the complete datasets without starting training:

```bash
python reproduce.py --deap-recovery data/DEAP/recovered-labels-v1 \
  --report diagnostics/deap-recovery-20261024/preflight.json
```

See the [reproduction preparation guide](docs/reproduction.md) before starting a
long run. It records differences between the paper and published code, the
explicit `--start` command, checkpoints, resumption and full PC-TTA evaluation.
The first full runs in both directions completed. Results: [SEED → DEAP](docs/reproduction-results.md) and
[DEAP → SEED](docs/reproduction-deap-to-seed.md). The subsequent [audit](docs/audit-20261018.md) records
label-reference discrepancies, phase diagnostics, channel alignment and controlled experiments.
Exact agreement with the paper is not claimed; training requires explicit `--start`.

Before a full experiment, run the bounded source training check:

```bash
python -u smoke_train.py
```

This checks 32 optimizer steps, target input compatibility and checkpoint reload.
SEED neutral samples are excluded at loading; negative/positive labels are mapped
to `0`/`1` for the two-class model without rewriting datasets. See
[training validation](docs/training-validation.md) for the recorded check,
output artifacts, evaluation protocol and remaining adaptation checks.

To run a bounded SEED → DEAP adaptation check through the existing training
and clustering phases:

```bash
mkdir -p diagnostics
set -o pipefail
python -u main.py --smoke-adaptation 2>&1 | tee diagnostics/adaptation-smoke.log
```

See [adaptation validation](docs/adaptation-smoke.md) for the configuration,
checkpoints and measured results. The check confirmed target-gradient updates;
accuracy decreased on the inspected subset. It stops before test-time augmentation.

**Historical bounded-check status:** the source/adaptation checks above are earlier diagnostic steps. Full local reproduction and the separate supervised comparison were subsequently completed; consult the current results linked above. The published performance was not reproduced. Both datasets must be complete; Git LFS pointer files are not usable data.

## References

The current baseline builds on Md Niaz Imtiaz and Naimul Khan, *Enhanced cross-dataset electroencephalogram-based emotion recognition using unsupervised domain adaptation*, Computers in Biology and Medicine, 184 (2025), 109394. [Paper](https://doi.org/10.1016/j.compbiomed.2024.109394) · [Source repository](https://github.com/RyersonMultimediaLab/EmotionRecognitionUDA). Credit for that method and its original implementation belongs to its authors.

## Citation

The bibliographic reference for this TCC and any resulting publication will be added here after publication, together with the full methodology and experimental results.
