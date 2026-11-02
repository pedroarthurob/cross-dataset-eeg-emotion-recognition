# Training validation

The preprocessed SEED files retain their three original encoded classes:
negative `0`, neutral `1`, positive `2`. The training loader excludes neutral
windows and maps negative/positive to integer labels `0`/`1`, matching the
two-class model and DEAP. This conversion leaves the saved datasets untouched.

## Run a short source pretraining check

From the repository root, with CUDA available:

```bash
.venv/bin/python -u smoke_train.py
```

Defaults: SEED participant 1 as source, DEAP participant 01 for a target input
check, seed 8, eight batches of 64 source windows and 32 optimizer steps. The
source objective matches the initial pretraining in `main.py`:
`exp(CE1 + CE2) + 0.5 * classifier_discrepancy`.

The check verifies finite normalized features, losses and gradients, updates of
the generator and both classifiers, valid target predictions, and a checkpoint
that can be loaded on CPU and reproduce the saved model's predictions. Target
labels are excluded from the optimization. The script checks target input
compatibility; it does not run domain adaptation or test-time augmentation.

Each run creates a directory under `diagnostics/training-smoke/` with
`metrics.json` and `checkpoint.pt`. These local artifacts are ignored by Git.
The checkpoint contains model and optimizer states plus the run configuration.
The script starts a fresh run; exact training resumption is not implemented.

```bash
.venv/bin/python -m unittest discover -s tests -p test_seed_labels.py -v
```

The label tests check binary conversion, exclusion of neutral examples, sample
alignment across participants, invalid labels and preservation of input files.

## Completed check on 2026-10-17

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU.
- 512 source windows, reused over 32 optimizer steps.
- All losses and gradients finite; all three networks updated.
- Training-mode loss on the last batch of each pass: 4.170406, 3.613661,
  3.348962, 3.120859.
- Mean loss on the same training subset in evaluation mode: 4.241850 before,
  4.238008 after. This is a training diagnostic, not a test metric.
- Peak PyTorch CUDA memory: 18.0 MiB allocated, 22.0 MiB reserved. Driver/context
  memory is outside these allocator counters.
- Target forward pass and checkpoint reload passed.

## Before a complete experiment

The current `main.py` defaults to SEED → DEAP. All DEAP participants enter
adaptation without their labels and are subsequently evaluated. This corresponds
to a transductive target protocol. Measuring transfer to new participants would
require a separate participant split before adaptation. Record this choice in
the experiment configuration and results.

A bounded adaptation check was subsequently completed on 2026-10-18. See
[adaptation validation](adaptation-smoke.md) for the commands, selected-example
counts, target-gradient checks, checkpoints and measured accuracy decrease.

Empty-class statistics and partial target batches now have explicit handling
and regression tests. Before a complete experiment, confirm the intended C2
update policy, choose the evaluation protocol and validate the full PC-TTA path.
The bounded run preserves the original G/C1-only adaptation optimizer updates.

Preprocessing equivalence checks and the source training check do not establish
reproduction of the published model's results. The preprocessing GPU batching
experiment remains separate from the committed training-label correction.
