# Bounded SEED to DEAP adaptation check

Run the existing training and adaptation blocks from `main.py` on one source
and one target participant:

```bash
mkdir -p diagnostics
set -o pipefail
.venv/bin/python -u main.py --smoke-adaptation 2>&1 | tee diagnostics/adaptation-smoke.log
```

Defaults: SEED participant 1, DEAP participant 01, seed 8, 12 batches of 64
windows from each dataset, 60 source pretraining epochs, 10 source clustering
epochs, two selection rounds and two adaptation epochs per selected batch set.
Each phase is bounded. Full dataset preparation is still performed for the
selected participants before taking the batch subset.

This uses the original source and adaptation objectives, the original 0.99
pseudo-label confidence threshold, and the original adaptation update policy:
G and C1 receive optimizer steps; C2 parameters are not updated in that phase.
BatchNorm buffers may still change while a network is in training mode.

The following execution safeguards were added:

- Source statistics ignore a batch's absent class. They fail explicitly if
  there are no correct observations for a class across the inspected batches.
- Cluster-statistics calculations do not retain autograd graphs.
- Selected and rejected target windows retain partial batches of at least two
  examples. A final singleton is merged into the previous batch; an isolated
  single example is reported and excluded because training uses BatchNorm.
- Every training loss and parameter gradient is checked for finite values.
- The diagnostic measures the loss gradient with respect to target features.
  Source-only parameter updates are not counted as effective target adaptation.

The partial-batch correction also applies to the ordinary adaptation path.
Default full-run epoch counts remain unchanged (20/10/10); the longer source
preparation above is only the bounded diagnostic configuration.

## Artifacts and exit status

Each check creates a unique directory under `diagnostics/adaptation-smoke/`:

- `before-adaptation.pt`: model and optimizer states after source training.
- `after-adaptation.pt`: model and optimizer states after adaptation.
- `metrics.json`: configuration, phase losses, selection counts, target-feature
  gradient norms, parameter changes, memory counters, and DEAP predictions scored
  before and after adaptation.

The final checkpoint is reloaded and its predictions are checked. This does not
implement exact resumption from an interrupted selection/adaptation round.
Model and diagnostic files remain local and are ignored by Git.

Exit code 0 means adaptation steps occurred, target-feature gradients were
nonzero in at least one step, and G/C1 parameters changed. Code 2 means training
completed without effective target-gradient adaptation. Exceptions produce a
failed report with the error. None of these statuses asserts improved accuracy.

DEAP labels are used only to score predictions. Adaptation uses the same target
windows without their labels. These scores describe this transductive subset,
not unseen participants. This check stops before PC-TTA; test-time augmentation
and the full evaluation block are not exercised.

## Observed runs on 2026-10-18

The first check used 20 source pretraining epochs and two clustering epochs.
It selected 703 windows, then performed 20 updates with **zero target-feature
gradients**. Another 61 selected windows produced zero additional steps under
the original full-batch-only behavior. The diagnostic correctly reported
`no_effective_target_adaptation` despite changed DEAP scores.

The second check used the default configuration documented above, with partial
batches retained and more source preparation. It completed:

| Measurement | Result |
|---|---|
| Source / target subset | 768 SEED / 768 DEAP windows |
| Source pretraining / clustering updates | 720 / 120 |
| Selected DEAP windows per round | 710, then 56 |
| Adaptation updates | 26 |
| Updates with nonzero target-feature gradient | 25 |
| Initial target-center observations, negative / positive | 27 / 33 |
| Parameters updated during adaptation | G and C1; C2 unchanged |
| DEAP accuracy before / after | 52.9948% / 51.9531% |
| DEAP balanced accuracy before / after | 52.9095% / 51.9817% |
| DEAP macro F1 before / after | 0.52384 / 0.51902 |
| Peak PyTorch CUDA allocated / reserved | 18.31 / 24.0 MiB |
| Final checkpoint reload | Passed |

Local result directory:
`diagnostics/adaptation-smoke/20261018T175614-hf5w4sz2/`.
The final documented default command was rerun with the same seed and produced
identical phase losses, selection counts, target gradients and before/after
scores in `diagnostics/adaptation-smoke/20261018T175842-d_wm3jtc/`.
This is a same-seed repeatability check, not independent-seed validation.

**The adaptation executes and receives DEAP gradients, but this run did not
improve classification.** The accuracy fell by approximately 1.04 percentage
points. This single-participant, single-seed check is an execution diagnostic.
It does not establish full-dataset performance or reproduction of the paper.

Before a long experiment, review the intended C2 update policy, choose the
evaluation protocol, and assess robustness across seeds and participants. The
preprocessing GPU batching changes remain outside these adaptation commits.
