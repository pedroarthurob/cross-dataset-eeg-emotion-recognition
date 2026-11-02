# Reproduction questions for the authors

Draft for a future issue or email. Not sent.

We are reproducing *Enhanced Cross-Dataset Electroencephalogram-based Emotion
Recognition using Unsupervised Domain Adaptation* for an undergraduate thesis.
Our reference repository commit is
`5d3d8056e7ce969100bcc18e11f2b824c257c010`.

We use Python 3.10, PyTorch 2.3.1+cu121, the published 34,288-parameter model,
batch size 64, learning rate 0.001 and weight decay 0.0005. Memory adaptations
were confined to bounded preprocessing and storage. For SEED subject 1, PSD
features agree with the distributed artifact within relative tolerance 2e-6;
all 6,840 binary predictions agree in a frozen-model comparison. We use DEAP
ratings reconstructed from participant metadata, preserving the input signals.

Could you clarify the following implementation details?

1. **SEED sample selection.** The paper reports 99,630 binary windows. Applying
   the released segmentation to our 45 SEED files yields 102,600. The released
   subject-1 label artifact has 10,137 total windows and 6,840 binary windows;
   our file exactly matches its Git LFS SHA-256
   `85740924043a90b3c546ace94366567edca2ba63edd8eef901389dec9e7bf597`.
   We subsequently found that commit `5700127a` (November 2024) selected labels
   0 and 1 after the preprocessor added 1 to the official -1/0/+1 labels.
   This selects negative and neutral, yielding exactly 99,630 windows and
   the paper's reported class proportions. Commit `9aac3844` (April 2026)
   changed selection from 1 to 2. Were the published experiments run on
   negative/neutral or negative/positive? A data manifest would help clarify
   this difference between the historical code and the task described.
2. **Classifier optimization.** Algorithm 1 updates both classifiers during
   domain adaptation, but the released main loop steps the feature extractor
   and C1 only. Which optimizer steps were used for the reported results?
3. **Cluster-loss differentiation.** The released separating and cross-domain
   centroid losses operate on tensors reconstructed from NumPy arrays. In the
   actual loss block their gradients do not reach the feature extractor.
   Were differentiable batch centroids, trainable prototypes, or another
   implementation used in the reported experiments?
4. **BatchNorm and selection.** Were cluster statistics and target selection
   performed in training mode or evaluation mode? Were source and target
   BatchNorm statistics shared, separated or recalibrated? Is the confidence
   threshold 0.99 applied identically during centroid initialization and every
   adaptation update?
5. **Exact reproducible run.** Could you provide the source version, seed(s),
   epoch/round counts, normalization details, and a trained checkpoint used
   for the reported DEAP → SEED accuracy of 67.44%? If the final published
   protocol differs from arXiv v1, which changes should we follow?

We can provide the command lines, environment, per-phase results and small
gradient checks. Our intent is to distinguish reproducing the released code
from implementing the intended mathematical method, without selecting
hyperparameters on target labels.
