"""Score frozen SEED->DEAP models with local/reference labels, without retraining."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_diagnostics import ROOT, checkpoint_models, load_features, score_arrays
from transfer_evaluation import binary_target_labels, classification_metrics, evaluate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--label-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    directory, output = Path(args.run_dir), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    local = load_features('DEAP')
    reference = load_features('DEAP', label_directory=args.label_dir)
    assert np.array_equal(local[0], reference[0])
    phases = {}
    for path in sorted((directory / 'phase-audit').glob('*.pt')):
        networks = checkpoint_models(path, 'cuda')
        phases[path.stem] = {'local_labels': score_arrays(networks, local[0], local[1]),
                             'reference_labels': score_arrays(networks, reference[0], reference[1])}
        print('rescore_phase', path.stem, phases[path.stem]['reference_labels']['balanced_accuracy'], flush=True)
    networks = checkpoint_models(directory / 'latest.pt', 'cuda')
    checkpoint = torch.load(directory / 'latest.pt', map_location='cpu', weights_only=False)
    # A fresh fixed inference seed; paired label scores below use identical predictions.
    torch.manual_seed(8); torch.cuda.manual_seed_all(8)
    original = evaluate_dataset(networks, 'DEAP', ROOT / 'data' / 'DEAP' / 'preprocessed',
                                [f'{i:02d}' for i in range(1, 33)],
                                float(np.asarray(checkpoint['state']['mean_dist_classifier_s'])),
                                prediction_directory=output / 'predictions')
    truth, plain, augmented = [], [], []
    for subject in range(1, 33):
        p = np.load(output / 'predictions' / f'{subject:02d}.npz')
        _, labels = binary_target_labels('DEAP', np.load(Path(args.label_dir) / f'labels_sub_{subject:02d}.npy'))
        truth.extend(labels.tolist()); plain.extend(p['without_tta'].tolist()); augmented.extend(p['with_pc_tta'].tolist())
    report = {'phase_scores': phases, 'local_label_scores': original,
              'reference_label_scores': {'without_tta': classification_metrics(truth, plain),
                                         'with_pc_tta': classification_metrics(truth, augmented)},
              'protocol': 'same_frozen_predictions_scored_against_two_label_references',
              'inference_seed': 8, 'training_unchanged': True}
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
