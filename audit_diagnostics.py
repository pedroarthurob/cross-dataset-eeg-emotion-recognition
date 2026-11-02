"""Read-only phase diagnostics. Target labels score predictions, never train/select.

The source score on a reproduction run is resubstitution, not held-out accuracy.
All module buffers, modes and random generators are restored after diagnostics.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import torch

from model import Model
from transfer_evaluation import binary_target_labels, classification_metrics, normalize_features

ROOT = Path(__file__).resolve().parent


@contextmanager
def preserve_state(networks):
    states = [deepcopy(network.state_dict()) for network in networks]
    modes = [(module, module.training) for network in networks for module in network.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    try:
        yield
    finally:
        for network, state in zip(networks, states):
            network.load_state_dict(state)
        for module, mode in modes:
            module.training = mode
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)


def load_features(dataset, subjects=None, label_directory=None, seed_channel_order='native'):
    if subjects is None:
        subjects = [f'{i:02d}' for i in range(1, 33)] if dataset == 'DEAP' else [str(i) for i in range(1, 16)]
    features, labels, groups = [], [], []
    for subject in subjects:
        directory = ROOT / 'data' / dataset / 'preprocessed'
        x = np.load(directory / f'PSD_sub_{subject}.npy')
        if dataset == 'SEED' and seed_channel_order != 'native':
            from domain_alignment import align_features
            x = align_features(x, seed_channel_order)
        label_path = Path(label_directory) if label_directory is not None and dataset == 'DEAP' else directory
        keep, y = binary_target_labels(dataset, np.load(label_path / f'labels_sub_{subject}.npy'))
        if len(keep) != len(x):
            raise ValueError('Reference labels are misaligned with features.')
        features.append(normalize_features(x[keep]))
        labels.append(y)
        groups.append(np.full(len(y), str(subject)))
    return np.concatenate(features), np.concatenate(labels), np.concatenate(groups)


def batches(length, size=64):
    # Merge a singleton into the previous batch to make BatchNorm diagnostics valid.
    starts = list(range(0, length, size))
    if len(starts) > 1 and length - starts[-1] == 1:
        starts.pop()
    return [slice(start, starts[i + 1] if i + 1 < len(starts) else length)
            for i, start in enumerate(starts)]


@torch.no_grad()
def score_arrays(networks, features, labels, *, batch_statistics=False, shuffle=False, device=None):
    device = device or next(networks[0].parameters()).device
    order = np.random.RandomState(8).permutation(len(features)) if shuffle else np.arange(len(features))
    predictions, head1, head2, confidences = [], [], [], []
    with preserve_state(networks):
        for network in networks:
            network.eval()
            if batch_statistics:
                for module in network.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.train()
        for section in batches(len(order)):
            inputs = torch.as_tensor(features[order[section]], device=device).unsqueeze(1)
            embedding = networks[0](inputs)
            p1 = networks[1](embedding)[0]
            p2 = networks[2](embedding)[0]
            probability = (p1 + p2) / 2
            if not torch.isfinite(probability).all():
                raise RuntimeError('Non-finite diagnostic prediction.')
            predictions.extend(probability.argmax(1).cpu().tolist())
            head1.extend(p1.argmax(1).cpu().tolist())
            head2.extend(p2.argmax(1).cpu().tolist())
            confidences.extend(probability.max(1).values.cpu().tolist())
    truth = labels[order]
    metrics = classification_metrics(truth, predictions)
    metrics.update(predicted_positive_fraction=float(np.mean(predictions)),
                   confident_fraction=float(np.mean(np.array(confidences) > .99)),
                   mean_confidence=float(np.mean(confidences)),
                   head1=classification_metrics(truth, head1), head2=classification_metrics(truth, head2))
    return metrics


@torch.no_grad()
def recalibrate(networks, features):
    """Experimental BN-only calibration: no labels, gradients, or optimizer steps."""
    models = deepcopy(networks)
    for network in models:
        network.eval()
        for module in network.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.train()
                module.reset_running_stats()
                module.momentum = None
    device = next(models[0].parameters()).device
    order = np.random.RandomState(8).permutation(len(features))
    for section in batches(len(order)):
        x = torch.as_tensor(features[order[section]], device=device).unsqueeze(1)
        embedding = models[0](x)
        models[1](embedding); models[2](embedding)
    for network in models:
        network.eval()
    return models


class PhaseAudit:
    def __init__(self, directory, networks, direction, label_directory=None, seed_channel_order='native'):
        self.directory = Path(directory) / 'phase-audit'
        self.directory.mkdir(exist_ok=True)
        self.networks, self.direction = networks, direction
        self.datasets = {name: load_features(name, label_directory=label_directory,
                                           seed_channel_order=seed_channel_order) for name in ('SEED', 'DEAP')}

    def record(self, name):
        path = self.directory / f'{name}.json'
        if path.exists():
            return
        result = {'phase': name, 'direction': self.direction, 'target_labels_used_only_for_scoring': True,
                  'source_score_is_resubstitution': True, 'datasets': {}}
        for dataset, (x, y, _) in self.datasets.items():
            result['datasets'][dataset] = {
                'eval': score_arrays(self.networks, x, y),
                'batch_statistics_shuffled': score_arrays(self.networks, x, y, batch_statistics=True, shuffle=True)}
        torch.save({'models': {key: network.state_dict() for key, network in
                              zip(('G', 'C1', 'C2'), self.networks)}, 'phase': name,
                    'direction': self.direction}, self.directory / f'{name}.pt')
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'event': 'phase_audit', 'phase': name,
                          'accuracy': {k: v['eval']['accuracy'] for k, v in result['datasets'].items()}}), flush=True)


def checkpoint_models(path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    model = Model()
    networks = [model.Generator(), model.Classifier(2), model.Classifier(2)]
    for name, network in zip(('G', 'C1', 'C2'), networks):
        network.to(device)
        network.load_state_dict(payload['models'][name])
    return networks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='diagnostics/audit-20261018/final-checkpoints.json')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    data = {name: load_features(name) for name in ('DEAP', 'SEED')}
    report = {}
    for direction in ('seed-to-deap', 'deap-to-seed'):
        networks = checkpoint_models(ROOT / 'diagnostics' / 'reproduction' / f'{direction}-original-seed8' / 'latest.pt', args.device)
        report[direction] = {}
        for dataset, (x, y, _) in data.items():
            result = {'eval': score_arrays(networks, x, y),
                      'batch_statistics_shuffled': score_arrays(networks, x, y, batch_statistics=True, shuffle=True),
                      'batch_statistics_chronological': score_arrays(networks, x, y, batch_statistics=True)}
            calibrated = recalibrate(networks, x)
            result['bn_recalibrated_same_domain'] = score_arrays(calibrated, x, y)
            report[direction][dataset] = result
            print(direction, dataset, {key: round(value['balanced_accuracy'], 4) for key, value in result.items()}, flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
