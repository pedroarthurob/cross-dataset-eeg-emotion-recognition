"""Instrumentation for a bounded run of the existing SEED -> DEAP pipeline."""
from datetime import datetime
import json
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
import torch


def target_batches(samples, batch_size):
    """Retain partial batches; merge a final singleton for BatchNorm."""
    if batch_size < 2:
        raise ValueError('BatchNorm exige lotes de pelo menos dois exemplos.')
    if len(samples) < 2:
        return []
    batches = [samples[start:start + batch_size] for start in range(0, len(samples), batch_size)]
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2] = np.concatenate((batches[-2], batches[-1]))
        batches.pop()
    return batches


def target_gradient_norm(loss, features):
    gradient, = torch.autograd.grad(loss, features, retain_graph=True, allow_unused=True)
    if gradient is None:
        return 0.0
    if not torch.isfinite(gradient).all():
        raise RuntimeError('Gradiente DEAP não finito.')
    return float(gradient.norm().item())


class AdaptationCheck:
    def __init__(self, config):
        parent = Path(config.output_dir)
        parent.mkdir(parents=True, exist_ok=True)
        self.output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%dT%H%M%S-'), dir=parent))
        self.metrics = {'config': vars(config), 'protocol': 'transductive_smoke_same_target_windows',
                        'target_labels_used_in_optimization': False,
                        'classifier_update_policy': 'original_G_and_C1_only',
                        'target_batch_policy': 'retain_partial_batches_merge_singleton',
                        'test_time_augmentation': False, 'steps': {}, 'selections': [],
                        'target_feature_gradient_norms': [], 'confident_target_counts': [],
                        'gpu': torch.cuda.get_device_name(0)}
        self.networks = None
        torch.cuda.reset_peak_memory_stats()
        print(f'Diagnóstico da adaptação: {self.output}', flush=True)

    def record_step(self, loss, phase, features=None, confident_count=0):
        if not torch.isfinite(loss):
            raise RuntimeError(f'Perda não finita na fase {phase}.')
        self.metrics['steps'].setdefault(phase, []).append(float(loss.detach().item()))
        if features is not None:
            self.metrics['target_feature_gradient_norms'].append(target_gradient_norm(loss, features))
            self.metrics['confident_target_counts'].append(int(confident_count))

    def check_gradients(self):
        for network in self.networks:
            for parameter in network.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise RuntimeError('Gradiente de parâmetro não finito.')

    @staticmethod
    def predict(networks, batches):
        modes = [network.training for network in networks]
        for network in networks:
            network.eval()
        try:
            with torch.no_grad():
                predictions = []
                for batch in batches:
                    inputs = torch.as_tensor(batch, dtype=torch.float32, device='cuda').swapaxes(1, 2)
                    features = networks[0](inputs)
                    probabilities = (networks[1](features)[0] + networks[2](features)[0]) / 2
                    if not torch.isfinite(probabilities).all():
                        raise RuntimeError('Predição não finita.')
                    predictions.append(probabilities.cpu())
                return torch.cat(predictions)
        finally:
            for network, mode in zip(networks, modes):
                network.train(mode)

    def evaluate(self, networks, batches, labels):
        probabilities = self.predict(networks, batches)
        truth = labels.reshape(-1)
        predicted = probabilities.argmax(dim=1).numpy()
        return {'accuracy': float(accuracy_score(truth, predicted)),
                'balanced_accuracy': float(balanced_accuracy_score(truth, predicted)),
                'macro_f1': float(f1_score(truth, predicted, average='macro', zero_division=0)),
                'confusion_matrix': confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
                'samples': len(truth)}, probabilities

    def save_checkpoint(self, name, networks, optimizers):
        state = {'models': {key: {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
                            for key, network in zip(('G', 'C1', 'C2'), networks)},
                 'optimizers': [optimizer.state_dict() for optimizer in optimizers],
                 'config': self.metrics['config']}
        torch.save(state, self.output / name)

    def baseline(self, networks, optimizers, batches, labels):
        self.networks = networks
        self.metrics['before_adaptation'], _ = self.evaluate(networks, batches, labels)
        self.before_parameters = [[parameter.detach().cpu().clone() for parameter in network.parameters()]
                                  for network in networks]
        self.save_checkpoint('before-adaptation.pt', networks, optimizers)
        print(f'Antes da adaptação, DEAP: {self.metrics["before_adaptation"]}', flush=True)

    def selection(self, selected, rejected, batch_size):
        record = {'selected': int(selected), 'rejected': int(rejected),
                  'full_selected_batches': int(selected // batch_size),
                  'usable_selected_batches': len(target_batches(np.empty((selected, 0)), batch_size)),
                  'selected_discarded_for_batchnorm': int(selected == 1),
                  'rejected_discarded_for_batchnorm': int(rejected == 1)}
        self.metrics['selections'].append(record)
        print(f'Seleção DEAP: {record}', flush=True)

    def finish(self, networks, optimizers, batches, labels, center_counts):
        self.metrics['after_adaptation'], probabilities = self.evaluate(networks, batches, labels)
        self.metrics['parameter_changes'] = {
            name: any(not torch.equal(before, after.detach().cpu()) for before, after in zip(previous, network.parameters()))
            for name, previous, network in zip(('G', 'C1', 'C2'), self.before_parameters, networks)}
        self.metrics['target_center_counts'] = center_counts
        norms = self.metrics['target_feature_gradient_norms']
        self.metrics['adaptation_steps'] = len(norms)
        self.metrics['steps_with_target_gradient'] = sum(value > 0 for value in norms)
        self.metrics['peak_cuda_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        self.metrics['peak_cuda_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
        self.save_checkpoint('after-adaptation.pt', networks, optimizers)
        restored = torch.load(self.output / 'after-adaptation.pt', map_location='cpu', weights_only=True)
        for name, network in zip(('G', 'C1', 'C2'), networks):
            network.load_state_dict(restored['models'][name])
        torch.testing.assert_close(self.predict(networks, batches), probabilities)
        self.metrics['checkpoint_reload_verified'] = True
        changes = self.metrics['parameter_changes']
        success = bool(norms) and any(value > 0 for value in norms) and changes['G'] and changes['C1']
        self.metrics['status'] = 'adaptation_executed' if success else 'no_effective_target_adaptation'
        self.write_metrics()
        print(f'Resultado: {self.metrics["status"]}; passos={len(norms)}; '
              f'passos com gradiente DEAP={self.metrics["steps_with_target_gradient"]}', flush=True)
        print(f'Depois da adaptação, DEAP: {self.metrics["after_adaptation"]}', flush=True)
        print(f'Métricas e checkpoints: {self.output}', flush=True)
        return success

    def write_metrics(self):
        (self.output / 'metrics.json').write_text(json.dumps(self.metrics, indent=2, allow_nan=False) + '\n')

    def fail(self, error):
        self.metrics['status'] = 'failed'
        self.metrics['error'] = f'{type(error).__name__}: {error}'
        self.write_metrics()
