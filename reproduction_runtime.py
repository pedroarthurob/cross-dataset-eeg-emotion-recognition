"""Atomic epoch checkpoints, source snapshots and logs for long experiments."""
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from datetime import datetime

import numpy as np
import torch


SOURCE_FILES = ('main.py', 'model.py', 'load_data.py', 'prepare_data.py',
                'compute_clusters.py', 'utils.py', 'adaptation_check.py',
                'transfer_evaluation.py', 'reproduction_runtime.py', 'reproduce.py', 'requirements.txt',
                'audit_diagnostics.py', 'audit_data.py', 'domain_alignment.py',
                'audit_seed_tta.py', 'data_processor.py')


def source_hashes(root):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def atomic_save(payload, destination):
    destination = Path(destination)
    handle, temporary = tempfile.mkstemp(prefix='.checkpoint-', dir=destination.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


class ExperimentRun:
    def __init__(self, directory, config, networks, optimizers):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = dict(vars(config))
        self.networks, self.optimizers = networks, optimizers
        self.hashes = source_hashes(Path(__file__).resolve().parent)
        self.stage, self.next_epoch, self.state = 'pretraining', 0, {}
        self.steps = {}
        self.target_gradient_confirmed = False
        checkpoint = self.directory / 'latest.pt'
        if checkpoint.exists() and not config.resume:
            raise ValueError('Execução existente: use --resume ou outro --run-dir.')
        if config.resume:
            if not checkpoint.exists():
                raise ValueError('Checkpoint latest.pt ausente para retomada.')
            # Only load checkpoints created locally by this runner.
            payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
            for name in ('direction', 'seed', 'adapt_classifiers', 'pretrain_epochs',
                         'cluster_epochs', 'adapt_epochs', 'selection_rounds', 'entropy_threshold'):
                if payload['config'][name] != self.config[name]:
                    raise ValueError(f'Configuração diferente na retomada: {name}.')
            if payload['config'].get('phase_audit', False) != self.config.get('phase_audit', False):
                raise ValueError('Configuração diferente na retomada: phase_audit.')
            if payload['config'].get('deap_label_dir') != self.config.get('deap_label_dir'):
                raise ValueError('Configuração diferente na retomada: deap_label_dir.')
            if payload['config'].get('seed_channel_order', 'native') != self.config.get('seed_channel_order', 'native'):
                raise ValueError('Configuração diferente na retomada: seed_channel_order.')
            if payload['config'].get('seed_tta_input', 'legacy') != self.config.get('seed_tta_input', 'legacy'):
                raise ValueError('Configuração diferente na retomada: seed_tta_input.')
            if payload['source_hashes'] != self.hashes:
                raise ValueError('Código diferente do checkpoint; retome com a mesma versão.')
            for key, network in zip(('G', 'C1', 'C2'), networks):
                network.load_state_dict(payload['models'][key])
            for optimizer, state in zip(optimizers, payload['optimizers']):
                optimizer.load_state_dict(state)
            self.stage, self.next_epoch, self.state = payload['stage'], payload['next_epoch'], payload['state']
            self.steps = payload['steps']
            self.target_gradient_confirmed = payload['target_gradient_confirmed']
            random.setstate(payload['python_rng'])
            np.random.set_state(payload['numpy_rng'])
            torch.set_rng_state(payload['torch_rng'])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(payload['cuda_rng'])
            self.event('resume', stage=self.stage, next_epoch=self.next_epoch)
        else:
            source = self.directory / 'source'
            source.mkdir(exist_ok=True)
            root = Path(__file__).resolve().parent
            for name in SOURCE_FILES:
                (source / name).write_bytes((root / name).read_bytes())
            self.save('pretraining', 0, {})
        (self.directory / 'config.json').write_text(json.dumps(self.config, indent=2) + '\n')

    def event(self, kind, **values):
        record = {'time': datetime.now().astimezone().isoformat(timespec='seconds'), 'event': kind, **values}
        with (self.directory / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def record_loss(self, phase, loss, target_features=None, **values):
        if not torch.isfinite(loss):
            raise RuntimeError(f'Perda não finita: {phase}.')
        self.steps[phase] = self.steps.get(phase, 0) + 1
        if target_features is not None and values.get('confident_target', 0) and not self.target_gradient_confirmed:
            gradient, = torch.autograd.grad(loss, target_features, retain_graph=True, allow_unused=True)
            if gradient is not None:
                if not torch.isfinite(gradient).all():
                    raise RuntimeError('Gradiente alvo não finito.')
                norm = float(gradient.norm())
                if norm > 0:
                    self.target_gradient_confirmed = True
                    self.event('target_gradient_confirmed', norm=norm)
        if self.steps[phase] % 100 == 0:
            self.event('training', phase=phase, step=self.steps[phase], loss=float(loss.detach()), **values)

    def check_gradients(self):
        finite = [torch.isfinite(parameter.grad).all() for network in self.networks
                  for parameter in network.parameters() if parameter.grad is not None]
        if finite and not torch.stack(finite).all():
            raise RuntimeError('Gradiente não finito; checkpoint anterior preservado.')

    def save(self, stage, next_epoch, state):
        payload = {
            'stage': stage, 'next_epoch': next_epoch, 'state': state, 'config': self.config,
            'steps': self.steps, 'source_hashes': self.hashes,
            'target_gradient_confirmed': self.target_gradient_confirmed,
            'models': {name: network.state_dict() for name, network in zip(('G', 'C1', 'C2'), self.networks)},
            'optimizers': [optimizer.state_dict() for optimizer in self.optimizers],
            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        atomic_save(payload, self.directory / 'latest.pt')
        self.stage, self.next_epoch, self.state = stage, next_epoch, state
        self.event('checkpoint', stage=stage, next_epoch=next_epoch,
                   round=int(state.get('round', 0)), steps=self.steps)
