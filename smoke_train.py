"""Validate source pretraining and target inputs; this is not a full UDA experiment."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from load_data import Load_Data
from model import Model
from prepare_data import Prepare_Data


def pretraining_loss(generator, classifiers, inputs, labels):
    """Same source objective as main.py: exp(CE1 + CE2) + 0.5 * discrepancy."""
    features = generator(inputs)
    outputs = [classifier(features) for classifier in classifiers]
    one_hot = F.one_hot(labels, num_classes=2).float()
    classification = sum(F.cross_entropy(logits, one_hot) for _, logits in outputs)
    discrepancy = (outputs[0][0] - outputs[1][0]).abs().mean()
    return classification.exp() + 0.5 * discrepancy


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA indisponível; execute em um terminal WSL com acesso à GPU.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    loader, preparer = Load_Data(), Prepare_Data()
    source = loader.load_P_SEED([str(args.source_subject)])
    target = loader.load_P_DEAP([f'{args.target_subject:02d}'])
    source_batches, source_labels = preparer.Prepare_SEED(*source, args.batch_size, 2)
    target_batches, _ = preparer.Prepare_DEAP(*target, args.batch_size, 2)
    count = min(args.batches, len(source_batches))
    if count == 0 or len(target_batches) == 0:
        raise ValueError('Dados insuficientes para um lote completo na origem e no alvo.')
    # Prepare_DEAP sets legacy RNG seeds; reset them for reproducible model initialization.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    inputs = torch.from_numpy(source_batches[:count]).float().swapaxes(2, 3)
    labels = torch.from_numpy(source_labels[:count]).long()
    target_inputs = torch.from_numpy(target_batches[:1]).float().swapaxes(2, 3)
    if not torch.isfinite(inputs).all() or not torch.isfinite(target_inputs).all():
        raise ValueError('Características normalizadas não finitas.')
    if set(labels.unique().tolist()) != {0, 1}:
        raise ValueError('O treino curto precisa de exemplos das duas classes.')
    model = Model()
    networks = [model.Generator().cuda(), model.Classifier(2).cuda(), model.Classifier(2).cuda()]
    generator, *classifiers = networks
    optimizers = [torch.optim.Adam(network.parameters(), lr=0.001) for network in networks]
    initial_parameters = [next(network.parameters()).detach().clone() for network in networks]

    def evaluate_training_subset():
        for network in networks:
            network.eval()
        with torch.no_grad():
            losses = [pretraining_loss(generator, classifiers, x.cuda(), y.cuda()).item()
                      for x, y in zip(inputs, labels)]
        return float(np.mean(losses))

    torch.cuda.reset_peak_memory_stats()
    initial_loss = evaluate_training_subset()
    for network in networks:
        network.train()
    losses = []
    for step in range(args.steps):
        index = step % count
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss = pretraining_loss(generator, classifiers, inputs[index].cuda(), labels[index].cuda())
        if not torch.isfinite(loss):
            raise RuntimeError(f'Perda não finita no passo {step + 1}.')
        loss.backward()
        for network in networks:
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in network.parameters()):
                raise RuntimeError(f'Gradiente não finito no passo {step + 1}.')
        for optimizer in optimizers:
            optimizer.step()
        losses.append(float(loss.item()))
        if (step + 1) % count == 0 or step + 1 == args.steps:
            print(f'Passo {step + 1}/{args.steps}: perda de treino {losses[-1]:.6f}', flush=True)
    updated = [not torch.equal(before, next(network.parameters()).detach())
               for before, network in zip(initial_parameters, networks)]
    if not all(updated):
        raise RuntimeError('Um dos três modelos não recebeu atualização.')
    final_loss = evaluate_training_subset()
    with torch.no_grad():
        # This checks target input compatibility, without target-label training or accuracy claims.
        predictions = [classifier(generator(target_inputs[0].cuda()))[0] for classifier in classifiers]
        prediction = sum(predictions) / 2
    if not torch.isfinite(prediction).all() or not torch.allclose(
            prediction.sum(dim=1), torch.ones(args.batch_size, device='cuda'), atol=1e-6):
        raise RuntimeError('Predições alvo inválidas.')
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    parent = Path(args.output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%dT%H%M%S-'), dir=parent))
    states = {name: {key: value.cpu() for key, value in network.state_dict().items()}
              for name, network in zip(('G', 'C1', 'C2'), networks)}
    checkpoint = output / 'checkpoint.pt'
    torch.save({'models': states, 'optimizers': [optimizer.state_dict() for optimizer in optimizers],
                'config': vars(args), 'steps_completed': args.steps}, checkpoint)
    restored = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored_networks = [model.Generator(), model.Classifier(2), model.Classifier(2)]
    for name, network in zip(('G', 'C1', 'C2'), restored_networks):
        network.load_state_dict(restored['models'][name])
        network.eval()
    with torch.no_grad():
        restored_features = restored_networks[0](target_inputs[0])
        restored_prediction = sum(network(restored_features)[0] for network in restored_networks[1:]) / 2
    torch.testing.assert_close(restored_prediction, prediction.cpu(), rtol=1e-4, atol=1e-5)
    metrics = {
        'scope': 'source_pretraining_smoke_test_only', 'config': vars(args),
        'gpu': torch.cuda.get_device_name(0), 'torch_version': str(torch.__version__),
        'source_windows_used': count * args.batch_size,
        'source_label_counts': {str(label): int((labels == label).sum()) for label in (0, 1)},
        'training_subset_eval_loss_before': initial_loss,
        'training_subset_eval_loss_after': final_loss,
        'step_training_losses': losses, 'all_three_models_updated': all(updated),
        'target_forward_pass_valid': True, 'checkpoint_reload_verified': True,
        'peak_cuda_allocated_mib': peak_allocated, 'peak_cuda_reserved_mib': peak_reserved,
    }
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(f'Perda no mesmo subconjunto de treino (modo eval): {initial_loss:.6f} → {final_loss:.6f}')
    print(f'Pico CUDA: {peak_allocated:.1f} MiB alocados; {peak_reserved:.1f} MiB reservados.')
    print(f'Checkpoint recarregado e conferido; resultados em {output}')
    print('Esta execução não mede acurácia de teste nem valida a adaptação completa.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-subject', type=int, choices=range(1, 16), default=1)
    parser.add_argument('--target-subject', type=int, choices=range(1, 33), default=1)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=8)
    parser.add_argument('--output-dir', default='diagnostics/training-smoke')
    args = parser.parse_args()
    if args.steps < 1 or args.batches < 1 or args.batch_size < 2:
        parser.error('Use passos/lotes positivos e batch-size de pelo menos 2 (BatchNorm).')
    run(args)


if __name__ == '__main__':
    main()
