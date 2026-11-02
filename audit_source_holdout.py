"""Source-only learning check with whole participants held out, fixed before training."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from audit_diagnostics import batches, load_features, recalibrate, score_arrays
from model import Model
from reproduction_runtime import atomic_save
from utils import discrepancy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('DEAP', 'SEED'))
    parser.add_argument('--deap-label-dir')
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    directory = Path(args.output); directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'latest.pt').exists():
        parser.error('Existing run; use another output directory.')
    x, y, groups = load_features(args.dataset, label_directory=args.deap_label_dir)
    subjects = sorted(set(groups), key=int)
    rng = np.random.RandomState(8)
    held_out = rng.permutation(subjects)[:6 if args.dataset == 'DEAP' else 3].tolist()
    test = np.isin(groups, held_out)
    train_x, train_y = x[~test], y[~test]
    test_x, test_y = x[test], y[test]
    order = np.random.RandomState(8).permutation(len(train_x))
    train_x, train_y = train_x[order], train_y[order]
    # Reproduction source preparation drops the incomplete training batch.
    limit = len(train_x) // 64 * 64
    train_x, train_y = train_x[:limit], train_y[:limit]
    random.seed(8); np.random.seed(8); torch.manual_seed(8); torch.cuda.manual_seed_all(8)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    model = Model(); networks = [model.Generator().cuda(), model.Classifier(2).cuda(), model.Classifier(2).cuda()]
    optimizers = [torch.optim.Adam(n.parameters(), lr=.001, weight_decay=.0005) for n in networks]
    config = {**vars(args), 'seed': 8, 'held_out_subjects': held_out,
              'training_subjects': [s for s in subjects if s not in held_out],
              'training_windows': len(train_x), 'held_out_windows': len(test_x),
              'objective': 'authors_pretraining_exp_CE1_plus_CE2_plus_half_discrepancy',
              'target_dataset_used': False,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    source = directory / 'source'; source.mkdir(exist_ok=True)
    for filename in ('audit_source_holdout.py', 'audit_diagnostics.py', 'model.py', 'utils.py', 'transfer_evaluation.py'):
        (source / filename).write_bytes((Path(__file__).parent / filename).read_bytes())
    (directory / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    records = []
    for epoch in range(args.epochs):
        for network in networks: network.train()
        total = 0.
        for section in batches(len(train_x)):
            for optimizer in optimizers: optimizer.zero_grad()
            inputs = torch.as_tensor(train_x[section], device='cuda').unsqueeze(1)
            labels = torch.as_tensor(train_y[section], device='cuda')
            embedding = networks[0](inputs)
            first = networks[1](embedding)[1]; second = networks[2](embedding)[1]
            # The same loss as reproduction, with exactly one-hot class targets.
            target = F.one_hot(labels, 2).float()
            loss = (F.cross_entropy(first, target) + F.cross_entropy(second, target)).exp() + .5 * discrepancy(first, second)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite holdout loss.')
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for n in networks for p in n.parameters() if p.grad is not None):
                raise RuntimeError('Non-finite holdout gradient.')
            for optimizer in optimizers: optimizer.step()
            total += float(loss.detach())
        record = {'epoch': epoch + 1, 'mean_loss': total / (len(train_x) // 64)}
        if epoch in (0, 9, args.epochs - 1):
            record['train_resubstitution'] = score_arrays(networks, train_x, train_y)
            record['held_out_participants'] = score_arrays(networks, test_x, test_y)
        if epoch == args.epochs - 1:
            calibrated = recalibrate(networks, train_x)
            record['held_out_source_bn_recalibrated'] = score_arrays(calibrated, test_x, test_y)
            record['held_out_batch_statistics_shuffled'] = score_arrays(networks, test_x, test_y,
                                                                       batch_statistics=True, shuffle=True)
        records.append(record)
        with (directory / 'progress.jsonl').open('a') as stream: stream.write(json.dumps(record) + '\n')
        payload = {'models': {key: n.state_dict() for key, n in zip(('G', 'C1', 'C2'), networks)},
                   'epoch': epoch + 1, 'config': config}
        atomic_save(payload, directory / 'latest.pt')
        if 'held_out_participants' in record:
            atomic_save(payload, directory / f'epoch-{epoch + 1:02d}.pt')
        print('source_holdout', args.dataset, epoch + 1, record.get('held_out_participants', {}).get('balanced_accuracy'), flush=True)
    (directory / 'results.json').write_text(json.dumps({'config': config, 'epochs': records}, indent=2) + '\n')


if __name__ == '__main__':
    main()
