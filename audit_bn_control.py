"""Controlled forward-only BatchNorm experiment on a frozen clustering model."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from audit_diagnostics import checkpoint_models, load_features, score_arrays


@torch.no_grad()
def pass_statistics(networks, features):
    order = np.random.RandomState(8).permutation(len(features))
    for network in networks: network.train()
    count = (len(features) // 64) // 3
    for index in range(count):
        inputs = torch.as_tensor(features[order[index*64:(index+1)*64]], device='cuda').unsqueeze(1)
        embedding = networks[0](inputs)
        networks[1](embedding); networks[2](embedding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    data = {d: load_features(d) for d in ('SEED', 'DEAP')}
    original = checkpoint_models(Path(args.checkpoint), 'cuda')
    parameters = [[p.detach().clone() for p in network.parameters()] for network in original]
    report = {}
    for name, passes in (('unchanged', ()), ('source_twice', ('SEED','SEED')),
                          ('source_twice_then_target', ('SEED','SEED','DEAP'))):
        networks = deepcopy(original)
        for domain in passes: pass_statistics(networks, data[domain][0])
        report[name] = {domain: score_arrays(networks, x, y) for domain, (x,y,_) in data.items()}
        assert all(torch.equal(p, before) for network, saved in zip(networks, parameters)
                   for p,before in zip(network.parameters(),saved)), 'Forward-only test changed a parameter.'
        print('bn_control',name,{d:round(m['balanced_accuracy'],4) for d,m in report[name].items()},flush=True)
    report['parameters_identical_across_conditions'] = True
    report['optimizer_steps'] = 0
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
