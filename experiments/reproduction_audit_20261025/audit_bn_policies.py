"""Prespecified, frozen-weight BN diagnostics. No target labels calibrate BN."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from audit_diagnostics import checkpoint_models, load_features, recalibrate, batches
from transfer_evaluation import classification_metrics

@torch.no_grad()
def predict(networks,x,policy):
    for n in networks:
        n.eval()
        if policy.startswith('batch_'):
            for module in n.modules():
                if isinstance(module,torch.nn.modules.batchnorm._BatchNorm): module.train()
    order=np.random.RandomState(8).permutation(len(x)) if policy=='batch_shuffled' else np.arange(len(x))
    predictions=np.zeros(len(x),dtype=np.int64)
    for section in batches(len(x)):
        indices=order[section]
        feat=networks[0](torch.from_numpy(x[indices]).unsqueeze(1))
        probabilities=(networks[1](feat)[0]+networks[2](feat)[0])/2
        assert torch.isfinite(probabilities).all()
        predictions[indices]=probabilities.argmax(1).numpy()
    return predictions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    directory=Path(args.run_dir)
    config=json.loads((directory/'config.json').read_text())
    output=Path(args.output)
    output.mkdir(exist_ok=False)
    source,target=('DEAP','SEED') if config['direction']=='deap-to-seed' else ('SEED','DEAP')
    options=dict(label_directory=ROOT/'data/DEAP/recovered-labels-v1',seed_channel_order=config.get('seed_channel_order','native'))
    xs,_,_=load_features(source,**options)
    xt,y,groups=load_features(target,**options)
    networks=checkpoint_models(directory/'latest.pt','cpu')
    saved=[p.detach().clone() for n in networks for p in n.parameters()]
    result=dict(run=str(directory),source=source,target=target,optimizer_steps=0,
                target_labels_only_for_scoring=True,policies={})
    # Fixed before seeing the scores; do not select a policy from target accuracy.
    for policy in ('saved_statistics','source_recalibration','target_recalibration','batch_shuffled','batch_chronological'):
        models=recalibrate(networks,xs if policy=='source_recalibration' else xt) if policy.endswith('_recalibration') else deepcopy(networks)
        pred=predict(models,xt,policy)
        assert all(torch.equal(a,b) for a,b in zip(saved,[p for n in models for p in n.parameters()]))
        metrics=classification_metrics(y,pred)
        metrics['by_subject']={str(g):classification_metrics(y[groups==g],pred[groups==g]) for g in np.unique(groups)}
        metrics['mean_subject_balanced_accuracy']=float(np.mean([m['balanced_accuracy'] for m in metrics['by_subject'].values()]))
        result['policies'][policy]=metrics
        np.savez_compressed(output/(policy+'.npz'),truth=y,predictions=pred,groups=groups)
        (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
        print(policy,metrics['accuracy'],metrics['balanced_accuracy'],flush=True)
    result['trainable_parameters_unchanged']=True
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
