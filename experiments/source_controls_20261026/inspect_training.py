"""Read selected checkpoints on their training participants only, no holdout/target."""
import json
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from run import OUT, load_source, make_nets, transform, predict, metrics, save

def main():
    torch.set_num_threads(1)
    raw,y,g=load_source()
    plan=json.loads((OUT/'plan.json').read_text())
    mask=np.isin(g,plan['split']['train'])
    scaler=StandardScaler().fit(transform(raw[mask],'ce_logpsd'))
    result=[]
    for path in sorted(OUT.glob('*/selected.pt')):
        checkpoint=torch.load(path,map_location='cpu'); condition=checkpoint['condition']
        nets=make_nets(checkpoint['seed'])
        for net,state in zip(nets,checkpoint['states']): net.load_state_dict(state)
        x=transform(raw[mask],condition,scaler)
        result.append({'condition':condition,'seed':checkpoint['seed'],'epoch':checkpoint['epoch'],
                       'train_resubstitution':metrics(y[mask],predict(nets,x).argmax(1),g[mask])})
    save(OUT/'training-inspection.json',result)
    for r in result:
        print(r['condition'],r['seed'],r['epoch'],r['train_resubstitution']['accuracy'],r['train_resubstitution']['mean_subject_balanced_accuracy'])

if __name__=='__main__': main()
