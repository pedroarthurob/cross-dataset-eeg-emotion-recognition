"""Verify and summarize both fixed prototype controls without selecting epochs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'diagnostics/reproduction'
OUT=ROOT/'diagnostics/prototype-control-20261025-v2'

def main():
    prior=json.loads((ROOT/'diagnostics/investigation-20261025/summary.json').read_text())
    report={'scope':'exploratory fixed seed 8; target labels score final models only','runs':{}}
    pairs=[('prototype-control-20261025-v2','original_aligned'),
           ('prototype-both-control-20261025','both_aligned')]
    queued=json.loads((ROOT/'diagnostics/prototype-both-control-20261025/plan.json').read_text())
    if queued['status']=='cancelled_before_training':
        report['cancelled_control']=queued
        pairs=pairs[:1]
    for name,baseline in pairs:
        directory=RUNS/name
        payload=torch.load(directory/'latest.pt',map_location='cpu',weights_only=False)
        assert payload['stage']=='complete'
        for file,digest in payload['source_hashes'].items():
            assert hashlib.sha256((directory/'source'/file).read_bytes()).hexdigest()==digest
        assert all(torch.isfinite(t).all() for m in payload['models'].values() for t in m.values())
        result=json.loads((directory/'results.json').read_text())
        base=prior['runs'][baseline]
        record={'baseline':baseline,'result':result,'phase_equivalence':{}}
        source_baseline=RUNS/'audit-deap-to-seed-reference-aligned-seed8/phase-audit'
        for phase in ['after_pretraining','after_source_clustering']:
            x=torch.load(source_baseline/(phase+'.pt'),map_location='cpu',weights_only=False)['models']
            y=torch.load(directory/'phase-audit'/(phase+'.pt'),map_location='cpu',weights_only=False)['models']
            same=all(torch.equal(x[m][k],y[m][k]) for m in x for k in x[m])
            assert same
            record['phase_equivalence'][phase]=same
        record['delta_without_tta_pp']={m:100*(result['without_tta'][m]-base['without_tta'][m]) for m in ['accuracy','balanced_accuracy','macro_f1']}
        base_people={p['subject']:p for p in base['subjects']}
        delta=np.array([100*(p['without_tta']['balanced_accuracy']-base_people[p['subject']]['without_tta']['balanced_accuracy']) for p in result['subjects']])
        boot=np.random.RandomState(20261025).choice(delta,size=(10000,len(delta)),replace=True).mean(1)
        record['paired_subject_comparison']={'improved':int(np.sum(delta>0)),'total':len(delta),
            'mean_ba_difference_pp':float(delta.mean()),'descriptive_bootstrap_95_pp':np.percentile(boot,[2.5,97.5]).tolist(),
            'limitation':'conditional on these models; not uncertainty across training seeds'}
        rows=[json.loads(s) for s in (directory/'progress.jsonl').read_text().splitlines()]
        confidence=[r['confident_target'] for r in rows if r.get('phase')=='adaptation' and r['event']=='training']
        record['sampled_confidence']={'logged_batches':len(confidence),'zero_confident':sum(c==0 for c in confidence),'mean':float(np.mean(confidence))}
        report['runs'][name]=record
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{'no_tta':v['result']['without_tta'],'tta':v['result']['with_pc_tta'],
                        'delta':v['delta_without_tta_pp'],'confidence':v['sampled_confidence']} for k,v in report['runs'].items()},indent=2))

if __name__=='__main__':main()
