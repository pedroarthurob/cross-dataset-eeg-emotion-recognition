"""Collect paired controls, provenance checks and participant-level differences."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/investigation-20261025'
sys.path.insert(0,str(ROOT))
RUNS=ROOT/'diagnostics/reproduction'
NAMES={
    'original_native':'deap-to-seed-original-seed8-deap-recovered-v1',
    'original_aligned':'audit-deap-to-seed-reference-aligned-seed8',
    'both_native':'investigation-20261025-both-native',
    'both_aligned':'investigation-20261025-both-aligned',
}

def assignments(path):
    names={'all_centers_tensor_s','all_centers_tensor_t','loss_cd_l','loss_inter_mn',
           'loss_inter_mn_t','loss','loss_intra_l','loss_intra_l_s','loss_intra_l_t','loss_cls','loss_dis'}
    out={}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node,ast.Assign):
            for t in node.targets:
                if isinstance(t,ast.Name) and t.id in names:
                    out.setdefault(t.id,[]).append(ast.unparse(node.value))
    return out

def main():
    report={'scope':'one initialization seed, transductive target, fixed budgets; not hyperparameter selection',
            'runs':{},'paired_without_tta':{},'phase_model_comparisons':{}}
    for key,name in NAMES.items():
        folder=RUNS/name
        result=json.loads((folder/'results.json').read_text())
        checkpoint=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        assert checkpoint['stage']=='complete'
        if key.startswith('both'):
            from reproduction_runtime import source_hashes
            assert checkpoint['source_hashes']==source_hashes(ROOT)
        assert all(torch.isfinite(t).all() for d in checkpoint['models'].values() for t in d.values())
        records=[json.loads(line) for line in (folder/'progress.jsonl').read_text().splitlines()]
        confidence=[r['confident_target'] for r in records if r.get('phase')=='adaptation' and r['event']=='training']
        if key=='original_aligned':
            paired=json.loads((ROOT/'diagnostics/audit-20261018/seed-tta-filtered/results.json').read_text())
            filtered=paired['filtered_continuous_trial']
            assert filtered['without_tta']==result['without_tta']
            result={**result,'with_pc_tta':filtered['with_pc_tta'],
                    'subjects':filtered['subjects'],'seed_tta_input':'filtered',
                    'tta_note':'paired evaluation of same checkpoint, inference seed 8; training unchanged'}
        report['runs'][key]={'folder':str(folder),**result,
             'sampled_confidence':dict(logged_batches=len(confidence),zero=sum(v==0 for v in confidence),mean=float(np.mean(confidence)),
                                      scope='one record per 100 steps, not every batch')}
    for changed,baseline in [('both_native','original_native'),('both_aligned','original_aligned'),
                             ('original_aligned','original_native'),('both_aligned','both_native')]:
        a,b=report['runs'][changed],report['runs'][baseline]
        by_a={x['subject']:x['without_tta']['balanced_accuracy'] for x in a['subjects']}
        by_b={x['subject']:x['without_tta']['balanced_accuracy'] for x in b['subjects']}
        assert by_a.keys()==by_b.keys()
        differences=np.array([by_a[s]-by_b[s] for s in sorted(by_a)])*100
        rng=np.random.RandomState(20261025)
        bootstrap=rng.choice(differences,size=(10000,len(differences)),replace=True).mean(1)
        report['paired_without_tta'][changed+'_minus_'+baseline]=dict(
            accuracy_pp=100*(a['without_tta']['accuracy']-b['without_tta']['accuracy']),
            balanced_accuracy_pp=100*(a['without_tta']['balanced_accuracy']-b['without_tta']['balanced_accuracy']),
            subjects_improved=int(np.sum(differences>0)),subjects_total=len(differences),
            subject_mean_difference_pp=float(differences.mean()),
            subject_bootstrap_95_interval_pp=np.percentile(bootstrap,[2.5,97.5]).tolist(),
            limitation='descriptive conditional interval for these models; no seed variability; subjects share stimuli')
    for key in ['both_native','both_aligned']:
        base=RUNS/'audit-deap-to-seed-reference-seed8/phase-audit'
        new=RUNS/NAMES[key]/'phase-audit'
        for phase in ['after_pretraining','after_source_clustering']:
            a=torch.load(base/(phase+'.pt'),map_location='cpu',weights_only=False)['models']
            b=torch.load(new/(phase+'.pt'),map_location='cpu',weights_only=False)['models']
            same=all(torch.equal(a[m][p],b[m][p]) for m in a for p in a[m])
            assert same
            report['phase_model_comparisons'][key+'_'+phase]=same
    baseline=report['runs']['original_native']['without_tta']
    n=baseline['samples']; correct=sum(baseline['confusion_matrix'][i][i] for i in (0,1))
    discarded=n-99630
    report['count_only_accuracy_bound']=dict(samples=n,paper_samples=99630,removed=discarded,
        minimum=max(0,correct-discarded)/99630,maximum=min(correct,99630)/99630,
        scope='fixed predictions, only remove 2970 samples; not a bound on retraining or label changes')
    upstream=ROOT/'diagnostics/audit-20261018/upstream/main.py'
    old,new=assignments(upstream),assignments(ROOT/'main.py')
    report['loss_assignments_equal_upstream']={k:old[k]==new[k] for k in old}
    assert all(report['loss_assignments_equal_upstream'].values())
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'scores':{k:{m:round(v[m]['accuracy']*100,4) for m in ['without_tta','with_pc_tta']} for k,v in report['runs'].items()},
                      'paired_without_tta':report['paired_without_tta'],'count_bound':report['count_only_accuracy_bound']},indent=2))

if __name__=='__main__': main()
