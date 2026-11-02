"""Freeze/verify design artifacts and input fingerprints. Never fits or scores models."""
import argparse,json,hashlib,sys,subprocess
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
ARTIFACTS=ROOT/'diagnostics/main-comparison-v1-plan'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def make_splits(seed):
    result={}
    for dataset,subjects in [('DEAP',[f'{i:02d}' for i in range(1,33)]),('SEED',[str(i) for i in range(1,16)])]:
        folds=np.array_split(np.random.RandomState(seed).permutation(subjects),3)
        result[dataset]=[{'fold':i+1,'validation':held.tolist(),'train':[s for s in subjects if s not in held]} for i,held in enumerate(folds)]
    return result

def validate(protocol,splits):
    assert protocol['diagnostics_status']=='closed' and protocol['execution_status']=='not_started'
    assert protocol['directions']==['deap-to-seed','seed-to-deap']
    assert splits==make_splits(protocol['validation']['split_seed'])
    for dataset,folds in splits.items():
        validation=[p for f in folds for p in f['validation']]
        assert len(validation)==len(set(validation))==protocol['datasets'][dataset]['participants']
        for f in folds:assert not set(f['train'])&set(f['validation']) and set(f['train'])|set(f['validation'])==set(validation)
    models=protocol['models'];assert [m['id'] for m in models]==['majority','logistic','linear_svm','random_forest','mlp']
    counts={m['id']:len(m['candidates'])*3*(2 if m['stochastic'] else 1) for m in models[1:]}
    assert counts==protocol['budget']['selection_fits_per_direction']
    final=sum(5 if m['stochastic'] else 1 for m in models[1:]);assert final==12
    assert 2*(sum(counts.values())+final+1)==protocol['budget']['total_fit_calls_two_directions_including_majority']==110
    assert protocol['evaluation_gate']['freeze_both_directions_before_any_new_target_score']
    assert not protocol['evaluation_gate']['retune_after_target_scores'] and not protocol['final_fit']['target_labels_in_fit_or_selection']

def inputs():
    files=[]
    for i in range(1,33):
        files.extend([ROOT/f'data/DEAP/preprocessed/PSD_sub_{i:02d}.npy',ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{i:02d}.npy'])
    for i in range(1,16):
        files.extend([ROOT/f'data/SEED/preprocessed/PSD_sub_{i}.npy',ROOT/f'data/SEED/preprocessed/labels_sub_{i}.npy'])
    files.extend(ROOT/p for p in ['data/DEAP/recovered-labels-v1/manifest.json','domain_alignment.py','transfer_evaluation.py','requirements.txt'])
    return files

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
    protocol=json.loads((HERE/'protocol.json').read_text());lock_path=HERE/'protocol-lock.json'
    if args.freeze:
        for path in [lock_path,HERE/'splits.json',ARTIFACTS]:
            if path.exists():raise FileExistsError(f'Existing artifact preserved: {path}')
        splits=make_splits(protocol['validation']['split_seed']);validate(protocol,splits)
        write(HERE/'splits.json',splits)
        ARTIFACTS.mkdir(parents=True,exist_ok=False)
        snapshot={'created_utc':datetime.now(timezone.utc).isoformat(),'purpose':'input hashes and environment only; no fitting, selection or scores',
                  'files':{str(p.relative_to(ROOT)):digest(p) for p in inputs()},
                  'versions':{name:version(name) for name in ['numpy','scikit-learn','scipy','torch']},
                  'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)}
        write(ARTIFACTS/'input-reference.json',snapshot)
        paths=[HERE/'protocol.json',HERE/'splits.json',HERE/'prepare_protocol.py',HERE/'README.md',ROOT/'docs/main-comparison-protocol-v1.md',ROOT/'docs/diagnostics-closure-20261026.md',ARTIFACTS/'input-reference.json']
        write(lock_path,{'protocol_id':protocol['protocol_id'],'frozen_utc':datetime.now(timezone.utc).isoformat(),'training_started':False,
                         'artifacts':{str(p.relative_to(ROOT)):digest(p) for p in paths}})
    lock=json.loads(lock_path.read_text());validate(protocol,json.loads((HERE/'splits.json').read_text()))
    for name,h in lock['artifacts'].items():assert digest(ROOT/name)==h,f'Artifact changed: {name}'
    snapshot=json.loads((ARTIFACTS/'input-reference.json').read_text())
    for name,h in snapshot['files'].items():assert digest(ROOT/name)==h,f'Input changed: {name}'
    for package,pinned in protocol['environment'].items():
        if package!='python':assert version(package)==pinned
    assert sys.version.split()[0]==protocol['environment']['python']
    print(json.dumps({'status':'verified','protocol':protocol['protocol_id'],'models':5,'directions':2,'source_folds_per_dataset':3,
                      'maximum_planned_fits':110,'input_hashes_checked':len(snapshot['files']),'training_started':False},indent=2))

if __name__=='__main__':main()
