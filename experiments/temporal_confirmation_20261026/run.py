"""Fixed early calibration; multiple future blocks; disjoint development/confirmation people."""
import sys,json,csv,platform,subprocess
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import distributions
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.temporal_controls_20261026.run import presentation_order,fit_predict,score,digest,save,normalize_features
OUT=ROOT/'diagnostics/temporal-confirmation-20261026'
PRIOR=ROOT/'diagnostics/temporal-controls-20261026'
SPECTRAL=ROOT/'diagnostics/spectral-controls-20261026'
BUDGETS=[5,10]
BLOCKS={'11-20':np.arange(10,20),'21-30':np.arange(20,30),'31-40':np.arange(30,40)}
PERMS=19

def cohorts():
    ids=np.random.RandomState(20261027).permutation([f'{n:02d}' for n in range(1,33)])
    return {'development':sorted(ids[:16].tolist()),'confirmation':sorted(ids[16:].tolist())}

def shift_pairs(subject,budget,block):
    pairs=np.array([(a,b) for a in range(1,budget) for b in range(1,10)])
    rng=np.random.default_rng(np.random.SeedSequence([20261027,subject,budget,block]))
    return pairs[rng.choice(len(pairs),PERMS,replace=False)]

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    groups=cohorts()
    assert not set(groups['development'])&set(groups['confirmation'])
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'DEAP only; internally separated people, NOT pristine external confirmation',
          'cohorts':groups,'cohort_seed':20261027,'budgets':BUDGETS,'calibration':'first K presentations; frozen model, no update at future blocks',
          'test_blocks':{k:(v+1).tolist() for k,v in BLOCKS.items()},'representations':['published','full'],
          'model':'fixed logistic C1 balanced lbfgs max_iter2000; per-window minmax then training-only StandardScaler; constant fallback for one-class training',
          'selection':'NONE: both budgets and representations reported; development does not choose configurations; confirmation files loaded only after development completes and protocol lock is written',
          'primary_metric':'trial balanced accuracy, mean eligible blocks per person then equal-person mean; report block-specific values and eligible counts',
          'secondary':'window BA, accuracy and two-label macroF1, majority baseline; BA null when test has one class',
          'null':'19 unique pairs of nonzero train/test circular label shifts per person,budget,block, shared across representations; same fitted train-shift model reused across blocks/pairs without label access',
          'null_limit':'descriptive only; circular stationarity unproven; shifts may create identical label configurations; no p-values',
          'leakage':'never fit scaler or model using future test labels; no cross-block updates; calibration labels from same person are explicitly allowed, this is supervised personal calibration not UDA',
          'limitations':'previous analyses exposed all DEAP persons; one session; common stimuli; no unseen-day or SEED generalization claim',
          'command':'.venv/bin/python -u experiments/temporal_confirmation_20261026/run.py'}
    save(OUT/'plan.json',plan)
    code=OUT/'code';code.mkdir()
    for name,p in [('run.py',Path(__file__)),('temporal_helpers.py',ROOT/'experiments/temporal_controls_20261026/run.py'),('transfer_evaluation.py',ROOT/'transfer_evaluation.py')]:
        (code/name).write_bytes(p.read_bytes())
    env={'python':platform.python_version(),'packages':sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()),
         'code_hashes':{p.name:digest(p) for p in code.iterdir()},'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)}
    save(OUT/'environment.json',env)
    metadata=ROOT/'data/DEAP/recovered-labels-v1/participant_ratings.csv'
    with metadata.open(newline='') as f:rows=list(csv.DictReader(f))
    expected=json.loads((PRIOR/'input-hashes.json').read_text());assert digest(metadata)==expected[str(metadata.relative_to(ROOT))]
    hashes={str(metadata.relative_to(ROOT)):digest(metadata)};real=[];null=[];models=[];orders=[]
    with threadpool_limits(limits=1):
        for phase,subjects in groups.items():
            if phase=='confirmation':
                assert (OUT/'development-completed.json').exists()
                save(OUT/'confirmation-lock.json',{'utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':digest(OUT/'plan.json'),
                    'development_results_sha256':digest(OUT/'development-results.json'),'code_hashes':env['code_hashes'],'selected_configuration':None,'all_conditions_prespecified':True})
            for s in subjects:
                folder=OUT/s;folder.mkdir();n=int(s);order,times=presentation_order(rows,n)
                lp=ROOT/f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{s}.npy';wp=ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{s}.npy'
                labels=(np.load(lp)[:,0]>4.5).astype('int64');np.testing.assert_array_equal(np.repeat(labels,58),(np.load(wp).ravel()>4.5).astype('int64'))
                for p in [lp,wp]:hashes[str(p.relative_to(ROOT))]=digest(p);assert digest(p)==expected[str(p.relative_to(ROOT))]
                y=labels[order];data={}
                np.savez(folder/'order.npz',labels=y,experiment_ids=order+1,start_times=times)
                orders.append({'subject':s,'phase':phase,'test_class_counts':{b:np.bincount(y[t],minlength=2).tolist() for b,t in BLOCKS.items()}})
                for rep,p in [('published',ROOT/f'data/DEAP/preprocessed/PSD_sub_{s}.npy'),('full',SPECTRAL/f'features/PSD_full_sub_{s}.npy')]:
                    hashes[str(p.relative_to(ROOT))]=digest(p);assert digest(p)==expected[str(p.relative_to(ROOT))]
                    data[rep]=normalize_features(np.load(p)).reshape(40,58,160)[order]
                for budget in BUDGETS:
                    train=np.arange(budget);future=np.arange(10,40)
                    pairs_by_block={b:shift_pairs(n,budget,i) for i,b in enumerate(BLOCKS)}
                    for rep,x in data.items():
                        tx=x[train].reshape(-1,160);vx=x[future].reshape(-1,160)
                        scaler=StandardScaler().fit(tx);tx=scaler.transform(tx);vx=scaler.transform(vx)
                        # Fitting accesses calibration labels only; predictions row-independent.
                        prob,model=fit_predict(tx,np.repeat(y[train],58),vx)
                        shifted=[]
                        for shift in range(1,budget):
                            p,_=fit_predict(tx,np.repeat(np.roll(y[train],shift),58),vx);shifted.append(p)
                        shifted=np.stack(shifted)
                        np.savez_compressed(folder/f'{rep}-{budget}.npz',probabilities=prob,null_train_shift_probabilities=shifted,
                                            scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,**model)
                        models.append({'subject':s,'phase':phase,'representation':rep,'budget':budget,'single_class_training':len(np.unique(y[train]))==1})
                        for b,test in BLOCKS.items():
                            idx=test-10;prediction=prob.reshape(30,58,2)[idx].reshape(-1,2)
                            majority=int(y[train].mean()>.5);base=np.zeros_like(prediction);base[:,majority]=1
                            real.append({'subject':s,'phase':phase,'representation':rep,'budget':budget,'block':b,
                                         'real':score(y[test],prediction),'majority':score(y[test],base)})
                            for pi,(train_shift,test_shift) in enumerate(pairs_by_block[b],1):
                                prediction=shifted[int(train_shift)-1].reshape(30,58,2)[idx].reshape(-1,2)
                                null.append({'subject':s,'phase':phase,'representation':rep,'budget':budget,'block':b,'permutation':pi,
                                             'train_shift':int(train_shift),'test_shift':int(test_shift),**score(np.roll(y[test],int(test_shift)),prediction)})
                    for b,pairs in pairs_by_block.items():np.save(folder/f'shift-pairs-{budget}-{b}.npy',pairs)
                print(phase,s,'completed',flush=True)
                save(OUT/'results.json',real);save(OUT/'null-results.json',null)
            save(OUT/f'{phase}-results.json',[r for r in real if r['phase']==phase])
            save(OUT/f'{phase}-completed.json',{'utc':datetime.now(timezone.utc).isoformat(),'subjects':subjects})
    for name,h in hashes.items():assert digest(ROOT/name)==h
    save(OUT/'input-hashes.json',hashes);save(OUT/'models.json',models);save(OUT/'orders.json',orders)
    save(OUT/'completed.json',{'utc':datetime.now(timezone.utc).isoformat(),'real_models':len(models),'null_train_shift_models':32*2*((5-1)+(10-1)),
                              'real_block_evaluations':len(real),'null_block_evaluations':len(null),'single_class_real_models':sum(m['single_class_training'] for m in models),
                              'input_files_unchanged':len(hashes),'target_used':False})

if __name__=='__main__':main()
