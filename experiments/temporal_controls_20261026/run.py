"""Forward DEAP calibration, true presentation order, circular trial-label controls."""
import sys,csv,json,hashlib,warnings,platform,subprocess
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import distributions
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from transfer_evaluation import normalize_features
OUT=ROOT/'diagnostics/temporal-controls-20261026'
PRIOR=ROOT/'diagnostics/individual-controls-20261026'
SPECTRAL=ROOT/'diagnostics/spectral-controls-20261026'
CONDITIONS={'first5':np.arange(5),'first10':np.arange(10),'first20':np.arange(20),'first30':np.arange(30),'recent10':np.arange(20,30)}
TEST=np.arange(30,40);N_PERM=19

def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def presentation_order(rows,subject):
    selected=[r for r in rows if int(float(r['Participant_id']))==subject]
    assert len(selected)==40
    selected.sort(key=lambda r:int(float(r['Trial'])))
    assert [int(float(r['Trial'])) for r in selected]==list(range(1,41))
    order=np.array([int(float(r['Experiment_id']))-1 for r in selected])
    assert sorted(order.tolist())==list(range(40))
    times=np.array([float(r['Start_time']) for r in selected])
    assert np.all(np.diff(times)>0),'Presentation order disagrees with start time'
    return order,times

def shifts(subject,condition_index,n):
    pairs=np.array([(a,b) for a in range(1,n) for b in range(1,10)])
    rng=np.random.default_rng(np.random.SeedSequence([20261026,subject,condition_index]))
    return pairs[rng.choice(len(pairs),N_PERM,replace=False)]

def metric(y,p):
    cm=confusion_matrix(y,p,labels=[0,1]);counts=cm.sum(1)
    return {'samples':len(y),'class_counts':counts.tolist(),'accuracy':float(accuracy_score(y,p)),
            'balanced_accuracy':float((np.diag(cm)/counts).mean()) if (counts>0).all() else None,
            'macro_f1':float(f1_score(y,p,labels=[0,1],average='macro',zero_division=0)),
            'confusion_matrix':cm.tolist(),'predicted_positive_fraction':float(np.mean(p))}

def score(y,prob):
    return {'window':metric(np.repeat(y,58),prob.argmax(1)),
            'trial':metric(y,prob.reshape(len(y),58,2).mean(1).argmax(1))}

def fit_predict(tx,ty,vx):
    classes=np.unique(ty)
    if len(classes)==1:
        p=np.zeros((len(vx),2));p[:,classes[0]]=1
        return p,{'fallback':'single-class constant','class':int(classes[0])}
    clf=LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=2000,random_state=8)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning);clf.fit(tx,ty)
    return clf.predict_proba(vx),{'coef':clf.coef_,'intercept':clf.intercept_,'iterations':clf.n_iter_.tolist()}

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'DEAP only; chronological calibration; no SEED or target-driven selection',
          'order':'CSV Trial is presentation order; feature blocks indexed by Experiment_id; assert monotonic Start_time',
          'conditions':{k:(v+1).tolist() for k,v in CONDITIONS.items()},'test_presentations':(TEST+1).tolist(),
          'model':'fixed logistic C1 balanced lbfgs max_iter2000; window minmax + training-only StandardScaler',
          'single_class_training':'constant prediction of observed class, reported not excluded',
          'single_class_test':'accuracy and two-label macroF1 reported; BA null; report eligible cohort and paired BA on same people',
          'permutations':N_PERM,'null':'19 unique pairs of nonzero circular shifts of training and test trial labels separately; same pairs for representations; preserves order modulo wrap and class counts; no window permutation',
          'interpretation':'descriptive circular-shift control requires stationarity for inferential validity; wrap is artificial; no p-values; small numbers of shifts',
          'representations':['published','full'],'test_use':'evaluation only, no budget/representation/threshold selection',
          'comparison':'all prefixes evaluated on SAME last10 presentations; recent10 vs first10 separates recency at fixed count; first30 changes count and recency',
          'limitations':'one recording session; no between-session claim; previous analyses exposed this data; overlapping windows and related trials not independent',
          'command':'.venv/bin/python -u experiments/temporal_controls_20261026/run.py'}
    save(OUT/'plan.json',plan)
    code=OUT/'code';code.mkdir()
    for p in [Path(__file__),ROOT/'transfer_evaluation.py']:(code/p.name).write_bytes(p.read_bytes())
    save(OUT/'environment.json',{'python':platform.python_version(),'packages':sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()),
         'code_hashes':{p.name:digest(p) for p in code.iterdir()},'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)})
    metadata=ROOT/'data/DEAP/recovered-labels-v1/participant_ratings.csv'
    with metadata.open(newline='') as f:rows=list(csv.DictReader(f))
    hashes={str(metadata.relative_to(ROOT)):digest(metadata)}
    prior_hashes=json.loads((PRIOR/'input-hashes.json').read_text())
    records=[];null_records=[];orders=[]
    with threadpool_limits(limits=1):
        for n in range(1,33):
            s=f'{n:02d}';folder=OUT/s;folder.mkdir()
            order,times=presentation_order(rows,n)
            lp=ROOT/f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{s}.npy'
            wp=ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{s}.npy'
            labels=(np.load(lp)[:,0]>4.5).astype('int64')
            np.testing.assert_array_equal(np.repeat(labels,58),(np.load(wp).ravel()>4.5).astype('int64'))
            for p in [lp,wp]:hashes[str(p.relative_to(ROOT))]=digest(p);assert digest(p)==prior_hashes[str(p.relative_to(ROOT))]
            y=labels[order]
            np.savez(folder/'presentation-order.npz',experiment_ids=order+1,start_times=times,labels=y)
            orders.append({'subject':s,'experiment_ids_in_presentation_order':(order+1).tolist(),'test_class_counts':np.bincount(y[TEST],minlength=2).tolist()})
            data={}
            for rep,p in [('published',ROOT/f'data/DEAP/preprocessed/PSD_sub_{s}.npy'),('full',SPECTRAL/f'features/PSD_full_sub_{s}.npy')]:
                hashes[str(p.relative_to(ROOT))]=digest(p);assert digest(p)==prior_hashes[str(p.relative_to(ROOT))]
                data[rep]=normalize_features(np.load(p)).reshape(40,58,160)[order]
            for idx,(condition,train) in enumerate(CONDITIONS.items()):
                assert max(train)<min(TEST) and not set(train)&set(TEST)
                pairs=shifts(n,idx,len(train));train_null=np.stack([np.roll(y[train],int(a)) for a,b in pairs]);test_null=np.stack([np.roll(y[TEST],int(b)) for a,b in pairs])
                np.savez(folder/f'{condition}-labels.npz',train_positions=train+1,test_positions=TEST+1,train_truth=y[train],test_truth=y[TEST],
                         shift_pairs=pairs,null_train_labels=train_null,null_test_labels=test_null)
                for rep,x in data.items():
                    tx=x[train].reshape(-1,160);vx=x[TEST].reshape(-1,160)
                    scaler=StandardScaler().fit(tx);tx=scaler.transform(tx);vx=scaler.transform(vx)
                    prob,model=fit_predict(tx,np.repeat(y[train],58),vx)
                    majority=int(y[train].mean()>.5);baseline=np.zeros((len(vx),2));baseline[:,majority]=1
                    r={'subject':s,'condition':condition,'representation':rep,'calibration_trials':len(train),
                       'train_class_counts':np.bincount(y[train],minlength=2).tolist(),'single_class_training':len(np.unique(y[train]))==1,
                       'real':score(y[TEST],prob),'majority':score(y[TEST],baseline)}
                    probabilities=[]
                    for b in range(N_PERM):
                        p,_=fit_predict(tx,np.repeat(train_null[b],58),vx);probabilities.append(p)
                        null_records.append({'subject':s,'condition':condition,'representation':rep,'permutation':b+1,**score(test_null[b],p)})
                    np.savez_compressed(folder/f'{rep}-{condition}.npz',probabilities=prob,null_probabilities=np.stack(probabilities),
                                        scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,**model)
                    records.append(r)
                print(s,condition,'done',flush=True)
            save(OUT/'results.json',records);save(OUT/'null-results.json',null_records);save(OUT/'presentation-orders.json',orders)
    for name,h in hashes.items():assert digest(ROOT/name)==h
    save(OUT/'input-hashes.json',hashes)
    save(OUT/'completed.json',{'utc':datetime.now(timezone.utc).isoformat(),'real_conditions':len(records),'null_conditions':len(null_records),
         'single_class_real_conditions':sum(r['single_class_training'] for r in records),'subjects_with_two_test_classes':sum(min(r['test_class_counts'])>0 for r in orders),
         'unchanged_input_files':len(hashes),'target_used':False})

if __name__=='__main__':main()
