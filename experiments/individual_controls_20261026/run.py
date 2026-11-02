"""DEAP within-person whole-trial holdouts and conditional trial-label permutations."""
import sys, json, hashlib, warnings, platform, subprocess
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import distributions
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from transfer_evaluation import normalize_features, classification_metrics
OUT=ROOT/'diagnostics/individual-controls-20261026'
SPECTRAL=ROOT/'diagnostics/spectral-controls-20261026'
SPLITS=[8,18,28]
PERMUTATIONS=19

def save(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def split_trials(y,seed):
    counts=np.bincount(y,minlength=2)
    if min(counts)<2: raise ValueError('not enough minority trials')
    train,test=train_test_split(np.arange(40),test_size=10,stratify=y,random_state=seed)
    return np.sort(train),np.sort(test)

def permuted_labels(y,train,test,subject,split,index):
    rng=np.random.default_rng(np.random.SeedSequence([20261026,subject,split,index]))
    out=y.copy()
    out[train]=rng.permutation(y[train]); out[test]=rng.permutation(y[test])
    return out

def score(y_trials,prob):
    # Probability rows in ascending trial order, 58 contiguous windows per trial.
    y=np.repeat(y_trials,58)
    trial_prob=prob.reshape(len(y_trials),58,2).mean(1)
    return {'window':classification_metrics(y,prob.argmax(1)),
            'trial':classification_metrics(y_trials,trial_prob.argmax(1))}

def fit(x,y):
    clf=LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=2000,random_state=8)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning); clf.fit(x,y)
    return clf

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'DEAP only, exploratory within-person diagnosis; no target access',
          'representations':['published','full'],'splits':SPLITS,'train_trials':30,'test_trials':10,
          'split_policy':'stratified on real trial labels, fixed and shared across representations/permutations',
          'model':'LogisticRegression C=1 balanced lbfgs max_iter2000 random_state8; no hyperparameter or epoch selection',
          'normalization':'window minmax followed by StandardScaler fit only 30 training trials; same scaler for all permutations',
          'permutations':PERMUTATIONS,'permutation_policy':'shuffle trial labels separately within fixed training and test partitions, preserve class counts; all58 windows share label; independently permuted for each participant/split/index; same draws for both representations',
          'null_interpretation':'conditional diagnostic of label association given split/class counts, not proof of trial exchangeability or absence of temporal/stimulus confounding; no significance claim with 19 permutations',
          'metrics':'accuracy, BA, macroF1 per window and per whole trial (mean probabilities); participant means across 3 overlapping splits, then equal-person mean',
          'cross_person':'reuse spectral linear-minmax test predictions in 3 participant holdouts, compare exactly same held trials; report per group split, not pooled independent observations',
          'limitations':'within-person gets labeled calibration from same person; cross-person has20 other training persons; different training budgets; trials share recording context; subject splits overlap; historical analyses exposed data',
          'command':'.venv/bin/python -u experiments/individual_controls_20261026/run.py'}
    save(OUT/'plan.json',plan)
    code=OUT/'code'; code.mkdir()
    for f in [Path(__file__),ROOT/'transfer_evaluation.py']: (code/f.name).write_bytes(f.read_bytes())
    save(OUT/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,
         'packages':sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()),
         'code_hashes':{p.name:digest(p) for p in code.iterdir()},
         'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)})
    prior_hashes=json.loads((SPECTRAL/'input-hashes.json').read_text())
    extracted={r['subject']:r['feature_sha256'] for r in json.loads((SPECTRAL/'extraction-audit.json').read_text())}
    hashes={}; records=[]; null_records=[]; split_records=[]; skipped=[]
    with threadpool_limits(limits=1):
        for n in range(1,33):
            subject=f'{n:02d}'; folder=OUT/subject; folder.mkdir()
            label_path=ROOT/f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{subject}.npy'
            window_path=ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{subject}.npy'
            y=(np.load(label_path)[:,0]>4.5).astype('int64')
            np.testing.assert_array_equal(np.repeat(y,58),(np.load(window_path).ravel()>4.5).astype('int64'))
            for p in [label_path,window_path]:
                hashes[str(p.relative_to(ROOT))]=digest(p); assert digest(p)==prior_hashes[str(p.relative_to(ROOT))]
            if np.bincount(y,minlength=2).min()<2:
                skipped.append({'subject':subject,'reason':'fewer than2 trials in a class'}); continue
            data={}
            for rep,p in [('published',ROOT/f'data/DEAP/preprocessed/PSD_sub_{subject}.npy'),('full',SPECTRAL/f'features/PSD_full_sub_{subject}.npy')]:
                hashes[str(p.relative_to(ROOT))]=digest(p)
                assert digest(p)==(prior_hashes[str(p.relative_to(ROOT))] if rep=='published' else extracted[subject])
                data[rep]=normalize_features(np.load(p))
                assert data[rep].shape==(2320,160)
            for split in SPLITS:
                train,test=split_trials(y,split)
                assert not set(train)&set(test) and len(set(train)|set(test))==40
                trial_ids=np.repeat(np.arange(40),58); train_mask=np.isin(trial_ids,train); test_mask=np.isin(trial_ids,test)
                permutations=np.stack([permuted_labels(y,train,test,n,split,b) for b in range(1,PERMUTATIONS+1)])
                np.savez(folder/f'split-{split}.npz',train=train,test=test,real_labels=y,permuted_trial_labels=permutations)
                split_records.append({'subject':subject,'split':split,'train_trial_ids_one_based':(train+1).tolist(),'test_trial_ids_one_based':(test+1).tolist(),
                                      'train_counts':np.bincount(y[train],minlength=2).tolist(),'test_counts':np.bincount(y[test],minlength=2).tolist()})
                for rep,x in data.items():
                    scaler=StandardScaler().fit(x[train_mask]); tx=scaler.transform(x[train_mask]); vx=scaler.transform(x[test_mask])
                    model=fit(tx,np.repeat(y[train],58)); prob=model.predict_proba(vx)
                    result={'subject':subject,'split':split,'representation':rep,'real':score(y[test],prob),
                            'train_resubstitution':score(y[train],model.predict_proba(tx)),
                            'majority':score(y[test],np.tile([1,0] if y[train].mean()<=.5 else [0,1],(len(vx),1))),
                            'iterations':model.n_iter_.tolist()}
                    null_prob=[]
                    for b,permuted in enumerate(permutations,1):
                        null_model=fit(tx,np.repeat(permuted[train],58)); p=null_model.predict_proba(vx); null_prob.append(p.astype('float32'))
                        null_records.append({'subject':subject,'split':split,'representation':rep,'permutation':b,**score(permuted[test],p)})
                    np.savez_compressed(folder/f'{rep}-{split}.npz',real_probabilities=prob,permuted_probabilities=np.stack(null_prob),
                                        test_trial_ids=test,truth=y[test],coef=model.coef_,intercept=model.intercept_,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_)
                    records.append(result)
                print('subject',subject,'split',split,'completed',flush=True)
            save(OUT/'results.json',records); save(OUT/'permutation-results.json',null_records); save(OUT/'splits.json',split_records)
    save(OUT/'skipped.json',skipped); save(OUT/'input-hashes.json',hashes)
    # Matched comparison to models trained only on OTHER participants, using frozen prior predictions.
    comparisons=[]; prediction_hashes={}
    for group_split in [20261026,20261027,20261028]:
        for rep in ['published','full']:
            path=SPECTRAL/f'linear-{rep}-minmax-{group_split}/test.npz'
            prediction_hashes[str(path.relative_to(ROOT))]=digest(path)
            old=np.load(path)
            for subject in np.unique(old['groups']):
                person=old['groups']==subject
                assert person.sum()==2320
                for split in SPLITS:
                    own=np.load(OUT/subject/f'{rep}-{split}.npz'); trials=own['test_trial_ids']
                    pred=old['probabilities'][person].reshape(40,58,2)[trials].reshape(-1,2)
                    truth=old['truth'][person].reshape(40,58)[trials]
                    np.testing.assert_array_equal(truth,np.repeat(own['truth'][:,None],58,axis=1))
                    comparisons.append({'group_split':group_split,'subject':subject,'trial_split':split,'representation':rep,
                                        'within':score(own['truth'],own['real_probabilities']),'cross':score(own['truth'],pred)})
    save(OUT/'matched-cross-person.json',comparisons); save(OUT/'cross-person-prediction-hashes.json',prediction_hashes)
    for name,h in hashes.items(): assert digest(ROOT/name)==h
    save(OUT/'completed.json',{'utc':datetime.now(timezone.utc).isoformat(),'real_fits':len(records),'permuted_fits':len(null_records),
                              'subjects':32-len(skipped),'input_files_unchanged':len(hashes),'matched_comparisons':len(comparisons),'target_used':False})

if __name__=='__main__':main()
