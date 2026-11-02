"""Source diagnostic: hold out whole DEAP trials, never overlapping windows."""
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from transfer_evaluation import normalize_features,classification_metrics

def main():
    out=ROOT/'diagnostics/prototype-control-20261025-v2/within-subject-trials'
    out.mkdir(parents=True,exist_ok=False)
    report={'scope':'source-only diagnostic; not cross-dataset or unseen-subject generalization',
            'split':'10 whole trials held out per subject, stratified, random_state=8',
            'overlapping_windows_across_train_test':False,'subjects':[]}
    with threadpool_limits(limits=1):
        for n in range(1,33):
            s=f'{n:02d}'
            trial_labels=(np.load(ROOT/f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{s}.npy')[:,0]>4.5).astype(int)
            record={'subject':s,'trial_class_counts':np.bincount(trial_labels,minlength=2).tolist()}
            if min(record['trial_class_counts'])<2:
                record['skipped']='fewer than two trials in one class; cannot construct stratified train/test'
                report['subjects'].append(record); continue
            train,test=train_test_split(np.arange(40),test_size=10,stratify=trial_labels,random_state=8)
            x=normalize_features(np.load(ROOT/f'data/DEAP/preprocessed/PSD_sub_{s}.npy'))
            y=np.repeat(trial_labels,58); ids=np.repeat(np.arange(40),58)
            train_mask=np.isin(ids,train); test_mask=np.isin(ids,test)
            assert not np.any(train_mask & test_mask)
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=1000,random_state=8))
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                model.fit(x[train_mask],y[train_mask])
            prediction=model.predict(x[test_mask]); truth=y[test_mask]; test_ids=ids[test_mask]
            record.update(train_trials=(train+1).tolist(),test_trials=(test+1).tolist(),
                          window_metrics=classification_metrics(truth,prediction))
            trials=np.unique(test_ids)
            votes=np.array([int(np.mean(prediction[test_ids==i])>.5) for i in trials])
            record['trial_majority_metrics']=classification_metrics(trial_labels[trials],votes)
            report['subjects'].append(record)
            np.savez_compressed(out/f'{s}.npz',truth=truth,predictions=prediction,trial_ids=test_ids)
    valid=[r for r in report['subjects'] if 'window_metrics' in r]
    report['evaluated_subjects']=len(valid)
    report['mean_subject_window_balanced_accuracy']=float(np.mean([r['window_metrics']['balanced_accuracy'] for r in valid]))
    report['mean_subject_trial_balanced_accuracy']=float(np.mean([r['trial_majority_metrics']['balanced_accuracy'] for r in valid]))
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='subjects'})

if __name__=='__main__':main()
