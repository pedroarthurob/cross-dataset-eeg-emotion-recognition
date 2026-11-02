"""PSD versus DE on prespecified DEAP participant holdouts; no SEED data."""
import json
import argparse
from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from transfer_evaluation import normalize_features, classification_metrics

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-de',action='store_true',help='Additional source-only check: DE without per-window min/max.')
    args=parser.parse_args()
    out=ROOT/('diagnostics/prototype-control-20261025-v2/source-representation-raw-de' if args.raw_de else 'diagnostics/prototype-control-20261025-v2/source-representation')
    out.mkdir(parents=True,exist_ok=False)
    subjects=[f'{i:02d}' for i in range(1,33)]
    y=np.concatenate([(np.load(ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{s}.npy').ravel()>4.5).astype(int) for s in subjects])
    groups=np.repeat(subjects,2320)
    features={name:np.concatenate([normalize_features(np.load(ROOT/f'data/DEAP/preprocessed/{name}_sub_{s}.npy')) for s in subjects]) for name in ['PSD','DE']}
    if args.raw_de:
        features['DE_without_window_minmax']=np.concatenate([np.load(ROOT/f'data/DEAP/preprocessed/DE_sub_{s}.npy') for s in subjects])
    report={'target_dataset_used':False,'splits_fixed_before_scoring':[8,18,28],
            'purpose':'source-only representation diagnostic, not article reproduction',
            'configuration':{'C':1,'class_weight':'balanced','max_iter':1000,'scaler':'fit training only'},'splits':[]}
    with threadpool_limits(limits=1):
        for seed in [8,18,28]:
            held=np.random.RandomState(seed).permutation(subjects)[:6]
            test=np.isin(groups,held)
            indices=np.flatnonzero(~test)
            indices=indices[np.random.RandomState(8).permutation(len(indices))]
            indices=indices[:len(indices)//64*64]
            split={'split_seed':seed,'held_out_subjects':held.tolist(),'models':{}}
            for name,x in features.items():
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=1000,random_state=8))
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning)
                    model.fit(x[indices],y[indices])
                pred=model.predict(x[test]); truth=y[test]; people=groups[test]
                scores=classification_metrics(truth,pred)
                scores['by_subject']={s:classification_metrics(truth[people==s],pred[people==s]) for s in held}
                scores['mean_subject_balanced_accuracy']=float(np.mean([v['balanced_accuracy'] for v in scores['by_subject'].values()]))
                scores['iterations']=model[-1].n_iter_.tolist()
                split['models'][name]=scores
                np.savez_compressed(out/f'{seed}-{name}.npz',truth=truth,predictions=pred,groups=people)
                print(seed,name,'pooled BA',scores['balanced_accuracy'],'person mean BA',scores['mean_subject_balanced_accuracy'],flush=True)
            report['splits'].append(split)
            (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
