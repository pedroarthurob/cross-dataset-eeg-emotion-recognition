"""Fixed source-only linear comparator on the same participant holdout splits."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_diagnostics import load_features
from transfer_evaluation import classification_metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir',default='diagnostics/audit-20261018')
    args=parser.parse_args();directory=Path(args.audit_dir)
    report={}
    with threadpool_limits(limits=2):
        for dataset,run in (('SEED','holdout-seed'),('DEAP','holdout-deap-reference')):
            config=json.loads((directory/run/'config.json').read_text())
            x,y,groups=load_features(dataset,label_directory=directory/'reference-labels'/'DEAP')
            test=np.isin(groups,config['held_out_subjects'])
            train_x,train_y=x[~test],y[~test]
            order=np.random.RandomState(8).permutation(len(train_x))
            limit=len(train_x)//64*64;train_x,train_y=train_x[order[:limit]],train_y[order[:limit]]
            models={'majority':DummyClassifier(strategy='most_frequent'),
                    'logistic':make_pipeline(StandardScaler(),LogisticRegression(
                        C=1.,class_weight='balanced',solver='lbfgs',max_iter=1000,random_state=8))}
            result={'held_out_subjects':config['held_out_subjects'],'train_windows':len(train_x),
                    'test_windows':int(test.sum()),'target_dataset_used':False,
                    'standardization_fitted_on_training_only':True,
                    'logistic_configuration':{'C':1.,'class_weight':'balanced','solver':'lbfgs',
                                              'max_iter':1000,'random_state':8},
                    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
            for name,model in models.items():
                start=time.monotonic();model.fit(train_x,train_y)
                result[name]=classification_metrics(y[test],model.predict(x[test]))
                result[name]['training_seconds']=time.monotonic()-start
                if name=='logistic':
                    result[name]['iterations']=model[-1].n_iter_.tolist()
                    result[name]['converged']=bool(model[-1].n_iter_.max()<1000)
                joblib.dump(model,directory/f'{dataset.lower()}-{name}.joblib')
                print('linear_baseline',dataset,name,result[name]['balanced_accuracy'],flush=True)
            report[dataset]=result
            (directory/'linear-baselines.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
