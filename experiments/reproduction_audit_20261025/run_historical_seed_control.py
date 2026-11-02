"""Historical 2024 SEED negative/neutral control; NOT positive/negative UDA."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/historical-seed-control-20261025'
RUN=ROOT/'diagnostics/reproduction/historical-seed-control-20261025'

def replace_once(path,old,new):
    text=path.read_text();assert text.count(old)==1,(path,old,text.count(old))
    path.write_text(text.replace(old,new))

def main():
    if OUT.exists() or RUN.exists():raise RuntimeError('Existing experiment preserved.')
    OUT.mkdir(parents=True);code=OUT/'code';code.mkdir()
    for p in ROOT.glob('*.py'):(code/p.name).write_bytes(p.read_bytes())
    (code/'requirements.txt').write_bytes((ROOT/'requirements.txt').read_bytes())
    (code/'data').symlink_to(ROOT/'data',target_is_directory=True)
    replace_once(code/'reproduce.py','verify_recovery(args.deap_recovery, ROOT)',
                 'verify_recovery(args.deap_recovery, Path('+repr(str(ROOT))+'))')
    replace_once(code/'reproduce.py','np.isin(labels, (0, 2)).sum()','np.isin(labels, (0, 1)).sum()')
    replace_once(code/'reproduce.py',"'scope': 'published_implementation_reproduction_attempt_with_documented_differences'",
                 "'scope': 'historical_2024_SEED_negative_neutral_NOT_negative_positive'")
    replace_once(code/'reproduce.py',"'SEED: artigo informa 99630; arquivos locais têm 102600. Rótulos do participante 1 coincidem com o artefato publicado.'",
                 "'SEED historical 2024 control: NEGATIVE and NEUTRAL, 99630 windows. This is NOT the positive/negative task described in the paper.'")
    replace_once(code/'load_data.py','condition2 = labels_all_trials_SEED == 2','condition2 = labels_all_trials_SEED == 1')
    replace_once(code/'load_data.py','labels_all_trials_SEED=(labels_all_trials_SEED == 2).astype(np.int64)',
                 'labels_all_trials_SEED=(labels_all_trials_SEED == 1).astype(np.int64)')
    for old,new in [('# Keep negative (0) and positive (2), excluding neutral (1).','# HISTORICAL CONTROL: keep negative (0) and NEUTRAL (1); exclude positive (2).'),
                    ('# Match DEAP and the two-class model: negative=0, positive=1.','# HISTORICAL CONTROL: negative=0, neutral=1; this differs from DEAP valence semantics.')]:
        replace_once(code/'load_data.py',old,new)
    replace_once(code/'transfer_evaluation.py','keep = labels != 1','keep = labels != 2')
    replace_once(code/'transfer_evaluation.py','(labels[keep] == 2).astype(np.int64)','(labels[keep] == 1).astype(np.int64)')
    replace_once(code/'main.py',"    results['protocol'] = 'transductive_all_target_subjects'",
        "    results['protocol'] = 'historical_2024_SEED_negative_neutral_transductive'\n    results['seed_class_names'] = ['negative', 'neutral']\n    results['not_the_paper_stated_positive_negative_task'] = True")
    runtime=code/'reproduction_runtime.py'
    marker="        (self.directory / 'config.json').write_text(json.dumps(self.config, indent=2) + '\\n')"
    cache=ROOT/'diagnostics/reproduction/deap-to-seed-original-seed8-deap-recovered-v1/filtered-seed-signals'
    replace_once(runtime,marker,marker+'\n        cached = self.directory / "filtered-seed-signals"\n        if not cached.exists():\n            cached.symlink_to('+repr(str(cache))+', target_is_directory=True)')
    # Verify actual loaded features/labels and evaluation mask on all participants.
    verification='''import json,numpy as np
from load_data import Load_Data
from transfer_evaluation import binary_target_labels
from pathlib import Path
x,_,y=Load_Data().load_P_SEED([str(i) for i in range(1,16)])
assert len(y)==99630 and np.isin(y,[0,1]).all()
counts=np.bincount(y.ravel(),minlength=2).tolist()
assert counts==[50175,49455],counts
offset=0
for s in range(1,16):
 p=Path(__file__).parent/'data/SEED/preprocessed'
 raw=np.load(p/f'labels_sub_{s}.npy')
 keep,labels=binary_target_labels('SEED',raw)
 assert np.array_equal(y[offset:offset+len(labels)].ravel(),labels)
 assert np.array_equal(x[offset:offset+len(labels)],np.load(p/f'PSD_sub_{s}.npy')[keep])
 offset+=len(labels)
print(json.dumps({'windows':len(y),'class_names':['negative','neutral'],'counts':counts,'train_eval_row_alignment_verified':True}))
'''
    (code/'verify_historical_selection.py').write_text(verification)
    check=subprocess.run([sys.executable,str(code/'verify_historical_selection.py')],cwd=ROOT,capture_output=True,text=True)
    (OUT/'selection-verification.log').write_text(check.stdout+check.stderr)
    if check.returncode:raise RuntimeError('Historical selection failed verification.')
    command=[sys.executable,'-u',str(code/'reproduce.py'),'--start','--phase-audit',
             '--direction','deap-to-seed','--adapt-classifiers','original','--seed','8',
             '--deap-recovery',str(ROOT/'data/DEAP/recovered-labels-v1'),'--run-dir',str(RUN)]
    plan={'command':command,'planned_at':datetime.now(timezone.utc).isoformat(),
          'hypothesis':'2024 code used negative/neutral, matching paper count and proportions',
          'not_positive_negative_reproduction':True,'class_names':['negative','neutral'],
          'historical_loader_commit':'5700127a57ae7e6dfacb184707930db65aca186b',
          'later_change_commit':'9aac38448104cb520902433641b8afdf7fb58488',
          'counts':[50175,49455],'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code.glob('*.py')},
          'status':'waiting_for_prototype_control'}
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    for _ in range(180):
        previous=json.loads((ROOT/'diagnostics/prototype-control-20261025-v2/plan.json').read_text())
        if 'exit_code' in previous:
            assert previous['exit_code']==0
            break
        time.sleep(10)
    else:raise TimeoutError('Prior control did not finish.')
    plan.update(status='running',started=datetime.now(timezone.utc).isoformat())
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('START historical negative-neutral control',flush=True)
    with (OUT/'training.log').open('x') as log:
        status=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    plan.update(status='complete' if status==0 else 'failed',exit_code=status,finished=datetime.now(timezone.utc).isoformat())
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('END historical control',status,flush=True)
    raise SystemExit(status)

if __name__=='__main__':main()
