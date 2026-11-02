"""Prespecified interaction control, queued after the first prototype run."""
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
FIRST=ROOT/'diagnostics/prototype-control-20261025-v2'
OUT=ROOT/'diagnostics/prototype-both-control-20261025'
RUN=ROOT/'diagnostics/reproduction/prototype-both-control-20261025'

def main():
    if OUT.exists() or RUN.exists():raise RuntimeError('Existing experiment preserved.')
    OUT.mkdir(parents=True)
    command=[sys.executable,'-u',str(FIRST/'code/reproduce.py'),'--start','--phase-audit',
             '--direction','deap-to-seed','--adapt-classifiers','both','--seed','8',
             '--seed-channel-order','deap','--deap-recovery',str(ROOT/'data/DEAP/recovered-labels-v1'),
             '--run-dir',str(RUN)]
    plan={'command':command,'planned_at':datetime.now(timezone.utc).isoformat(),
          'hypothesis':'interaction of differentiable prototype losses and updating both classifiers',
          'baseline':'investigation-20261025-both-aligned','target_scores_do_not_select_this_run':True,
          'source_plan':str(FIRST/'plan.json'),'status':'waiting_for_first_control'}
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    for _ in range(180):
        previous=json.loads((FIRST/'plan.json').read_text())
        if 'exit_code' in previous:
            if previous['exit_code']!=0:raise RuntimeError('First control failed; do not continue.')
            break
        time.sleep(10)
    else:raise TimeoutError('First run not complete after 30 minutes.')
    plan.update(status='running',started=datetime.now(timezone.utc).isoformat())
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('START prototype-both',flush=True)
    with (OUT/'training.log').open('x') as log:
        status=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    plan.update(status='complete' if status==0 else 'failed',exit_code=status,finished=datetime.now(timezone.utc).isoformat())
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('END prototype-both',status,flush=True)
    raise SystemExit(status)

if __name__=='__main__':main()
