"""Isolate the minibatch-prototype hypothesis in a frozen source snapshot."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'diagnostics/prototype-control-20261025-v2'
RUN=ROOT/'diagnostics/reproduction/prototype-control-20261025-v2'

def main():
    if OUT.exists() or RUN.exists():
        raise RuntimeError('Existing experiment preserved; choose another experiment identifier.')
    OUT.mkdir(parents=True)
    code=OUT/'code'; code.mkdir()
    for path in ROOT.glob('*.py'):
        (code/path.name).write_bytes(path.read_bytes())
    (code/'requirements.txt').write_bytes((ROOT/'requirements.txt').read_bytes())
    (code/'data').symlink_to(ROOT/'data',target_is_directory=True)
    # Verify originals against their real repository root, not the code snapshot.
    launcher=(code/'reproduce.py').read_text()
    assert launcher.count('verify_recovery(args.deap_recovery, ROOT)')==1
    (code/'reproduce.py').write_text(launcher.replace('verify_recovery(args.deap_recovery, ROOT)',
        'verify_recovery(args.deap_recovery, Path('+repr(str(ROOT))+'))'))
    (code/'prototype_losses.py').write_bytes((Path(__file__).parent/'prototype_losses.py').read_bytes())
    original=(code/'main.py').read_text()
    marker='                loss = loss_Cls + loss_intra_f_t + loss_inter_f_t +  loss_intra_f_s + loss_inter_f_s + loss_cd_f + loss_cmd_f'
    assert original.count(marker)==1
    replacement=('                loss_inter_f_s, loss_inter_f_t, loss_cd_f = prototype_losses(\n'
                 '                    feat_s, label_batch_s, confident_feat_t, confident_pred_class_t)\n'+marker)
    modified=original.replace('from adaptation_check import AdaptationCheck, target_batches',
        'from adaptation_check import AdaptationCheck, target_batches\nfrom prototype_losses import prototype_losses').replace(marker,replacement)
    (code/'main.py').write_text(modified)
    runtime=(code/'reproduction_runtime.py').read_text()
    assert "SOURCE_FILES = ('main.py'" in runtime
    (code/'reproduction_runtime.py').write_text(runtime.replace("SOURCE_FILES = ('main.py'","SOURCE_FILES = ('prototype_losses.py', 'main.py'"))
    # Reuse the immutable filtered cache only after the run has passed preflight.
    original_init='        (self.directory / \'config.json\').write_text(json.dumps(self.config, indent=2) + \'\\n\')'
    runtime=(code/'reproduction_runtime.py').read_text()
    assert runtime.count(original_init)==1
    cache=ROOT/'diagnostics/reproduction/deap-to-seed-original-seed8-deap-recovered-v1/filtered-seed-signals'
    runtime=runtime.replace(original_init,original_init+'\n        cached = self.directory / "filtered-seed-signals"\n        if not cached.exists():\n            cached.symlink_to('+repr(str(cache))+', target_is_directory=True)')
    (code/'reproduction_runtime.py').write_text(runtime)
    plan=dict(hypothesis='Differentiable minibatch prototypes for the three detached adaptation terms',
        interpretation_not_literal_reproduction=True,source_training_unchanged=True,
        classifier_updates='original',channels='deap',seed=8,
        unchanged='source and target features, labels, optimizer, epochs, confidence filters, compacting and combined-center losses',
        no_target_labels_for_selection=True,baseline='audit-deap-to-seed-reference-aligned-seed8',
        gradients='current minibatch mean, no fictitious absent-class centers, only shared classes aligned',
        source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code.glob('*.py')},
        started=datetime.now(timezone.utc).isoformat())
    command=[sys.executable,'-u',str(code/'reproduce.py'),'--start','--phase-audit',
             '--direction','deap-to-seed','--adapt-classifiers','original','--seed','8',
             '--seed-channel-order','deap','--deap-recovery',str(ROOT/'data/DEAP/recovered-labels-v1'),
             '--run-dir',str(RUN)]
    plan['command']=command
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('START prototype-control',flush=True)
    with (OUT/'training.log').open('x') as log:
        status=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    plan.update(exit_code=status,finished=datetime.now(timezone.utc).isoformat())
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('END prototype-control',status,flush=True)
    raise SystemExit(status)

if __name__=='__main__': main()
