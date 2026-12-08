"""Frozen larger-network extension; old engine and references are read-only."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/fra-ger-larger-mlp-v1'
SUMMARY = ROOT / 'results/fra-ger-larger-mlp-v1'
OLD = ROOT / 'experiments/fra_ger_regularization_mlp_v1'
spec = importlib.util.spec_from_file_location('private_larger_mlp_engine', OLD/'run.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
base, torch = engine.base, engine.torch
np, save, digest, now = engine.np, engine.save, engine.digest, engine.now
REFERENCE = ROOT/'results/fra-ger-regularization-mlp-v1/results.json'


class LargerNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(310,128),torch.nn.ReLU(),
            torch.nn.Dropout(0.3),torch.nn.Linear(128,64),torch.nn.ReLU(),
            torch.nn.Dropout(0.3),torch.nn.Linear(64,3))

    def forward(self,x):
        return self.network(x)


def configure():
    engine.HERE,engine.OUT,engine.SUMMARY = HERE,OUT,SUMMARY
    engine.MAX_EPOCHS,engine.SmallNet = 60,LargerNet


def freeze():
    assert not (HERE/'design-lock.json').exists()
    old,splits,manifest=engine.verify()
    protocol={**old,'id':'fra-ger-larger-mlp-v1','authorization':
        'User explicitly authorized a larger network and short grid with current participant validation and controls',
        'max_epochs':60,'mlp':{**old['mlp'],'dimensions':[310,128,64,3],
                              'parameters':48259,'dropout_after_each_hidden':True},
        'budget':{'mlp_selection':192,'mlp_final':72,'total_learned':264,
                  'majority_baselines':24,'retrained_reference_models':0},
        'references':{'results':REFERENCE.relative_to(ROOT).as_posix(),'sha256':digest(REFERENCE)},
        'limitations':old['limitations']+['Architecture and maximum epochs change together',
            'Prior small network and logistic references reused without refitting']}
    save(HERE/'protocol.json',protocol);save(HERE/'splits.json',splits)
    save(HERE/'input-manifest.json',manifest)
    files=list(HERE.glob('*.py'))+[HERE/f for f in ('README.md','protocol.json','splits.json','input-manifest.json')]
    files += [ROOT/f for f in json.loads((OLD/'design-lock.json').read_text())['files']]
    files += [OLD/'design-lock.json',REFERENCE,
        ROOT/'diagnostics/fra-ger-regularization-mlp-v1/models-lock.json',
        ROOT/'diagnostics/fra-ger-regularization-mlp-v1/predictions-lock.json']
    save(HERE/'design-lock.json',{'created_at':now(),'training_started':False,
        'files':{f.relative_to(ROOT).as_posix():digest(f) for f in sorted(set(files))}})
    print('Larger-network design frozen, no training.',flush=True)


def verify():
    lock=json.loads((HERE/'design-lock.json').read_text())
    for f,h in lock['files'].items():
        assert digest(ROOT/f)==h, 'Changed frozen dependency: '+f
    p=json.loads((HERE/'protocol.json').read_text())
    assert p['environment']==engine.environment()
    _,outer,manifest=base.verify()
    assert json.loads((HERE/'input-manifest.json').read_text())==manifest
    splits=json.loads((HERE/'splits.json').read_text());engine.validate_nested(splits)
    assert splits==json.loads((OLD/'splits.json').read_text())
    assert [s['outer'] for s in splits]==outer
    assert digest(REFERENCE)==p['references']['sha256']
    return p,splits,manifest


def train(p,splits,data):
    if (OUT/'models-lock.json').exists():
        engine.artifact_lock('models-lock.json');return
    records,finals,selections=[],[],[]
    for item in splits:
        k=item['outer']['fold']
        pools=[base.training_pools(data,f) for f in item['inner']]
        vals=[base.test_rows(data,f) for f in item['inner']]
        outer=base.training_pools(data,item['outer'])
        for condition in base.CONDITIONS:
            runs=[]
            for ci,candidate in enumerate(engine.DECAYS):
                for j in range(2):
                    for seed in engine.INNER_SEEDS:
                        job={'stage':'selection','outer':k,'condition':condition,'family':'mlp',
                             'candidate':candidate,'inner':j,'seed':seed}
                        path=OUT/'selection'/f'outer{k}'/condition/'mlp'/f'c{ci}-inner{j}-seed{seed}'
                        r=engine.fit(path,job,data,pools[j][condition],vals[j],p,60)
                        runs.append(r);records.append(r)
            chosen={'outer':k,'condition':condition,**engine.choose(runs,'mlp')}
            path=OUT/'selections'/f'outer{k}'/condition/'mlp.json'
            if path.exists():assert json.loads(path.read_text())==chosen
            else:save(path,chosen)
            selections.append(chosen)
            for seed in engine.FINAL_SEEDS:
                job={'stage':'final','outer':k,'condition':condition,'family':'mlp',
                     'candidate':chosen['candidate'],'inner':None,'seed':seed}
                path=OUT/'fits'/f'outer{k}'/condition/'mlp'/f'seed{seed}'
                r=engine.fit(path,job,data,outer[condition],None,p,chosen['epoch'])
                finals.append(r);records.append(r)
            print(f'{now()} COMPLETE {k}:{condition}; {len(records)}/264 fits',flush=True)
    assert len(records)==264 and len(finals)==72 and len(selections)==24
    files=[OUT/r['path']/f for r in records for f in [*r['files'],'done.json']]
    files+=list((OUT/'selections').rglob('*.json'))
    save(OUT/'models-lock.json',{'design_sha256':digest(HERE/'design-lock.json'),
        'frozen_at':now(),'models':[{'path':r['path'],'job':r['job']} for r in finals],
        'completed_fits':264,'selections':selections,
        'files':{f.relative_to(OUT).as_posix():digest(f) for f in files}})
    print('All 72 final models frozen before external predictions.',flush=True)


def score(p,splits,data):
    models=engine.artifact_lock('models-lock.json');plock=engine.artifact_lock('predictions-lock.json')
    assert plock['models_lock_sha256']==digest(OUT/'models-lock.json')
    assert not SUMMARY.exists() and not (OUT/'results.json').exists()
    previous=json.loads(REFERENCE.read_text())
    people=[{**r,'family':'small_mlp' if r['family']=='mlp' else r['family']} for r in previous['participants']]
    for condition in base.CONDITIONS:
        for seed in engine.FINAL_SEEDS:
            pred=np.full(len(data['y']),-1,dtype=np.int64);coverage=np.zeros(len(pred),dtype=np.int8)
            for item in splits:
                k=item['outer']['fold']
                with np.load(OUT/'predictions'/f'outer{k}'/condition/f'mlp-seed{seed}.npz',allow_pickle=False) as z:
                    rows=z['rows'];assert np.array_equal(rows,base.test_rows(data,item['outer']))
                    pred[rows]=z['probabilities'].argmax(1);coverage[rows]+=1
                    if seed==8:
                        old=ROOT/'diagnostics/fra-ger-regularization-mlp-v1/predictions'/f'outer{k}'/condition/'logistic-seed8.npz'
                        with np.load(old,allow_pickle=False) as prior:assert np.array_equal(z['majority'],prior['majority'])
            assert np.all(coverage==1)
            for d in base.DATASETS:
                for person in range(1,9):
                    rows=np.flatnonzero((data['dataset']==d)&(data['person']==person))
                    people.append({'condition':condition,'family':'larger_mlp','seed':seed,'dataset':d,
                        'person':person,**base.metrics(data['y'][rows],pred[rows])})
    means,summaries=[],[]
    for c in base.CONDITIONS:
        for family in ('logistic','small_mlp','larger_mlp','majority'):
            for d in base.DATASETS:
                rs=[r for r in people if (r['condition'],r['family'],r['dataset'])==(c,family,d)]
                local=[]
                for i in range(1,9):
                    group=[r for r in rs if r['person']==i]
                    row={'condition':c,'family':family,'dataset':d,'person':i,
                         **{m:float(np.mean([r[m] for r in group])) for m in ('balanced_accuracy','accuracy','macro_f1')}}
                    means.append(row);local.append(row)
                seeds={str(s):float(np.mean([r['balanced_accuracy'] for r in rs if r['seed']==s])) for s in sorted({r['seed'] for r in rs})}
                summaries.append({'condition':c,'family':family,'dataset':d,'eligible_people':8,
                    'mean_person_BA':float(np.mean([r['balanced_accuracy'] for r in local])),
                    'SD_between_people':float(np.std([r['balanced_accuracy'] for r in local],ddof=1)),
                    'seed_means':seeds,'seed_SD':float(np.std(list(seeds.values()),ddof=1)) if len(seeds)>1 else None,
                    'mean_person_accuracy':float(np.mean([r['accuracy'] for r in local])),
                    'mean_person_macro_f1':float(np.mean([r['macro_f1'] for r in local]))})
    lookup={(r['condition'],r['family'],r['dataset'],r['person']):r['balanced_accuracy'] for r in means}
    contrasts=[]
    def contrast(a,b,details):
        diffs={str(i):lookup[(*a,i)]-lookup[(*b,i)] for i in range(1,9)}
        value,interval=engine.bootstrap(list(diffs.values()))
        contrasts.append({**details,'difference':value,'descriptive_interval':interval,
                          'person_differences':diffs,'improved':sum(v>1e-6 for v in diffs.values()),
                          'worsened':sum(v < -1e-6 for v in diffs.values())})
    for d in base.DATASETS:
        for regime in ('full','equal'):
            for single in ('fra','ger'):
                contrast((f'mixed_{regime}','larger_mlp',d),(f'{single}_{regime}','larger_mlp',d),
                    {'kind':'mixing','family':'larger_mlp','dataset':d,'regime':regime,
                     'contrast':f'mixed_{regime} minus {single}_{regime}','primary':single.upper()==d})
        for c in base.CONDITIONS:
            for reference in ('small_mlp','logistic'):
                contrast((c,'larger_mlp',d),(c,reference,d),{'kind':'model','dataset':d,'condition':c,
                         'contrast':'larger_mlp minus '+reference})
    records=[json.loads(f.read_text()) for directory in ('selection','fits') for f in (OUT/directory).rglob('done.json')]
    assert len(records)==264 and len(people)==768 and len(means)==384
    result={'protocol':p['id'],'scored_at':now(),'predictions_lock_sha256':digest(OUT/'predictions-lock.json'),
        'prior_results_sha256':digest(REFERENCE),'summaries':summaries,'participants':people,
        'participant_seed_means':means,'contrasts':contrasts,'selected':models['selections'],
        'completed_fits':264,'fit_seconds_sum':sum(r['seconds'] for r in records),'limitations':p['limitations']}
    save(OUT/'results.json',result);SUMMARY.mkdir();save(SUMMARY/'results.json',result)
    for name,rows in [('metric-summary',summaries),('participant-metrics',people),
                      ('participant-seed-means',means),('contrasts',contrasts),('selected-configurations',models['selections'])]:
        fields=sorted({k for r in rows for k,v in r.items() if not isinstance(v,(dict,list))})
        with (SUMMARY/(name+'.csv')).open('w',newline='') as f:
            w=engine.csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print('Complete fixed grid scored.',flush=True)


def main():
    parser=engine.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['freeze','preflight','train','predict','score'],default='preflight')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        engine.fcntl.flock(lock,engine.fcntl.LOCK_EX|engine.fcntl.LOCK_NB)
        if args.stage=='freeze':freeze();return
        p,splits,manifest=verify();configure()
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        data=base.load_data(manifest)
        with engine.threadpool_limits(limits=4):
            {'preflight':engine.preflight,'train':train,'predict':engine.predict,'score':score}[args.stage](p,splits,data)


if __name__=='__main__':main()
