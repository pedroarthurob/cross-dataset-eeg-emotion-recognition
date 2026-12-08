"""Supervised mixed training, small MLP with/without CORAL; frozen group splits."""
import importlib.util
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/fra-ger-deep-coral-v1'
SUMMARY=ROOT/'results/fra-ger-deep-coral-v1'
OLD=ROOT/'experiments/fra_ger_regularization_mlp_v1'
REFERENCE=ROOT/'results/fra-ger-regularization-mlp-v1/results.json'
spec=importlib.util.spec_from_file_location('private_coral_engine',OLD/'run.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
base,torch,np=engine.base,engine.torch,engine.np
save,digest,now=engine.save,engine.digest,engine.now
CONDITIONS=('mixed_full','mixed_equal')
ARMS=('baseline','deep_coral')
LAMBDAS=(0.1,1.0,10.0)
MAX_EPOCHS=30


def configure():
    engine.HERE,engine.OUT,engine.SUMMARY=HERE,OUT,SUMMARY


def coral_loss(a,b):
    if min(len(a),len(b))<2:raise ValueError('Two samples per domain required')
    a=a-a.mean(0,keepdim=True);b=b-b.mean(0,keepdim=True)
    ca=a.T@a/(len(a)-1);cb=b.T@b/(len(b)-1)
    return (ca-cb).square().sum()/(4*a.shape[1]**2)


def forward_hidden(net,x):
    hidden=net.network[1](net.network[0](x))
    logits=net.network[3](net.network[2](hidden))
    return logits,hidden


def candidates(arm):
    return [(wd,lam) for wd in engine.DECAYS for lam in ([0.0] if arm=='baseline' else LAMBDAS)]


def freeze():
    assert not (HERE/'design-lock.json').exists()
    old,splits,manifest=engine.verify()
    p={**old,'id':'fra-ger-deep-coral-v1','authorization':'User requested small net with and without Deep CORAL, participant validation, existing controls',
       'conditions':list(CONDITIONS),'arms':list(ARMS),'coral_lambdas':list(LAMBDAS),
       'coral':{'layer':'64 hidden activations after ReLU before dropout','covariance_ddof':1,
                'loss':'squared Frobenius covariance difference divided by 4*d*d',
                'labels':'classification uses labeled FRA and GER training people only',
                'incomplete_domain_batch':'classification only; counted',
                'reference':'https://arxiv.org/html/1607.01719v1 sections 3.1 and 3.2'},
       'budget':{'selection':256,'final':48,'total_learned':304},
       'references':{'results':REFERENCE.relative_to(ROOT).as_posix(),'sha256':digest(REFERENCE)},
       'limitations':old['limitations']+['CORAL arm searches 6 configurations versus 2 for baseline',
          'Supervised mixture with covariance regularization; not unsupervised target adaptation',
          'Alignment may remove emotion information or change hidden feature scale']}
    save(HERE/'protocol.json',p);save(HERE/'splits.json',splits);save(HERE/'input-manifest.json',manifest)
    files=list(HERE.glob('*.py'))+[HERE/f for f in ('README.md','protocol.json','splits.json','input-manifest.json')]
    files += [ROOT/f for f in json.loads((OLD/'design-lock.json').read_text())['files']]
    files += [OLD/'design-lock.json',REFERENCE,ROOT/'diagnostics/fra-ger-regularization-mlp-v1/models-lock.json']
    save(HERE/'design-lock.json',{'created_at':now(),'training_started':False,
        'files':{f.relative_to(ROOT).as_posix():digest(f) for f in sorted(set(files))}})
    print('CORAL experiment frozen before training.',flush=True)


def verify():
    for f,h in json.loads((HERE/'design-lock.json').read_text())['files'].items():
        assert digest(ROOT/f)==h,'Changed frozen dependency: '+f
    p=json.loads((HERE/'protocol.json').read_text());assert p['environment']==engine.environment()
    _,outer,manifest=base.verify()
    assert json.loads((HERE/'input-manifest.json').read_text())==manifest
    splits=json.loads((HERE/'splits.json').read_text());engine.validate_nested(splits)
    assert splits==json.loads((OLD/'splits.json').read_text())
    assert [s['outer'] for s in splits]==outer and digest(REFERENCE)==p['references']['sha256']
    return p,splits,manifest


def fit(folder,job,data,rows,validation,p,epochs):
    if (folder/'done.json').exists():
        r=json.loads((folder/'done.json').read_text())
        assert r['job']==job and r['design_sha256']==digest(HERE/'design-lock.json')
        for f,h in r['files'].items():assert digest(folder/f)==h
        return r
    if folder.exists():raise FileExistsError('Incomplete fit preserved: '+str(folder))
    folder.mkdir(parents=True);start=time.monotonic()
    print(f'{now()} {job["stage"]} outer={job["outer"]} {job["condition"]} {job["arm"]} wd={job["candidate"]} lambda={job["coral_weight"]} inner={job["inner"]} seed={job["seed"]} n={len(rows)} epochs={epochs}',flush=True)
    scaler=engine.StandardScaler();x=scaler.fit_transform(data['x'][rows]);y=data['y'][rows]
    xv=scaler.transform(data['x'][validation]) if validation is not None else None
    weights_dict=base.class_weights(y);engine.seed_everything(job['seed'])
    tx=torch.as_tensor(x,dtype=torch.float32,device='cuda');ty=torch.as_tensor(y,dtype=torch.long,device='cuda')
    domain=torch.as_tensor(data['dataset'][rows]=='GER',dtype=torch.bool,device='cuda')
    tv=torch.as_tensor(xv,dtype=torch.float32,device='cuda') if xv is not None else None
    yv=torch.as_tensor(data['y'][validation],dtype=torch.long,device='cuda') if validation is not None else None
    weights=torch.tensor([weights_dict[i] for i in range(3)],dtype=torch.float32,device='cuda')
    net=engine.SmallNet().cuda();opt=torch.optim.Adam(net.parameters(),lr=0.001,weight_decay=job['candidate'])
    torch.cuda.reset_peak_memory_stats();history=[];lam=job['coral_weight']
    for epoch in range(1,epochs+1):
        net.train();order=torch.randperm(len(tx),device='cuda')
        ce_sum,denominator,coral_sum,objective_sum,batches,skipped=0.,0.,0.,0.,0,0
        for batch in order.split(512):
            logits,hidden=forward_hidden(net,tx[batch]);ce=torch.nn.functional.cross_entropy(logits,ty[batch],weight=weights)
            align=torch.zeros((),device='cuda');mask=domain[batch]
            if lam:
                if int(mask.sum())>=2 and int((~mask).sum())>=2:align=coral_loss(hidden[~mask],hidden[mask])
                else:skipped+=1
            loss=ce+lam*align
            if not torch.isfinite(loss):raise ValueError('Non-finite objective')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            denom=float(weights[ty[batch]].sum().item());ce_sum+=float(ce.item())*denom;denominator+=denom
            coral_sum+=float(align.item());objective_sum+=float(loss.item());batches+=1
        entry={'epoch':epoch,'train_minibatch_weighted_loss':ce_sum/denominator,
            'mean_minibatch_coral_loss':coral_sum/batches,'mean_minibatch_objective':objective_sum/batches,
            'mean_minibatch_classification_loss':(objective_sum-lam*coral_sum)/batches,
            'skipped_alignment_batches':skipped,'batches':batches,
            'train':engine.tensor_scores(net,tx,ty,weights,data,rows)}
        if validation is not None:entry['validation']=engine.tensor_scores(net,tv,yv,weights,data,validation)
        history.append(entry)
    assert all(torch.isfinite(v).all() for v in net.state_dict().values())
    counts=np.bincount(y,minlength=3);majority=int(counts.argmax())
    payload={'family':'mlp','state_dict':{k:v.detach().cpu() for k,v in net.state_dict().items()},
             'scaler':scaler,'epochs':epochs,'majority':majority}
    engine.joblib.dump(payload,folder/'model.joblib');np.save(folder/'training-rows.npy',rows,allow_pickle=False)
    files=['model.joblib','training-rows.npy']
    if validation is not None:
        np.save(folder/'validation-rows.npy',validation,allow_pickle=False);files.append('validation-rows.npy')
    r={'status':'complete','job':job,'candidate':job['candidate'],'coral_weight':lam,'family':'mlp',
       'path':folder.relative_to(OUT).as_posix(),'design_sha256':digest(HERE/'design-lock.json'),
       'n_training':len(rows),'class_counts':counts.tolist(),'class_weights':weights_dict,'history':history,
       'iterations':[epochs],'majority':majority,'seconds':time.monotonic()-start,'finished_at':now(),
       'peak_gpu_bytes':int(torch.cuda.max_memory_allocated()),'files':{f:digest(folder/f) for f in files}}
    save(folder/'done.json',r);return r


def choose(records,arm):
    best=None
    for wd,lam in candidates(arm):
        runs=[r for r in records if r['candidate']==wd and r['coral_weight']==lam]
        assert len(runs)==4 and all(r['status']=='complete' for r in runs)
        curve=np.mean([[h['validation']['selection_score'] for h in r['history']] for r in runs],axis=0)
        for epoch,value in enumerate(curve,1):
            if best is None or value>best['validation_score']+1e-6:
                best={'candidate':wd,'coral_weight':lam,'epoch':epoch,'validation_score':float(value),
                      'validation_fits':[r['path'] for r in runs]}
    return best


def train(p,splits,data):
    if (OUT/'models-lock.json').exists():engine.artifact_lock('models-lock.json');return
    records,finals,selections=[],[],[]
    for item in splits:
        k=item['outer']['fold'];pools=[base.training_pools(data,f) for f in item['inner']]
        vals=[base.test_rows(data,f) for f in item['inner']];outer=base.training_pools(data,item['outer'])
        for condition in CONDITIONS:
            for arm in ARMS:
                runs=[]
                for ci,(wd,lam) in enumerate(candidates(arm)):
                    for j in range(2):
                        for seed in engine.INNER_SEEDS:
                            job={'stage':'selection','outer':k,'condition':condition,'family':'mlp','arm':arm,
                                 'candidate':wd,'coral_weight':lam,'inner':j,'seed':seed}
                            path=OUT/'selection'/f'outer{k}'/condition/arm/f'c{ci}-inner{j}-seed{seed}'
                            rec=fit(path,job,data,pools[j][condition],vals[j],p,MAX_EPOCHS);runs.append(rec);records.append(rec)
                selected={'outer':k,'condition':condition,'arm':arm,**choose(runs,arm)}
                path=OUT/'selections'/f'outer{k}'/condition/(arm+'.json')
                if path.exists():assert json.loads(path.read_text())==selected
                else:save(path,selected)
                selections.append(selected)
                for seed in engine.FINAL_SEEDS:
                    job={'stage':'final','outer':k,'condition':condition,'family':'mlp','arm':arm,
                         'candidate':selected['candidate'],'coral_weight':selected['coral_weight'],'inner':None,'seed':seed}
                    path=OUT/'fits'/f'outer{k}'/condition/arm/f'seed{seed}'
                    rec=fit(path,job,data,outer[condition],None,p,selected['epoch']);finals.append(rec);records.append(rec)
                print(f'{now()} COMPLETE {k}:{condition}:{arm}; {len(records)}/304 fits',flush=True)
    assert len(records)==304 and len(finals)==48 and len(selections)==16
    files=[OUT/r['path']/f for r in records for f in [*r['files'],'done.json']]+list((OUT/'selections').rglob('*.json'))
    save(OUT/'models-lock.json',{'design_sha256':digest(HERE/'design-lock.json'),'frozen_at':now(),
        'models':[{'path':r['path'],'job':r['job']} for r in finals],'completed_fits':304,'selections':selections,
        'files':{f.relative_to(OUT).as_posix():digest(f) for f in files}})
    print('All 48 final models frozen before external predictions.',flush=True)


def predict(p,splits,data):
    models=engine.artifact_lock('models-lock.json')
    if (OUT/'predictions-lock.json').exists():engine.artifact_lock('predictions-lock.json');return
    files=[]
    for m in models['models']:
        job=m['job'];rows=base.test_rows(data,splits[job['outer']]['outer'])
        saved=engine.joblib.load(OUT/m['path']/'model.joblib')
        x=saved['scaler'].transform(data['x'][rows]);net=engine.SmallNet().cuda();net.load_state_dict(saved['state_dict'])
        with torch.no_grad():probs=engine.net_logits(net,torch.as_tensor(x,dtype=torch.float32,device='cuda')).softmax(1).cpu().numpy()
        assert np.isfinite(probs).all()
        target=OUT/'predictions'/f'outer{job["outer"]}'/job['condition']/f'{job["arm"]}-seed{job["seed"]}.npz'
        if target.exists():raise FileExistsError(target)
        target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,rows=rows,probabilities=probs,majority=np.full(len(rows),saved['majority'],dtype=np.int8));files.append(target)
    save(OUT/'predictions-lock.json',{'design_sha256':digest(HERE/'design-lock.json'),
        'models_lock_sha256':digest(OUT/'models-lock.json'),'frozen_at':now(),'scores_computed':False,
        'files':{f.relative_to(OUT).as_posix():digest(f) for f in files}})
    print('All 48 prediction files frozen before scoring.',flush=True)


def score(p,splits,data):
    models=engine.artifact_lock('models-lock.json');plock=engine.artifact_lock('predictions-lock.json')
    assert plock['models_lock_sha256']==digest(OUT/'models-lock.json')
    assert not SUMMARY.exists() and not (OUT/'results.json').exists()
    previous=json.loads(REFERENCE.read_text())
    people=[{**r,'family':'previous_small_mlp' if r['family']=='mlp' else r['family']} for r in previous['participants']]
    for condition in CONDITIONS:
        for arm in ARMS:
            for seed in engine.FINAL_SEEDS:
                pred=np.full(len(data['y']),-1,dtype=np.int64);coverage=np.zeros(len(pred),dtype=np.int8)
                for item in splits:
                    k=item['outer']['fold']
                    with np.load(OUT/'predictions'/f'outer{k}'/condition/f'{arm}-seed{seed}.npz',allow_pickle=False) as z:
                        rows=z['rows'];assert np.array_equal(rows,base.test_rows(data,item['outer']))
                        pred[rows]=z['probabilities'].argmax(1);coverage[rows]+=1
                assert np.all(coverage==1)
                for d in base.DATASETS:
                    for person in range(1,9):
                        rows=np.flatnonzero((data['dataset']==d)&(data['person']==person))
                        people.append({'condition':condition,'family':arm,'seed':seed,'dataset':d,'person':person,
                                       **base.metrics(data['y'][rows],pred[rows])})
    means,summaries=[],[]
    for c,family,d in sorted({(r['condition'],r['family'],r['dataset']) for r in people}):
        rs=[r for r in people if (r['condition'],r['family'],r['dataset'])==(c,family,d)];local=[]
        for person in range(1,9):
            group=[r for r in rs if r['person']==person]
            row={'condition':c,'family':family,'dataset':d,'person':person,
                 **{m:float(np.mean([r[m] for r in group])) for m in ('balanced_accuracy','accuracy','macro_f1')}}
            local.append(row);means.append(row)
        seeds={str(s):float(np.mean([r['balanced_accuracy'] for r in rs if r['seed']==s])) for s in sorted({r['seed'] for r in rs})}
        summaries.append({'condition':c,'family':family,'dataset':d,'mean_person_BA':float(np.mean([r['balanced_accuracy'] for r in local])),
            'eligible_people':8,'seed_means':seeds,'seed_SD':float(np.std(list(seeds.values()),ddof=1)) if len(seeds)>1 else None,
            'SD_between_people':float(np.std([r['balanced_accuracy'] for r in local],ddof=1)),
            'mean_person_accuracy':float(np.mean([r['accuracy'] for r in local])),
            'mean_person_macro_f1':float(np.mean([r['macro_f1'] for r in local]))})
    lookup={(r['condition'],r['family'],r['dataset'],r['person']):r['balanced_accuracy'] for r in means}
    contrasts=[]
    for c in CONDITIONS:
        for d in base.DATASETS:
            for reference in ('baseline','previous_small_mlp','logistic'):
                diffs={str(i):lookup[(c,'deep_coral',d,i)]-lookup[(c,reference,d,i)] for i in range(1,9)}
                value,interval=engine.bootstrap(list(diffs.values()))
                contrasts.append({'kind':'model','condition':c,'dataset':d,'contrast':'deep_coral minus '+reference,
                    'primary':reference=='baseline','difference':value,'descriptive_interval':interval,
                    'person_differences':diffs,'improved':sum(v>1e-6 for v in diffs.values()),
                    'worsened':sum(v < -1e-6 for v in diffs.values())})
    records=[json.loads(f.read_text()) for folder in ('selection','fits') for f in (OUT/folder).rglob('done.json')]
    assert len(records)==304 and len(people)==672 and len(means)==352
    result={'protocol':p['id'],'scored_at':now(),'predictions_lock_sha256':digest(OUT/'predictions-lock.json'),
        'prior_results_sha256':digest(REFERENCE),'summaries':summaries,'participants':people,'participant_seed_means':means,
        'contrasts':contrasts,'selected':models['selections'],'completed_fits':304,
        'fit_seconds_sum':sum(r['seconds'] for r in records),'limitations':p['limitations']}
    save(OUT/'results.json',result);SUMMARY.mkdir();save(SUMMARY/'results.json',result)
    for name,rows in [('metric-summary',summaries),('participant-metrics',people),('participant-seed-means',means),
                      ('contrasts',contrasts),('selected-configurations',models['selections'])]:
        fields=sorted({k for r in rows for k,v in r.items() if not isinstance(v,(dict,list))})
        with (SUMMARY/(name+'.csv')).open('w',newline='') as f:
            w=engine.csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print('Complete CORAL grid scored, no further selection.',flush=True)


def main():
    parser=engine.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['freeze','preflight','train','predict','score'],default='preflight')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        engine.fcntl.flock(lock,engine.fcntl.LOCK_EX|engine.fcntl.LOCK_NB)
        if args.stage=='freeze':freeze();return
        p,splits,manifest=verify();configure();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        data=base.load_data(manifest)
        with engine.threadpool_limits(limits=4):
            {'preflight':engine.preflight,'train':train,'predict':predict,'score':score}[args.stage](p,splits,data)


if __name__=='__main__':main()
