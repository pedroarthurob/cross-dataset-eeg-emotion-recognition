"""Prespecified DEAP-only spectral comparison; no target dataset access."""
import sys, json, hashlib, copy, warnings, platform, subprocess
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import distributions
import numpy as np
import scipy
from scipy import signal
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.source_controls_20261026.run import save, metrics, predict, make_nets, load_source
from transfer_evaluation import normalize_features, upstream_psd
OUT=ROOT/'diagnostics/spectral-controls-20261026'
PREVIOUS=ROOT/'diagnostics/source-controls-20261026-v2'
BANDS=[(1,4),(4,8),(8,14),(14,31),(31,50)]
SEEDS=[8,18,28]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def conventional(windows):
    windows=np.asarray(windows,dtype=np.float64)
    if windows.shape[-1]!=256 or not np.isfinite(windows).all(): raise ValueError('invalid windows')
    f,p=signal.periodogram(windows,fs=128,window='hann',nfft=256,detrend='constant',return_onesided=True,scaling='density',axis=-1)
    bands=[]
    for lo,hi in BANDS:
        mask=(f>=lo)&((f<=hi) if hi==50 else (f<hi))
        bands.append(p[...,mask].mean(-1))
    return np.stack(bands,axis=-1).reshape(len(windows),-1).astype('float32')

def split_subjects(seed):
    order=np.random.RandomState(seed).permutation([f'{i:02d}' for i in range(1,33)])
    return {'test':order[:6].tolist(),'validation':order[6:12].tolist(),'train':order[12:].tolist()}

def save_predictions(folder,stage,y,prob,groups):
    np.savez_compressed(folder/f'{stage}.npz',truth=y,probabilities=prob,groups=groups)
    return metrics(y,prob.argmax(1),groups)

def train_neural(x,y,g,split,seed):
    folder=OUT/f'neural-full-seed{seed}'; folder.mkdir()
    masks={k:np.isin(g,v) for k,v in split.items()}
    ids=np.random.RandomState(seed).permutation(np.flatnonzero(masks['train']))
    ids=ids[:len(ids)//64*64]
    nets=make_nets(seed)
    optimizers=[torch.optim.Adam(n.parameters(),lr=.001,weight_decay=.0005) for n in nets]
    tx=torch.as_tensor(x[ids],device='cuda'); ty=torch.as_tensor(y[ids],device='cuda')
    history=[]; best=-1
    for epoch in range(1,13):
        for net in nets: net.train()
        total=0.
        for bx,by in zip(tx.split(64),ty.split(64)):
            for opt in optimizers: opt.zero_grad(set_to_none=True)
            h=nets[0](bx.unsqueeze(1)); a=nets[1](h)[1]; b=nets[2](h)[1]
            loss=(F.cross_entropy(a,by)+F.cross_entropy(b,by)).exp()+.5*(a.softmax(1)-b.softmax(1)).abs().mean()
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward()
            for opt in optimizers: opt.step()
            total+=loss.item()
        prob=predict(nets,x[masks['validation']]); score=metrics(y[masks['validation']],prob.argmax(1),g[masks['validation']])
        history.append({'epoch':epoch,'loss':total/(len(ids)//64),'validation':score})
        if score['mean_subject_balanced_accuracy']>best:
            best=score['mean_subject_balanced_accuracy']; best_epoch=epoch; state=[copy.deepcopy(n.state_dict()) for n in nets]
            torch.save({'states':state,'epoch':best_epoch,'seed':seed},folder/'selected.pt')
        save(folder/'history.json',history)
        print('neural_full',seed,epoch,'validation_person_BA',score['mean_subject_balanced_accuracy'],flush=True)
    return folder

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    splits={str(seed):split_subjects(seed) for seed in [20261026,20261027,20261028]}
    old_plan=json.loads((PREVIOUS/'plan.json').read_text())
    assert splits['20261026']==old_plan['split'] and old_plan['epochs']==12 and old_plan['seeds']==SEEDS
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'DEAP only; no SEED evaluation or access',
          'splits':splits,'neural_split':20261026,'neural_seeds':SEEDS,'epochs':12,
          'neural':'Published architecture 34288 parameters; original exp(CE1+CE2)+0.5 discrepancy; Adam .001 wd .0005; batch64; fixed matched shuffle per seed',
          'selection':'maximum mean participant BA on validation; earliest tie; all variants reported; no representation selection',
          'published_neural':'reuse frozen prior original_psd seeds 8/18/28, verify code/input hashes and recompute source metrics',
          'conventional':'scipy periodogram fs128 nfft256 periodic Hann detrend constant one-sided density; band-mean density; half-open bands except last includes 50Hz',
          'bands_hz':BANDS,'neural_normalization':'same minmax per window for both representations',
          'linear':'12 fixed fits: 3 splits x 2 representations x 2 normalizations; C1 balanced max_iter2000, train-only StandardScaler after window minmax or log(max(x,1e-12)); no tuning',
          'units':'same 2320 windows per person, 58 per trial, 32 channels x5 bands; no new windows or filtering',
          'limitations':'periodogram bundle changes FFT length, Hann convention, detrending, density and band bins; not a pure FFT ablation; exploratory reuse of previously examined participants',
          'command':'CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -u experiments/spectral_controls_20261026/run.py'}
    save(OUT/'plan.json',plan)
    files=[Path(__file__),ROOT/'experiments/source_controls_20261026/run.py',ROOT/'model.py',ROOT/'transfer_evaluation.py']
    code=OUT/'code'; code.mkdir()
    hashes={}
    for i,f in enumerate(files):
        name=f'{i}-{f.name}'; (code/name).write_bytes(f.read_bytes()); hashes[name]=digest(f)
    save(OUT/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'scipy':scipy.__version__,
         'numpy':np.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'code_hashes':hashes,
         'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)})
    (OUT/'packages.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())))
    previous_env=json.loads((PREVIOUS/'environment.json').read_text())
    for f in [ROOT/'model.py',ROOT/'transfer_evaluation.py',ROOT/'experiments/source_controls_20261026/run.py']:
        assert digest(f)==previous_env['code_hashes'][f.name]
    assert digest(ROOT/'data/DEAP/recovered-labels-v1/manifest.json')==previous_env['recovery_manifest_sha256']
    input_paths=[]
    for i in range(1,33):
        input_paths += [ROOT/f'data/DEAP/preprocessed/{kind}_sub_{i:02d}.npy' for kind in ['PSD','Data_Orig']]
        input_paths += [ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{i:02d}.npy',ROOT/f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{i:02d}.npy']
    input_hashes={str(p.relative_to(ROOT)):digest(p) for p in input_paths}; save(OUT/'input-hashes.json',input_hashes)
    prior_hashes=json.loads((PREVIOUS/'input-hashes.json').read_text())
    for name,h in input_hashes.items():
        if name in prior_hashes: assert h==prior_hashes[name]
    features=OUT/'features'; features.mkdir(); audit=[]; xs=[]
    # Check every participant against the published formula on fixed samples, not a new provenance investigation.
    for i in range(1,33):
        s=f'{i:02d}'; raw=np.load(ROOT/f'data/DEAP/preprocessed/Data_Orig_sub_{s}.npy',mmap_mode='r')
        assert raw.shape==(2320,32,256)
        full=np.concatenate([conventional(raw[start:start+64]) for start in range(0,len(raw),64)])
        assert full.shape==(2320,160) and np.isfinite(full).all() and (full>=0).all()
        np.save(features/f'PSD_full_sub_{s}.npy',full); xs.append(full)
        ids=np.array([0,57,58,1159,2319])
        computed=upstream_psd(torch.as_tensor(np.array(raw[ids])),128)
        published=np.load(ROOT/f'data/DEAP/preprocessed/PSD_sub_{s}.npy')[ids]
        np.testing.assert_allclose(computed,published,rtol=3e-6,atol=1e-5)
        audit.append({'subject':s,'checked_windows':ids.tolist(),'max_relative_error':float(np.max(abs(computed-published)/np.maximum(abs(published),1e-12))),
                      'feature_sha256':digest(features/f'PSD_full_sub_{s}.npy')})
        print('extracted',s,flush=True)
    save(OUT/'extraction-audit.json',audit)
    published,y,g=load_source(); representations={'published':published,'full':np.concatenate(xs)}
    torch.set_num_threads(1); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False; torch.use_deterministic_algorithms(True)
    x=normalize_features(representations['full'])
    for seed in SEEDS: train_neural(x,y,g,splits['20261026'],seed)
    save(OUT/'selection-frozen.json',{'utc':datetime.now(timezone.utc).isoformat(),'target_used':False})
    results=[]; reuse=[]
    for representation in ['published','full']:
        x=normalize_features(representations[representation]); split=splits['20261026']
        for seed in SEEDS:
            source=PREVIOUS/f'original_psd-seed{seed}' if representation=='published' else OUT/f'neural-full-seed{seed}'
            folder=OUT/f'neural-published-seed{seed}' if representation=='published' else source
            folder.mkdir(exist_ok=True)
            checkpoint=torch.load(source/'selected.pt'); nets=make_nets(seed)
            for net,state in zip(nets,checkpoint['states']): net.load_state_dict(state)
            if representation=='published':
                reuse.append({'seed':seed,'path':str(source),'checkpoint_sha256':digest(source/'selected.pt')})
                # Preserve a copy of the reused source-only checkpoint and history for traceability.
                for name in ['selected.pt','history.json']: (folder/name).write_bytes((source/name).read_bytes())
            record={'model':'neural','representation':representation,'normalization':'minmax','split':20261026,'seed':seed,'epoch':checkpoint['epoch']}
            for stage in ['train','validation','test']:
                mask=np.isin(g,split[stage]); prob=predict(nets,x[mask])
                record[stage]=save_predictions(folder,stage,y[mask],prob,g[mask])
                if representation=='published' and stage in ['train','test']:
                    old=np.load(source/('source_test.npz' if stage=='test' else 'train.npz'))
                    np.testing.assert_array_equal(prob,old['probabilities'])
            results.append(record); save(OUT/'results.json',results)
            print('evaluated',record['model'],representation,seed,record['test']['mean_subject_balanced_accuracy'],flush=True)
    save(OUT/'reuse-verification.json',reuse)
    with threadpool_limits(limits=1):
        for split_seed,split in splits.items():
            train=np.isin(g,split['train'])
            for representation,raw in representations.items():
                for normalization in ['minmax','log']:
                    x=normalize_features(raw) if normalization=='minmax' else np.log(np.maximum(raw,1e-12))
                    scaler=StandardScaler().fit(x[train]); x=scaler.transform(x)
                    clf=LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=8)
                    with warnings.catch_warnings():
                        warnings.simplefilter('error',ConvergenceWarning); clf.fit(x[train],y[train])
                    folder=OUT/f'linear-{representation}-{normalization}-{split_seed}'; folder.mkdir()
                    record={'model':'linear','representation':representation,'normalization':normalization,'split':int(split_seed),'seed':None,'iterations':clf.n_iter_.tolist()}
                    for stage in ['train','validation','test']:
                        mask=np.isin(g,split[stage]); prob=clf.predict_proba(x[mask])
                        record[stage]=save_predictions(folder,stage,y[mask],prob,g[mask])
                    np.savez(folder/'model.npz',coef=clf.coef_,intercept=clf.intercept_,mean=scaler.mean_,scale=scaler.scale_)
                    results.append(record); save(OUT/'results.json',results)
                    print('evaluated',folder.name,record['test']['mean_subject_balanced_accuracy'],flush=True)
    assert {str(p.relative_to(ROOT)):digest(p) for p in input_paths}==input_hashes
    save(OUT/'completed.json',{'utc':datetime.now(timezone.utc).isoformat(),'new_neural':3,'reused_neural':3,'linear_fits':12,'unchanged_inputs':128,'target_used':False})

if __name__=='__main__':main()
