"""Bounded source-first experiment. All choices fixed before target scoring."""
import sys, json, hashlib, subprocess, platform, random, copy, warnings
from importlib.metadata import distributions
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model import Model
from transfer_evaluation import normalize_features, classification_metrics
from domain_alignment import align_features
OUT = ROOT / 'diagnostics/source-controls-20261026-v2'
SEEDS = [8, 18, 28]
CONDITIONS = ['original_psd', 'ce_psd', 'ce_logpsd']

def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')

def metrics(y, p, groups):
    result = classification_metrics(y, p)
    result['by_subject'] = {str(s): classification_metrics(y[groups == s], p[groups == s]) for s in np.unique(groups)}
    for key in ['accuracy', 'balanced_accuracy', 'macro_f1']:
        result['mean_subject_' + key] = float(np.mean([r[key] for r in result['by_subject'].values()]))
    return result

def load_source():
    xs, ys, gs = [], [], []
    for i in range(1, 33):
        s = f'{i:02d}'
        x = np.load(ROOT / f'data/DEAP/preprocessed/PSD_sub_{s}.npy')
        y = (np.load(ROOT / f'data/DEAP/recovered-labels-v1/labels_sub_{s}.npy').ravel() > 4.5).astype('int64')
        trials = (np.load(ROOT / f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{s}.npy')[:, 0] > 4.5).astype('int64')
        assert x.shape == (2320, 160) and np.array_equal(y, np.repeat(trials, 58))
        assert np.isfinite(x).all() and (x >= 0).all()
        xs.append(x); ys.append(y); gs.append(np.full(len(y), s))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)

@torch.no_grad()
def predict(nets, x):
    for net in nets: net.eval()
    probabilities = []
    for batch in torch.as_tensor(x, device='cuda', dtype=torch.float32).split(2048):
        h = nets[0](batch.unsqueeze(1))
        probabilities.append(((nets[1](h)[0] + nets[2](h)[0]) / 2).cpu().numpy())
    prob = np.concatenate(probabilities)
    assert np.isfinite(prob).all()
    return prob

def make_nets(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m = Model()
    return [m.Generator().cuda(), m.Classifier(2).cuda(), m.Classifier(2).cuda()]

def transform(raw, condition, scaler=None):
    if 'logpsd' in condition:
        x = np.log(np.maximum(raw, 1e-12))
        return (x if scaler is None else scaler.transform(x)).astype('float32')
    return normalize_features(raw)

def matrix_power(c, exponent):
    v, q = np.linalg.eigh(c)
    return (q * np.maximum(v, 1e-12) ** exponent) @ q.T

def align_target(source, target):
    # Experimental reverse CORAL: map unlabeled target to frozen source coordinates.
    # Fixed ridge=1 in standardized/minmax coordinates; no target label inputs.
    cs = np.cov(source, rowvar=False) + np.eye(source.shape[1])
    ct = np.cov(target, rowvar=False) + np.eye(target.shape[1])
    mapping = matrix_power(ct, -.5) @ matrix_power(cs, .5)
    return ((target - target.mean(0)) @ mapping + source.mean(0)).astype('float32')

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    subjects = np.array([f'{i:02d}' for i in range(1, 33)])
    order = np.random.RandomState(20261026).permutation(subjects)
    split = {'test': order[:6].tolist(), 'validation': order[6:12].tolist(), 'train': order[12:].tolist()}
    plan = {'created_utc': datetime.now(timezone.utc).isoformat(), 'split': split,
            'seeds': SEEDS, 'conditions': CONDITIONS, 'epochs': 12, 'batch_size': 64,
            'optimizer': 'Adam lr=.001 weight_decay=.0005', 'epoch_selection': 'maximum validation mean participant balanced accuracy; earliest tie',
            'task': 'negative/positive; recovered DEAP labels; SEED channels anatomically aligned',
            'scope': 'new source-only controls, NOT full paper reproduction',
            'training_order': 'one fixed permutation per seed, reused each epoch, matched across conditions',
            'target_policy': 'evaluate every frozen model, direct and reverse covariance alignment; no target selection',
            'alignment': 'target centered, whitened with Ct+I, recolored with Cs+I and source mean; pooled transductive; ridge 1 fixed',
            'linear': 'balanced logistic C=1 max_iter=2000, train-only standardization; PSD minmax and logPSD',
            'limitations': 'one participant split, 3 initialization seeds, no independence claim for overlapping windows; source participants previously explored in project',
            'representation': 'natural log(max(PSD,1e-12)); StandardScaler fit training participants only',
            'architecture_parameters': 34288, 'command': '.venv/bin/python -u experiments/source_controls_20261026/run.py'}
    save(OUT / 'plan.json', plan)
    code = OUT / 'code'; code.mkdir()
    files = [Path(__file__), ROOT/'model.py', ROOT/'transfer_evaluation.py', ROOT/'domain_alignment.py']
    for f in files: (code/f.name).write_bytes(f.read_bytes())
    save(OUT/'environment.json', {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
         'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
         'git_head': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip(),
         'git_status': subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
         'code_hashes': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
         'recovery_manifest_sha256': hashlib.sha256((ROOT/'data/DEAP/recovered-labels-v1/manifest.json').read_bytes()).hexdigest()})
    (OUT/'packages.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()))+'\n')
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    raw, y, groups = load_source()
    masks = {k: np.isin(groups,v) for k,v in split.items()}
    assert not any(np.any(masks[a] & masks[b]) for a,b in [('train','test'),('train','validation'),('test','validation')])
    logscaler = StandardScaler().fit(transform(raw[masks['train']], 'ce_logpsd'))
    np.savez(OUT/'log_scaler.npz', mean=logscaler.mean_, scale=logscaler.scale_)
    # Finish all training and epoch selection before any SEED file is loaded.
    trained = []
    for condition in CONDITIONS:
        x = transform(raw, condition, logscaler)
        for seed in SEEDS:
            run = OUT/f'{condition}-seed{seed}'; run.mkdir()
            nets = make_nets(seed)
            assert sum(p.numel() for net in nets for p in net.parameters()) == 34288
            optimizers = [torch.optim.Adam(n.parameters(),lr=.001,weight_decay=.0005) for n in nets]
            ids = np.flatnonzero(masks['train'])
            ids = np.random.RandomState(seed).permutation(ids)
            ids = ids[:len(ids)//64*64]
            tx = torch.as_tensor(x[ids],device='cuda'); ty = torch.as_tensor(y[ids],device='cuda')
            best = -1.; history = []
            for epoch in range(1,13):
                for net in nets: net.train()
                total = 0.
                for bx,by in zip(tx.split(64),ty.split(64)):
                    for opt in optimizers: opt.zero_grad(set_to_none=True)
                    h = nets[0](bx.unsqueeze(1)); a=nets[1](h)[1]; b=nets[2](h)[1]
                    ce = F.cross_entropy(a,by)+F.cross_entropy(b,by)
                    loss = ce.exp()+.5*(a.softmax(1)-b.softmax(1)).abs().mean() if condition.startswith('original') else ce
                    if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
                    loss.backward()
                    for opt in optimizers: opt.step()
                    total += loss.item()
                p = predict(nets,x[masks['validation']]).argmax(1)
                score = metrics(y[masks['validation']],p,groups[masks['validation']])
                history.append({'epoch':epoch,'loss':total/(len(ids)//64),'validation':score})
                if score['mean_subject_balanced_accuracy'] > best:
                    best = score['mean_subject_balanced_accuracy']; best_epoch=epoch
                    state = [copy.deepcopy(n.state_dict()) for n in nets]
                save(run/'history.json', history)
                print(condition,seed,epoch,'val_person_BA',round(score['mean_subject_balanced_accuracy'],5),flush=True)
            torch.save({'states':state,'epoch':best_epoch,'condition':condition,'seed':seed},run/'selected.pt')
            save(run/'selection.json',{'epoch':best_epoch,'validation_mean_subject_balanced_accuracy':best})
            trained.append((condition,seed,run))
    save(OUT/'selection-frozen.json',{'utc':datetime.now(timezone.utc).isoformat(),'runs':[str(r.relative_to(OUT)) for _,_,r in trained]})
    # Source test and target evaluation start only now.
    target_raw=[]; target_y=[]; target_g=[]
    for i in range(1,16):
        labels=np.load(ROOT/f'data/SEED/preprocessed/labels_sub_{i}.npy').ravel()
        assert np.isin(labels,[0,1,2]).all()
        keep=labels!=1
        target_raw.append(align_features(np.load(ROOT/f'data/SEED/preprocessed/PSD_sub_{i}.npy')[keep], 'deap'))
        target_y.append((labels[keep]==2).astype('int64')); target_g.append(np.full(keep.sum(),str(i)))
    target_raw=np.concatenate(target_raw); target_y=np.concatenate(target_y); target_g=np.concatenate(target_g)
    assert len(target_y)==102600
    results=[]
    for condition in CONDITIONS:
        x=transform(raw,condition,logscaler); target=transform(target_raw,condition,logscaler)
        with threadpool_limits(limits=1): aligned=align_target(x[masks['train']],target)
        for _,seed,run in [r for r in trained if r[0]==condition]:
            nets=make_nets(seed); checkpoint=torch.load(run/'selected.pt')
            for net,state in zip(nets,checkpoint['states']): net.load_state_dict(state)
            record={'condition':condition,'seed':seed,'epoch':checkpoint['epoch']}
            for name,xx,yy,gg in [('train',x[masks['train']],y[masks['train']],groups[masks['train']]),
                                   ('source_test',x[masks['test']],y[masks['test']],groups[masks['test']]),
                                   ('target_direct',target,target_y,target_g),('target_aligned',aligned,target_y,target_g)]:
                prob=predict(nets,xx); record[name]=metrics(yy,prob.argmax(1),gg)
                np.savez_compressed(run/f'{name}.npz',truth=yy,probabilities=prob,groups=gg)
            results.append(record); save(OUT/'results.json',results)
            print('EVALUATED',condition,seed,record['source_test']['mean_subject_balanced_accuracy'],record['target_direct']['balanced_accuracy'],flush=True)
    with threadpool_limits(limits=1):
        for condition in ['ce_psd','ce_logpsd']:
            x=transform(raw,condition,logscaler); target=transform(target_raw,condition,logscaler)
            scaler=StandardScaler().fit(x[masks['train']]); x=scaler.transform(x); target=scaler.transform(target)
            clf=LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=8)
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning); clf.fit(x[masks['train']],y[masks['train']])
            record={'condition':'linear_'+condition,'seed':None,'iterations':clf.n_iter_.tolist()}
            run=OUT/record['condition']; run.mkdir()
            for name,xx,yy,gg in [('train',x[masks['train']],y[masks['train']],groups[masks['train']]),
                                 ('source_test',x[masks['test']],y[masks['test']],groups[masks['test']]),
                                 ('target_direct',target,target_y,target_g),
                                 ('target_aligned',align_target(x[masks['train']],target),target_y,target_g)]:
                prob=clf.predict_proba(xx); record[name]=metrics(yy,prob.argmax(1),gg)
                np.savez_compressed(run/f'{name}.npz',truth=yy,probabilities=prob,groups=gg)
            np.savez(run/'model.npz',coef=clf.coef_,intercept=clf.intercept_,mean=scaler.mean_,scale=scaler.scale_)
            results.append(record); save(OUT/'results.json',results)
    majority=int(np.mean(y[masks['train']])>.5)
    save(OUT/'majority.json',{name:metrics(yy,np.full(len(yy),majority),gg) for name,yy,gg in
                            [('source_test',y[masks['test']],groups[masks['test']]),('target',target_y,target_g)]})
    save(OUT/'completed.json',{'utc':datetime.now(timezone.utc).isoformat(),'neural_runs':9,'linear_runs':2})

if __name__=='__main__': main()
