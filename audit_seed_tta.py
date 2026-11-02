"""Paired inference audit: SEED TTA from raw versus continuously filtered EEG.

The SEED extension previously augmented unfiltered raw windows, whereas training
features are computed after continuous-trial filtering. Cache files here preserve
that filtering context; filtering an isolated two-second window would differ.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat
import torch

from audit_diagnostics import ROOT, checkpoint_models
from data_processor import Data_Processor
from transfer_evaluation import evaluate_dataset, upstream_psd

CHANNELS = [0,2,3,4,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,52,54,58,59,60]


def cache_filtered_windows(subjects, directory, device='cuda'):
    directory.mkdir(parents=True, exist_ok=True)
    processor = Data_Processor()
    sources = {}
    for subject in subjects:
        for session in (1,2,3):
            path = ROOT/'data'/'SEED'/f'{subject}_{session}.mat'
            info = path.stat()
            sources[path.name] = {'bytes':info.st_size,'mtime_ns':info.st_mtime_ns}
        path = ROOT/'data'/'SEED'/'preprocessed'/f'PSD_sub_{subject}.npy'
        sources[path.name] = {'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    policy = {'channels':CHANNELS,'sources':sources,
              'filter_sha256':hashlib.sha256(inspect.getsource(Data_Processor.filter_signal).encode()).hexdigest()}
    manifest = directory/'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if (previous.get('policy') != policy or
                previous.get('script_sha256') != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            raise ValueError('Filtered cache inputs or filter changed; preserve it and use another output.')
        for record in previous['subjects']:
            path = directory/f'Data_Orig_sub_{record["subject"]}.npy'
            array = np.load(path,mmap_mode='r')
            if (array.shape != (record['windows'],32,400) or array.dtype != np.float32 or
                    path.stat().st_size != record['bytes'] or path.stat().st_mtime_ns != record['mtime_ns']):
                raise ValueError('Filtered cache file changed; use another output.')
        print('filtered_cache_reused',len(previous['subjects']),flush=True)
        return
    records = []
    for subject in subjects:
        base = ROOT / 'data' / 'SEED'
        features = np.load(base / 'preprocessed' / f'PSD_sub_{subject}.npy', mmap_mode='r')
        target = directory / f'Data_Orig_sub_{subject}.npy'
        if target.exists():
            raise ValueError('Cache already exists; use a new directory to avoid stale filtered signals.')
        temporary = target.with_suffix('.partial.npy')
        cache = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(len(features),32,400))
        row = 0
        for session in (1,2,3):
            path = base / f'{subject}_{session}.mat'
            for name, shape, _ in whosmat(path):
                signal = loadmat(path, variable_names=[name])[name][CHANNELS]
                filtered = processor.filter_signal(signal,200,.3,50).astype(np.float32)
                for start in range(0,shape[1]-400,200):
                    cache[row] = filtered[:,start:start+400]; row+=1
                del signal, filtered
        if row != len(features): raise ValueError('Filtered windows do not match stored feature rows.')
        indices = [0,len(features)//2,len(features)-1]
        recomputed = upstream_psd(torch.as_tensor(np.array(cache[indices]),device=device),200)
        if not np.array_equal(recomputed, features[indices]):
            raise ValueError('Filtered TTA inputs do not reproduce the stored training features.')
        cache.flush(); del cache; temporary.replace(target)
        records.append({'subject':subject,'windows':row,'sampled_psd_exact':True,
                        'bytes':target.stat().st_size,'mtime_ns':target.stat().st_mtime_ns})
        print('filtered_cache',subject,row,flush=True)
    (directory / 'manifest.json').write_text(json.dumps({'subjects':records,'policy':policy,
        'filter':'published third-order Butterworth 0.3-50 Hz, filtfilt on entire trial, then float32',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir')
    parser.add_argument('--output',required=True)
    parser.add_argument('--cache-only',action='store_true')
    args=parser.parse_args()
    if not args.cache_only and not args.run_dir:
        parser.error('--run-dir is required for paired model evaluation.')
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    subjects=[str(i) for i in range(1,16)]
    cache=output/'filtered-signals'
    cache_filtered_windows(subjects,cache)
    if args.cache_only:
        return
    run = Path(args.run_dir)
    checkpoint=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    networks=checkpoint_models(run/'latest.pt','cuda')
    report={}
    for name,directory in (('unfiltered',None),('filtered_continuous_trial',cache)):
        torch.manual_seed(8);torch.cuda.manual_seed_all(8)
        report[name]=evaluate_dataset(networks,'SEED',ROOT/'data'/'SEED'/'preprocessed',subjects,
             float(np.asarray(checkpoint['state']['mean_dist_classifier_s'])),
             seed_channel_order=checkpoint['config'].get('seed_channel_order','native'),raw_directory=directory,
             progress=lambda r:print('tta_evaluation',name,r['subject'],flush=True))
    assert report['unfiltered']['without_tta']==report['filtered_continuous_trial']['without_tta']
    assert report['unfiltered']['augmented_windows']==report['filtered_continuous_trial']['augmented_windows']
    report['training_unchanged']=True
    report['paired_inference_seed']=8
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
