"""Read-only trial/label/window reconciliation for all 45 SEED files."""
import hashlib
import json
import re
import subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat, whosmat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'diagnostics/investigation-20261025'
DATA = ROOT / 'data/SEED'

def main():
    labels = loadmat(DATA / 'label.mat')['label'].ravel().astype(int) + 1
    rows, subjects = [], []
    for subject in range(1, 16):
        expected = []
        for session in range(1, 4):
            path = DATA / f'{subject}_{session}.mat'
            variables = whosmat(path)
            assert len(variables) == 15
            for position, (name, shape, dtype) in enumerate(variables, 1):
                suffix = re.search(r'(\d+)$', name)
                assert suffix and int(suffix.group(1)) == position, (path, name, position)
                count = len(range(0, max(0, shape[1] - 400), 200))
                expected.append(np.full(count, labels[position - 1]))
                rows.append(dict(subject=subject, session=session, trial=position,
                                 name=name, shape=shape, label=int(labels[position-1]),
                                 windows=count, seconds=shape[1]/200))
        expected = np.concatenate(expected)
        actual = np.load(DATA / 'preprocessed' / f'labels_sub_{subject}.npy').ravel()
        assert np.array_equal(expected, actual), subject
        features = np.load(DATA / 'preprocessed' / f'PSD_sub_{subject}.npy', mmap_mode='r')
        assert len(features) == len(expected) and np.isfinite(features).all()
        subjects.append(dict(subject=subject, windows=len(expected),
                             binary_windows=int(np.sum(expected != 1)),
                             counts=np.bincount(expected, minlength=3).tolist(),
                             psd_sha256=hashlib.sha256(features.tobytes()).hexdigest()))
    assert len({s['psd_sha256'] for s in subjects}) == 15
    published_path = 'data/SEED/preprocessed/labels_sub_1.npy'
    pointer = subprocess.check_output(['git','show','HEAD:'+published_path], cwd=ROOT)
    blob = hashlib.sha1(b'blob '+str(len(pointer)).encode()+b'\0'+pointer).hexdigest()
    tree = json.loads((ROOT/'diagnostics/audit-20261018/upstream/repository-pinned-tree.json').read_text())
    published_blob = next(item['sha'] for item in tree['tree'] if item['path']==published_path)
    assert blob == published_blob
    local_sha = hashlib.sha256((ROOT/published_path).read_bytes()).hexdigest()
    assert ('sha256:'+local_sha).encode() in pointer
    summary = dict(trial_order_matches_numeric_suffix=True,
                   all_preprocessed_labels_match_raw_trial_labels=True,
                   all_psd_finite_and_subject_hashes_distinct=True,
                   published_subject1_labels=dict(matches_pinned_upstream_lfs_oid=True,
                       pointer_blob=blob,sha256=local_sha,binary_windows=subjects[0]['binary_windows']),
                   total_binary_windows=sum(s['binary_windows'] for s in subjects),
                   counts_by_session={str(session): [sum(r['windows'] for r in rows
                       if r['session']==session and r['label']==label) for label in range(3)]
                       for session in range(1,4)}, subjects=subjects, trials=rows)
    (OUT / 'seed-layout.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('trials','subjects')}, indent=2))

if __name__ == '__main__':
    main()
