"""Hash the exact preprocessed inputs, without changing existing artifacts."""
import hashlib
from run import ROOT, OUT, save

def main():
    files=[]
    for i in range(1,33):
        files += [ROOT/f'data/DEAP/preprocessed/PSD_sub_{i:02d}.npy',
                  ROOT/f'data/DEAP/recovered-labels-v1/labels_sub_{i:02d}.npy',
                  ROOT/f'data/DEAP/recovered-labels-v1/trial-labels/labels_sub_{i:02d}.npy']
    for i in range(1,16):
        files += [ROOT/f'data/SEED/preprocessed/PSD_sub_{i}.npy', ROOT/f'data/SEED/preprocessed/labels_sub_{i}.npy']
    manifest={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    path=OUT/'input-hashes.json'
    if path.exists():
        import json
        assert json.loads(path.read_text())==manifest
        print('Verified unchanged',len(files),'inputs')
    else:
        save(path,manifest); print('Recorded',len(files),'input hashes; no scoring')

if __name__=='__main__':main()
