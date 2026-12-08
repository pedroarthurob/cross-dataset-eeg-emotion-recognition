"""Read-only, bounded inspection of received packages; never trains or extracts EEG.

Run with WSL .venv/bin/python tools/audit_received_eeg.py --output <new directory>.
Only audit outputs are created. NPZ pickle globals are enumerated before a restricted
NumPy-only unpickler is used; the vendor scripts are never executed.
"""
import argparse
import collections
import hashlib
import io
import json
import pickle
import pickletools
import platform
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.io import whosmat

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


ALLOWED = {
    ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
    ('numpy', 'ndarray'): np.ndarray,
    ('numpy', 'dtype'): np.dtype,
    ('numpy.core.multiarray', 'scalar'): np.core.multiarray.scalar,
}


class NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise ValueError(f'Unapproved pickle global: {module}.{name}')
        return ALLOWED[module, name]

    def persistent_load(self, pid):
        raise ValueError('Persistent IDs prohibited')


def workbook(path):
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(n.itertext()) for n in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', ns)]
        sheets = []
        for name in sorted(z.namelist()):
            if not re.fullmatch(r'xl/worksheets/sheet\d+.xml', name):
                continue
            rows = []
            for row in ET.fromstring(z.read(name)).findall('.//m:sheetData/m:row', ns):
                cells = {}
                for c in row.findall('m:c', ns):
                    value = c.find('m:v', ns)
                    text = value.text if value is not None else ''.join(c.find('m:is', ns).itertext()) if c.find('m:is', ns) is not None else None
                    if c.get('t') == 's' and text is not None:
                        text = strings[int(text)]
                    if text is not None:
                        cells[c.get('r')] = text
                if cells:
                    rows.append(cells)
            sheets.append({'xml': name, 'rows': rows})
        return {'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'sheets': sheets,
                'workbook_xml': z.read('xl/workbook.xml').decode()}


def inspect_npz(path):
    record = {'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'arrays': {}}
    with zipfile.ZipFile(path) as z:
        if any(i.file_size > 100_000_000 for i in z.infolist()):
            raise ValueError('Member exceeds audit size cap')
        record['zip_crc_error'] = z.testzip()
    with np.load(path, allow_pickle=False) as z:
        for name in z.files:
            a = z[name]
            item = {'shape': list(a.shape), 'dtype': str(a.dtype)}
            if name.endswith('label'):
                values, counts = np.unique(a, return_counts=True)
                item.update(values=values.tolist(), counts=counts.tolist())
                item['runs'] = [[int(v), len(list(g))] for v, g in __import__('itertools').groupby(a.reshape(-1).tolist())]
            else:
                raw = a.tobytes()
                ops = list(pickletools.genops(raw))
                globals_ = [arg for op, arg, pos in ops if op.name == 'GLOBAL']
                item['pickle_globals'] = sorted(set(globals_))
                # Older GLOBAL protocol can be statically checked in addition to find_class.
                for value in globals_:
                    if tuple(value.split(' ')) not in ALLOWED:
                        raise ValueError(f'Unexpected GLOBAL {value}')
                obj = NumpyOnly(io.BytesIO(raw)).load()
                if not isinstance(obj, dict):
                    raise ValueError('Expected dictionary')
                features = {}
                for key, value in obj.items():
                    if not isinstance(value, np.ndarray) or value.dtype.kind not in 'fiu':
                        raise ValueError('Expected numeric ndarray')
                    features[str(key)] = {'shape': list(value.shape), 'dtype': str(value.dtype),
                        'finite': bool(np.isfinite(value).all()), 'min': float(value.min()), 'max': float(value.max())}
                item['features'] = features
            record['arrays'][name] = item
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        raise ValueError('Output must be a new directory inside this repository')
    out.mkdir(parents=True)
    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True)
    protected = ['README.md', 'recover_deap.py', 'tests/test_deap_recovery.py']
    save('baseline.json', {'root': str(ROOT), 'status': git('status', '--short'), 'remote': git('remote', '-v'),
         'protected_sha256': {p: sha(ROOT / p) for p in protected},
         'python': sys.version, 'executable': sys.executable, 'platform': platform.platform()})
    (out / 'existing-local-changes.patch').write_text(git('diff', '--', *protected))
    paths = []
    for p in ROOT.rglob('*'):
        if any(x in {'.git', '.venv', '__pycache__'} for x in p.relative_to(ROOT).parts):
            continue
        if p.is_symlink():
            paths.append({'symlink': str(p.relative_to(ROOT)), 'target': str(p.resolve()), 'exists': p.exists()})
        elif p.is_file() and p.suffix in {'.py', '.json', '.sh', '.md', '.txt'} and 'papers' not in p.parts and 'data' not in p.relative_to(ROOT).parts and out not in p.parents:
            for i, line in enumerate(p.read_text(errors='replace').splitlines(), 1):
                if re.search(r'/home/|/mnt/|EmotionRecognitionUDA|[A-Z]:\\', line):
                    paths.append({'path': str(p.relative_to(ROOT)), 'line': i, 'text': line[:1500]})
    save('path-references.json', paths)
    save('workbooks.json', [workbook(p) for p in sorted((ROOT / 'data').rglob('*.xlsx'))])
    npzs = sorted(p for ds in ['SEED-FRA', 'SEED-GER'] for p in (ROOT / 'data' / ds).rglob('*.npz'))
    records = [inspect_npz(p) for p in npzs]
    save('received-npz.json', records)
    inventory = {}
    for ds in ['DEAP', 'SEED', 'SEED-FRA', 'SEED-GER']:
        base = ROOT / 'data' / ds
        files = [p for p in base.rglob('*') if p.is_file() and ':Zone.Identifier' not in p.name]
        inventory[ds] = {'is_symlink': base.is_symlink(), 'resolved': str(base.resolve()),
            'files': len(files), 'suffix_counts': dict(collections.Counter(p.suffix for p in files)),
            'zone_identifiers_excluded': sum(1 for p in base.rglob('*') if ':Zone.Identifier' in p.name)}
    save('inventory.json', inventory)
    manifest = json.loads((ROOT / 'references/manifest.json').read_text())
    save('pdf-integrity.json', [{'file': v['file'], 'matches': sha(ROOT / 'references/papers' / v['file']) == v['sha256']} for v in manifest['files']])
    mats = sorted((ROOT / 'data/SEED').glob('*.mat'))
    save('seed-mat-headers.json', [{'path': str(p.relative_to(ROOT)), 'variables': whosmat(p)} for p in mats])
    print(json.dumps({'output': str(out), 'npz_checked': len(records), 'inventory': inventory}, indent=2))


if __name__ == '__main__':
    main()
