"""Two prespecified full controls; never overwrite a prior experiment."""
import json
import argparse
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'diagnostics/investigation-20261025'
PLAN = [('both-native', 'native'), ('both-aligned', 'deap')]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='investigation-20261025',
                        help='Unique directory prefix for a fresh pair of controls.')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag):
        parser.error('Use only letters, digits, underscore and hyphen for --tag.')
    out = ROOT / 'diagnostics' / args.tag
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name, order in PLAN:
        directory = ROOT / 'diagnostics/reproduction' / (args.tag + '-' + name)
        if directory.exists() or (out / (name + '.log')).exists():
            raise RuntimeError(f'Refusing to overwrite {name}')
    for name, order in PLAN:
        command = [sys.executable, '-u', str(ROOT / 'reproduce.py'), '--start',
                   '--direction', 'deap-to-seed', '--adapt-classifiers', 'both',
                   '--seed', '8', '--seed-channel-order', order, '--phase-audit',
                   '--deap-recovery', str(ROOT / 'data/DEAP/recovered-labels-v1'),
                   '--run-dir', str(ROOT / 'diagnostics/reproduction' /
                                    (args.tag + '-' + name))]
        record = dict(name=name, command=command, started=datetime.now(timezone.utc).isoformat())
        records.append(record)
        (out / 'jobs.json').write_text(json.dumps(records, indent=2) + '\n')
        print('START', name, flush=True)
        with (out / (name + '.log')).open('x') as log:
            record['exit_code'] = subprocess.run(command, cwd=ROOT, stdout=log,
                                                 stderr=subprocess.STDOUT).returncode
        record['finished'] = datetime.now(timezone.utc).isoformat()
        (out / 'jobs.json').write_text(json.dumps(records, indent=2) + '\n')
        print('END', name, record['exit_code'], flush=True)
        if record['exit_code']:
            raise SystemExit(record['exit_code'])

if __name__ == '__main__':
    main()
