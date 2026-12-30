"""Check migration coverage and count returned rows. No absolute device clocks."""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(path, checked):
    rows = [json.loads((path/'canary.json').read_text())]
    for name in ('requests.jsonl', 'prepare-events.jsonl'):
        lines = (path/name).read_text().splitlines()
        if not lines:
            raise ValueError(f'Missing samples in {name}')
        rows.extend(map(json.loads, lines))
    state = np.zeros((8, 40), dtype=np.int64)
    epoch = records = 0
    summary = []
    for row in rows:
        details = sorted(row['details'], key=lambda rec: rec['rank'])
        if [rec['rank'] for rec in details] != list(range(8)):
            raise ValueError('Missing worker')
        new = []
        for rec in details:
            hooks = rec['hooks']
            peer, bitmap, proof = (hooks[k] for k in ('peer8', 'bitmap910', 'migration'))
            if (bitmap['w1_grid'] != 24 or bitmap['layers'] != 40 or
                    bitmap['captures'] != {'produce': 120, 'consume': 120} or
                    peer['merged'] != 120 or peer['errors'] or peer['diff']):
                raise ValueError('Unexpected grid, layer count or reduction error')
            g = proof['epochs']
            if (type(g) is not int or g <= epoch or proof['layers'] != 40 or
                    proof['calls'] != (40*g if checked else 0) or proof['errors'] != [0]*4):
                raise ValueError('Unexpected migration counters')
            new.append(proof)
            records += 1
        if len({m['epochs'] for m in new}) != 1:
            raise ValueError('Inconsistent graph replay count')
        current = np.array([m['rows'] for m in new])
        if current.shape != (8, 40) or not np.issubdtype(current.dtype, np.integer):
            raise ValueError('Bad row counters')
        delta = current-state
        if np.any(delta < 0) or np.any(delta.reshape(4, 2, 40).sum(1) > 4*(g-epoch)):
            raise ValueError('Stale or impossible transfer count')
        summary.append(dict(length=row['prompt'], elapsed_epochs=g-epoch, returned=int(delta.sum())))
        epoch, state = g, current
    if not state.any():
        raise ValueError('No migration was exercised')
    return dict(records=records, epochs=epoch, layer_calls=320*epoch, verified=320*epoch if checked else 0,
                returned=int(state.sum()), samples=summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    print(json.dumps(audit(args.folder, args.check)))
