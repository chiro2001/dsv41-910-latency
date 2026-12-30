"""Read paired replay results only after verifying both workers and all epochs."""
import argparse
import json
from pathlib import Path
import numpy as np


def summary(path):
    a, b = (json.loads((path/f'rank{i}.json').read_text()) for i in range(2))
    if any(a[key] != b[key] for key in ['times', 'generation', 'aligned', 'steps']):
        raise ValueError('Mismatched peer report')
    if a.get('skip_empty', False) != b.get('skip_empty', False):
        raise ValueError('Mismatched notification protocol')
    steps = a['steps']
    times = np.array(a['times'], dtype=np.float64)
    if (times.shape != (5, steps) or not steps or not np.isfinite(times).all()
            or not (times > 0).all()):
        raise ValueError('Expected five finite timings for every step')
    # For each pass, two directions and five modes, three with a notification.
    # Two additional transfers per step check direct and precomputed masks.
    if (a['aligned'] % (10*steps) or a['aligned'] < 20*steps
            or a['generation'] != 2*steps + a['aligned']*3//5):
        raise ValueError('Missing alignment or return')
    return dict(skip_empty=a.get('skip_empty', False), steps=steps, generation=a['generation'], start_barriers=a['aligned'],
                checked=a['checks']+b['checks'], returned=a['moved']+b['moved'],
                columns=['original', 'notify', 'same_pair', 'online_ids', 'online_masks'],
                ms=times.mean(1).round(5).tolist(),
                savings_us=((times[0]-times[3:]).mean(1)*1000).round(2).tolist(),
                wins=(times[0]>times[3:]).sum(1).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', type=Path, nargs='+')
    for folder in p.parse_args().folders:
        print(json.dumps(summary(folder)))
