"""Report per-step slow-pair proxy and local waits without aligning peer clocks."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def summarize(path):
    x, y = [json.loads((path/f'rank{r}.json').read_text()) for r in range(2)]
    if x['times'] != y['times'] or x['generation'] != y['generation']:
        raise ValueError('Mismatched peer results')
    base, same, actual, dry = x['times']
    count = len(base)
    waits = {'sender': [], 'receiver': [], 'idle': []}
    total = 0
    for v, w in zip(x['waits'], y['waits'], strict=True):
        if v[0] != -w[0]:
            raise ValueError('Transfer sign mismatch')
        total += abs(v[0])
        for m, length, rows in (v, w):
            if len(rows) != 4 or any(len(r) != 7 or sorted(r) != r for r in rows):
                raise ValueError('Bad SIO trace')
            key = 'sender' if m > 0 else 'receiver' if m < 0 else 'idle'
            waits[key].append(mean(r[4]-r[3] for r in rows))
    if len(x['waits']) != 40*count or x['moved']+y['moved'] != total:
        raise ValueError('Incomplete trace')
    return dict(steps=count, checked=x['checked']+y['checked'], returned=total, generations=x['generation'],
                ms=[round(mean(v), 5) for v in [base, same, actual, dry]],
                wins=sum(a < b for a, b in zip(actual, base, strict=True)),
                poll_ticks={k: median(v) if v else None for k, v in waits.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', nargs='+', type=Path)
    for d in p.parse_args().directory:
        print(json.dumps(summarize(d)))
