"""Diagnose four V lanes per paired expert return without comparing device epochs as clocks."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_clock(folder, rows):
    last = 0
    chunks = []
    for row in rows:
        data = sorted(row['details'], key=lambda r: r['rank'])
        if [item['rank'] for item in data] != list(range(8)):
            raise ValueError('Missing rank')
        records = [item['hooks']['migration'] for item in data]
        end = records[0]['epochs']
        if end <= last or end-last > 64 or any(rec['epochs'] != end for rec in records):
            raise ValueError('Missing or overwritten generations')
        frames = []
        for rank in range(8):
            v = np.load(folder/f'ep-return-{rank}-{end}.npy', allow_pickle=False)
            if v.dtype != np.int64 or v.shape != (end-last, 40, 4, 16):
                raise ValueError('Invalid frame')
            if not np.all(v[..., 7] == np.arange(last+1, end+1)[:, None, None]):
                raise ValueError('Stale frame')
            frames.append(v)
        chunks.append(np.stack(frames, axis=1))
        clock = np.concatenate(chunks)
        n = clock[..., 0, 8]-4
        if not np.array_equal(np.maximum(n, 0).sum(axis=0), [r['rows'] for r in records]):
            raise ValueError('Mismatch with device transfer counters')
        last = end
    return clock


def report(x):
    # [graph,rank,layer,lane,mark]. Each lane uses its own local counter.
    n = x[..., 0, 8]-4
    if (np.any(np.abs(n)>4) or np.any(x[..., 8:10] != x[..., :1, 8:10])
            or np.any(n[:, ::2]+n[:, 1::2]) or np.any(x[..., 9]<0)
            or np.any(x[..., 0, 9]+np.abs(n)>36)):
        raise ValueError('Invalid paired plan')
    if np.any(x[..., 0] <= 0) or np.any(np.diff(x[..., :7], axis=-1)<0):
        raise ValueError('Invalid timestamps')
    wait = x[..., 4]-x[..., 3]
    last = np.take_along_axis(x, x[..., 6].argmax(axis=-1)[..., None, None], axis=-2)[..., 0, :]
    span = last[..., 6]-x[..., 0].min(axis=-1)
    poll = last[..., 4]-last[..., 3]
    def q(a):
        return np.percentile(a, [50, 95]).tolist() if a.size else []
    results = {}
    for label, mask in [('empty', n==0), ('sender', n>0), ('receiver', n<0)]:
        results[label] = dict(count=int(mask.sum()), span=q(span[mask]), last_wait=q(poll[mask]),
                              all_wait=q(wait[mask]), last_tail=q((last[..., 6]-last[..., 4])[mask]))
    empty = n[:, ::2] == 0
    results['empty_pairs'] = dict(count=int(empty.sum()),
                                 shorter_poll=q(np.minimum(poll[:, ::2],poll[:, 1::2])[empty]),
                                 longer_poll=q(np.maximum(poll[:, ::2],poll[:, 1::2])[empty]))
    return results


def benchmark(path, folder):
    rows = [json.loads((path/'canary.json').read_text())]
    rows.extend(map(json.loads, (path/'requests.jsonl').read_text().splitlines()))
    x = read_clock(folder, rows)
    report(x)
    selected = {}
    start = rows[0]['details'][0]['hooks']['migration']['epochs']
    for row in rows[1:]:
        end = row['details'][0]['hooks']['migration']['epochs']
        if end-start<=6:
            raise ValueError('Too few graph replays')
        selected.setdefault(row['prompt'], []).append(x[start+3:end-3])
        start = end
    return {k:report(np.concatenate(v)) for k,v in selected.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    print(json.dumps(benchmark(args.path, args.folder)))
