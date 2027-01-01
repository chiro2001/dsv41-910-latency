"""对同一 W1 子图内相同专家路由的八帧配对。"""
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean

FIELDS = 'event_mean_us event_max_mean_us event_max_p95_us probed_layer_max_us'.split()
FRAME = set(product((128, 2048), (77, 79), (0, 1)))
MODES = {
    2196: 'original list bitmap cross_fixed cross_return cross_keep4 cross_keep8 cross_bitmap4',
    2207: 'original bitmap offline4 offline0 online0 online4 online8 online4_early',
}


def read(folder, run):
    with (folder / f'helper-columns-{run}.csv').open(newline='') as stream:
        records = csv.DictReader(stream)
        if records.fieldnames != ['run', 'length', 'seed', 'input', 'mode', 'slices', *FIELDS, 'critical_slices']:
            raise ValueError(run)
        frames = {k: {} for k in FRAME}
        for row in records:
            key = tuple(int(row[k]) for k in ('length', 'seed', 'input'))
            mode = row['mode']
            if key not in frames or mode in frames[key] or int(row['run']) != run or None in row:
                raise ValueError(row)
            samples = [float(row[f]) for f in FIELDS]
            n, peak = int(row['slices']), float(row['critical_slices'])
            if not all(math.isfinite(t) and t > 0 for t in samples):
                raise ValueError(row)
            if not (samples[0] <= samples[1] <= samples[2]
                    and peak.is_integer() and n % 4 == 0 and n / 8 <= peak <= n / 4 <= 40 * 36):
                raise ValueError(row)
            frames[key][mode] = (n, peak, samples)
    if sum(v['original'][0] for v in frames.values()) != 42844:
        raise ValueError('任务总数')
    for key, frame in frames.items():
        if set(frame) != set(MODES[run].split()) or len({v[0] for v in frame.values()}) != 1:
            raise ValueError(key)
        if run == 2207:
            for a, b in [('bitmap', 'original'), ('offline0', 'online0'),
                         ('offline4', 'online4'), ('offline4', 'online4_early')]:
                if frame[a][1] != frame[b][1]:
                    raise ValueError((a, b))
    return frames


def compare(frames, baseline, candidate):
    if set(frames) != FRAME:
        raise ValueError('八帧未覆盖')
    rows = [[x - y for x, y in zip(d[baseline][2], d[candidate][2], strict=True)]
            for d in frames.values()]
    return tuple((mean(v), sum(x > 0 for x in v)) for v in zip(*rows, strict=True))


def verify(folder):
    a, b = (read(folder, r) for r in (2196, 2207))
    for key in FRAME:
        for old, new in [('original', 'original'), ('cross_keep4', 'online4'),
                         ('cross_keep8', 'online8'), ('cross_return', 'online0')]:
            if a[key][old][:2] != b[key][new][:2]:
                raise ValueError((key, old, new))
    return a, b


if __name__ == '__main__':
    print('批次 方案 平均、最慢路均值、最慢路P95、逐层最慢和的节省 µs 与胜帧数')
    for n, data in zip((2196, 2207), verify(Path(__file__).parent), strict=True):
        for name in MODES[n].split()[1:]:
            print(n, name, *(f'{x:.2f} ({w}/8)' for x, w in compare(data, 'original', name)))
