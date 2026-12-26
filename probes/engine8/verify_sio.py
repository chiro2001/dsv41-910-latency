"""Verify the two-rank SIO experiment using only the relative-time archives."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from verify import read, operators
from report import OVERLAP_EP
import stages910

HERE = Path(__file__).parent
ARCHIVE = HERE / 'sio' / 'results'


def requests(folder, enabled):
    path = folder / 'data.jsonl'
    entries = [json.loads(s) for s in path.read_text().splitlines()]
    cfg = entries[0]
    assert cfg.get('sio', False) is enabled and cfg['hccl_mode'] == 'aiv'
    hashes, stats = read(path, 2, OVERLAP_EP, 'meta910,engram910,scan910,dynamic910', reject=True)
    counters = [x['counters'] for x in entries if x['kind'] == 'timing']
    assert len(hashes) == 7 and len(counters) == 6
    return (hashes, counters), stats


def profile(path, enabled):
    rows, _ = operators.read_csv(path)
    cycles = operators.windows(rows)
    aliases = {'lxr_ffn_exchange': 'lxr_ffn_gate', 'lx_ipc_roll': 'lx_roll_piece'}
    normalized = []
    for duration, tasks in cycles:
        counts = Counter(k for _, k, _ in tasks)
        assert counts['hcom_allReduce'] == (6 if enabled else 88)
        assert counts['lxr_ffn_exchange'] == (43 if enabled else 0)
        assert counts['lx_ipc_roll'] == (39 if enabled else 0)
        normalized.append((duration, [(t, aliases.get(k,k), us) for t,k,us in tasks]))
    info = {}
    main = operators.main_intervals(normalized, info)
    assert info['shared_records_per_cycle'] == 172
    order = [k for _, k, _ in main[0][1]]
    assert all([k for _, k, _ in row] == order for _, row in main)
    total = mean(len(r) for _, r in cycles)
    assert total == len(order) + 172
    print(path.name, 'windows', len(cycles), 'records', total, 'AllReduce',
          order.count('hcom_allReduce'), 'profile ms', round(mean(t for t,_ in cycles)/1000, 4))
    return order, main


def scopes(reference, trial):
    # Preserve the position of each consumer. Only independent collectives
    # are removed. All timings for fused kernels include their communication.
    order, old = reference
    target, new = trial
    assert len(order) - len(target) == 82
    assert [k for k in order if k != 'hcom_allReduce'] == [k for k in target if k != 'hcom_allReduce']
    positions = stages910.stages(*old[0])['positions']
    assert [p[2] for p in positions] == order
    durations = [median(v) for v in zip(*[[us for _,_,us in tasks] for _,tasks in new])]
    grouped = Counter()
    i = 0
    for scope, _, op, _ in positions:
        if i == len(target) or op != target[i]:
            assert op == 'hcom_allReduce'
            continue
        grouped[scope] += durations[i]
        i += 1
    assert i == len(target)
    print('SIO sum of position medians (ms)', {k:round(v/1000,5) for k,v in grouped.items()})


def compare(off, on):
    base, old = requests(off, False)
    current, new = requests(on, True)
    assert base == current, 'Different output hashes or rejection counters'
    for length, name in [(128,'kernels.csv'), (2048,'kernels_long.csv')]:
        a, b = profile(off/name, False), profile(on/name, True)
        scopes(a, b)
        print('input', length, 'step reduction %', round(100*(1-new[length]/old[length]), 3))
    print('PASS: 7 output hashes, 6 rejection counters, 43 + 39 paired reductions per step')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--off', type=Path, default=ARCHIVE/'off')
    parser.add_argument('--on', type=Path, default=ARCHIVE/'on')
    args = parser.parse_args()
    compare(args.off, args.on)
