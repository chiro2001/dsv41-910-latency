"""Sample a running bench8 container. Emit only aggregate, read-only counters."""
import argparse
import json
import os
from pathlib import Path
import time


def fields(path, names):
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    result = {}
    for line in lines:
        row = line.split()
        if len(row) >= 2 and row[0] in names and row[1].isdigit():
            result[row[0]] = int(row[1])
    return result


def pressure(path):
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    values = {}
    for line in lines:
        kind, *row = line.split()
        for item in row:
            if kind in ('some', 'full') and item.startswith('total=') and item[6:].isdigit():
                values[kind] = int(item[6:])
    return values


def snapshot(proc, cg):
    # Only sample threads in the caller's isolated PID namespace. No names,
    # environment, maps, paths or process identifiers enter the output.
    ts = time.monotonic_ns()
    tasks = {}
    for task in proc.glob('[0-9]*/task/[0-9]*'):
        if task.parent.parent.name == str(os.getpid()):
            continue
        try:
            run, wait, count = map(int, (task/'schedstat').read_text().split()[:3])
            # starttime distinguishes reused TIDs, even if comm contains ')'.
            start = (task/'stat').read_text().rsplit(')', 1)[1].split()[19]
        except (OSError, IndexError, ValueError):
            continue
        tasks[(task.name, start)] = (run, wait, count)
    counters = {'host_vm': fields(proc/'vmstat', ('pgmajfault', 'pswpin', 'pswpout',
                                                   'pgscan_direct', 'pgscan_kswapd'))}
    for k in ('cpu', 'memory', 'io'):
        counters['host_'+k+'_us'] = pressure(proc/'pressure'/k)
        counters['cgroup_'+k+'_us'] = pressure(cg/(k+'.pressure'))
    counters['cpu_stat'] = fields(cg/'cpu.stat', ('nr_periods', 'nr_throttled', 'throttled_usec'))
    if not counters['cpu_stat']:
        for name in ('cpu', 'cpu,cpuacct', 'cpuacct,cpu'):
            vals = fields(cg/name/'cpu.stat', ('nr_periods', 'nr_throttled', 'throttled_time'))
            if vals:
                if 'throttled_time' in vals:
                    vals['throttled_usec'] = vals.pop('throttled_time')//1000
                counters['cpu_stat'] = vals
                break
    counters['memory_events'] = fields(cg/'memory.events', ('high', 'max', 'oom', 'oom_kill'))
    return ts, tasks, counters


def difference(a, b):
    start, previous, before = a
    end, current, after = b
    delta = {'elapsed_ms': round((end-start)/1e6, 3)}
    for section, group in after.items():
        old = before[section]
        diff = {k: v-old[k] for k, v in group.items() if k in old and v >= old[k]}
        if diff:
            delta[section] = diff
    samples = []
    for key in current.keys() & previous.keys():
        run, wait, n = [v-u for v, u in zip(current[key], previous[key])]
        if min(run, wait, n) >= 0:
            samples.append((run, wait))
    if samples:
        run, wait = zip(*samples)
        delta['threads'] = dict(matched=len(samples),
                                run_sum_ms=round(sum(run)/1e6, 3),
                                wait_sum_ms=round(sum(wait)/1e6, 3),
                                wait_max_ms=round(max(wait)/1e6, 3),
                                wait_ge_10ms=sum(x >= 10_000_000 for x in wait))
    return delta


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench-container', action='store_true', required=True,
                   help='confirm an isolated PID namespace dedicated to this test')
    p.add_argument('--seconds', type=int, default=10, choices=range(1, 61), metavar='1..60')
    args = p.parse_args()
    roots = Path('/proc'), Path('/sys/fs/cgroup')
    prev = snapshot(*roots)
    for _ in range(args.seconds):
        time.sleep(1)
        now = snapshot(*roots)
        print(json.dumps(difference(prev, now), sort_keys=True), flush=True)
        prev = now
