"""Repeat the four-rank task 06 off canary without running a crossover or loading weights."""
import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

import b3_compare as b3
from b3_replay_worker import LABELS
from diagnostics import first_difference
from weights import dummy_snapshot, require

WORKER = Path(__file__).resolve().with_name('b3_replay_worker.py')
RUNNER = 'probes/engine8/run.py'


def check_signature(row, length):
    require((row['prompt'], row['tokens'], row['temperature'], row['seed']) == (length, 64, 0., 77),
            'Unexpected greedy settings')
    hashes = row['prefix_sha256']
    require(len(hashes) == 64 and hashes[-1] == row['output_sha256']
            and all(re.fullmatch('[a-f0-9]{64}', h) for h in [row['prompt_sha256'], *hashes]),
            'Incomplete fixed greedy prefixes')


def pair(left, right):
    require(left['prompt_sha256'] == right['prompt_sha256'], 'Prompt changed')
    same = left['output_sha256'] == right['output_sha256']
    first = first_difference(left, right)
    require((same and left['prefix_sha256'] == right['prefix_sha256'])
            or (not same and first is not None), 'Inconsistent prefix evidence')
    return dict(equal=same, first_different_token=first)


def summarize(old, rows, hccl_deterministic=False):
    check_signature(old, 128)
    require([(r['prompt'], r['label']) for r in rows] ==
            [(n, label) for n in (128, 2048) for label in LABELS], 'Expected ten off probes in order')
    out = dict(physical=4, logical=8, mode='off', observed_only=True,
               hccl_deterministic=bool(hccl_deterministic), lengths={})
    for n in (128, 2048):
        group = {r['label']: r for r in rows if r['prompt'] == n}
        for label, row in group.items():
            check_signature(row, n)
            require(row['intervals'] > 0, 'Missing steady coverage')
            if label.startswith('cpu_'):
                require([v['rank'] for v in row['host']] == list(range(4))
                        and all(v['samples'] for v in row['host']), 'Missing host probe')
            else:
                require('host' not in row, 'Unexpected CPU probe')
        comparisons = {a + '_vs_' + b: pair(group[a], group[b]) for a, b in combinations(LABELS, 2)}
        out['lengths'][str(n)] = dict(all_equal=all(x['equal'] for x in comparisons.values()),
                                     comparisons=comparisons)
        if n == 128:
            out['previous_canary_vs_reference'] = pair(old, group['reference'])
    return out


def prepare(args, old):
    # Only reconstruct scalar parameters. Never execute a command read from a result.
    args.image = old['image_id']
    args.runtime = old['runtime']
    require(args.runtime in ('auto', 'manual', 'ascend'), 'Unexpected runtime')
    b3.host.triton_volume('a2', args.image)
    args.devices = ','.join(old['devices'])
    args.nodes = old['workload'][-1]
    current = b3.plan(args)
    require(old == dict(current, revision=old['revision']),
            'Original image, device order, dummy snapshot, runner or overlay changed')
    return current


def command(args, plan, source, dest, name):
    cmd = b3.shard_command(args, plan['image_id'], plan['devices'][:4], source, dest, name)
    # Expose both immutable modules inside this container, with the original
    # runner loaded as a library. Keep the original inside.sh environment.
    original = b3.host.ROOT / RUNNER
    slot = cmd.index(f'{original}:/opt/dsv41/{RUNNER}:ro')
    require(not WORKER.is_symlink() and WORKER.is_file() and WORKER.resolve().is_relative_to(b3.host.ROOT)
            and ':' not in str(WORKER), 'Invalid replay worker')
    cmd[slot:slot+1] = [f'{WORKER}:/opt/dsv41/{RUNNER}:ro',
                        '-v', f'{original}:/opt/dsv41/probes/engine8/b3_replay_base.py:ro']
    if getattr(args, 'hccl_deterministic', False):
        idx = cmd.index(plan['image_id'])
        cmd[idx:idx] = ['-e', 'HCCL_DETERMINISTIC=true']
    return cmd


def run(args):
    root = args.original.resolve(strict=True)
    dest = args.output.resolve()
    require(not dest.is_relative_to(root) and not dest.exists() and not args.output.is_symlink()
            and ':' not in str(dest), 'Use a fresh output outside the original result tree')
    old = b3.read(root/'four/inputs.json')
    original = b3.read(root/'four/bench'/b3.PROFILE/'canary.json')
    check_signature(original, 128)
    plan = prepare(args, old)
    if args.plan:
        print(json.dumps(dict(devices=plan['devices'][:4], physical=4, mode='off',
                              hccl_deterministic=bool(getattr(args, 'hccl_deterministic', False)),
                              requests=10)))
        return
    dest.mkdir(parents=True, mode=0o700, exist_ok=False)
    name = 'dsv41-replay-' + uuid.uuid4().hex[:12]
    b3.save(dest/'plan.json', dict(base=plan, source_revision=old['revision'], physical=4,
                                   hccl_deterministic=bool(getattr(args, 'hccl_deterministic', False)),
                                   worker_sha256=hashlib.sha256(WORKER.read_bytes()).hexdigest()))
    with tempfile.TemporaryDirectory(prefix='dsv41-replay-') as source:
        require(dummy_snapshot(args.model, source) == plan['checkpoint'], 'Metadata changed')
        cmd = command(args, plan, source, dest, name)
        with (dest/'engine.log').open('x') as log:
            try:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                subprocess.run([args.docker, 'stop', '--time', '20', name], check=False, timeout=60)
                raise
    shard = b3.read(dest/'shard.json')
    require(shard['physical'] == 4 and shard['logical'] == 8 and shard['soc'] == 'a2'
            and shard['snapshot'] == plan['checkpoint'] and shard['profile'] == b3.PROFILE
            and shard['engram_nodes'] == plan['nodes'] and shard['kernel_cores'] == '20'
            and shard['kv_cache_memory_bytes'] == 2**30, 'Wrong shard launch')
    rows = [json.loads(s) for s in (dest/'replays.jsonl').read_text().splitlines()]
    result = summarize(original, rows, hccl_deterministic=getattr(args, 'hccl_deterministic', False))
    b3.save(dest/'summary.json', result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path, help='Existing task 06 results containing four/')
    p.add_argument('output', type=Path, help='New result directory outside the old run')
    p.add_argument('--plan', action='store_true', help='Check the image and metadata without starting workers')
    p.add_argument('--hccl-deterministic', action='store_true',
                   help='Pass HCCL_DETERMINISTIC=true into the isolated replay container')
    p.add_argument('--model', type=Path, default=os.getenv('MODEL_DIR'))
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--docker', default='docker')
    a = p.parse_args()
    if not a.model or a.timeout < 1:
        p.error('Provide MODEL_DIR or --model, and a positive timeout')
    run(a)
