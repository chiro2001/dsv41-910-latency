"""Compare existing 0.35 engine startup logs without importing vLLM or exposing text."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re


CLOCK = re.compile(r'\b(?:INFO|WARNING|ERROR|DEBUG)\s+(\d\d-\d\d \d\d:\d\d:\d\d)\b')
EVENTS = (
    ('architecture', 'Resolved architecture:'),
    ('engine', 'Initializing a V1 LLM engine'),
    ('worker', 'rank 0 in world size 8 is assigned'),
    ('load', 'Loading model from scratch'),
    ('engram', 'Engram table offloaded'),
    ('initialized', 'Initializing model took'),
    ('weights', 'Model loading took'),
    ('cache', 'GPU KV cache size:'),
    ('warmup', 'Warming up V2 prefill/decode'),
    ('draft_capture', 'Capturing model for DSpark'),
    ('captured', 'Graph capturing finished in'),
    ('ready', 'init engine (profile, create kv cache, warmup model) took'),
    ('replay', 'ACL graph replay is active for the V2 target model'),
)
PROGRESS = ('Warmup complete', 'Measured ', 'PREPARE_REQUEST ', 'Starting separate NPU profile')


def parse(lines):
    first = last = None
    stages, counts, blobs, precise = {}, {}, {}, {}
    for line in lines:
        for label in PROGRESS:
            if label in line:
                counts[label.strip()] = counts.get(label.strip(), 0) + 1
        if 'Warmup complete' in counts:
            continue  # Do not attribute later inference or teardown events to startup.
        cache = re.search(r'\bTRITON_CACHE (start|warmup) npubin (\d+)', line)
        if cache:
            blobs[cache[1]] = int(cache[2])
        stamp = re.search(r'\bBOOT_S (import|options|llm|install|inspection|tokenizer|canary_begin|canary_done) (\d+\.\d+)', line)
        if stamp:
            precise[stamp[1]] = float(stamp[2])
        clock = CLOCK.search(line)
        if not clock:
            continue
        try:
            t = datetime.strptime('2000-' + clock[1], '%Y-%m-%d %H:%M:%S')
        except ValueError:
            continue
        if first is None:
            first = t
        elapsed = int((t-first).total_seconds())
        if elapsed < -365*86400:
            elapsed += 366*86400
        if not 0 <= elapsed < 86400:
            continue
        last = max(elapsed, last or 0)
        for key, pattern in EVENTS:
            if pattern in line:
                stages[key] = min(stages.get(key, elapsed), elapsed)
    return dict(first_log_to_last_startup_log_s=last, stages_s=stages,
                boot_elapsed_s=precise, npubin=blobs, markers=counts)


def read(folder):
    with (folder/'engine.log').open(errors='replace') as f:
        data = parse(f)
    data['artifacts'] = [n for n in ('inspection.json', 'canary.json', 'requests.jsonl',
                                     'prepare.json', 'operators', 'done.json') if (folder/n).exists()]
    return data


def compare(ref, trial):
    a, b = ref['stages_s'], trial['stages_s']
    prev, x, y = 'first_log', 0, 0
    intervals = []
    for key, _ in EVENTS:
        if key not in a or key not in b or a[key] < x or b[key] < y:
            continue
        intervals.append(dict(start=prev, end=key, reference_s=a[key]-x, trial_s=b[key]-y,
                              extra_s=(b[key]-y)-(a[key]-x)))
        prev, x, y = key, a[key], b[key]
    return dict(reference=ref, trial=trial, common_intervals=intervals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.reference), read(args.trial)), allow_nan=False))
