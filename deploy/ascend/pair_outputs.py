"""Compare existing engine artifacts without printing prompts, tokens or paths."""
import argparse
import json
from pathlib import Path
import re

from b3_replay import pair
from weights import require


def digest(row, name):
    value = row.get(name)
    require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None,
            'Missing or invalid ' + name)
    return value


def read(folder):
    greedy = json.loads((folder / 'canary.json').read_text())
    rows = {}
    for source in ('canary', 'requests', 'prepare'):
        data = [greedy] if source == 'canary' else [
            json.loads(line) for line in (folder / (source + '.jsonl')).read_text().splitlines()]
        require(data, 'No records for ' + source)
        for r in data:
            key = (source, r.get('mode'), r['prompt'], r['tokens'], r['temperature'], r['seed'])
            require(key not in rows, 'Duplicate workload identity')
            output = digest(r, 'sha256' if source == 'prepare' else 'output_sha256')
            prompt = None if source == 'prepare' else digest(r, 'prompt_sha256')
            require(isinstance(r.get('counters'), dict) and r['counters'], 'Missing counters')
            rows[key] = (prompt, output, r['counters'])
    return greedy, rows


def compare(left, right):
    a, x = read(left)
    b, y = read(right)
    require(x.keys() == y.keys(), 'Workload settings or request sets differ')
    for row in (a, b):
        hashes = row.get('prefix_sha256')
        require(row['temperature'] == 0 and row['tokens'] == 64 and isinstance(hashes, list)
                and len(hashes) == 64 and hashes[-1] == row['output_sha256']
                and all(isinstance(h, str) and re.fullmatch('[a-f0-9]{64}', h) for h in hashes),
                'Incomplete greedy prefixes')
    results = {}
    for key, (prompt, output, counts) in x.items():
        require(prompt == y[key][0], 'Prompt changed')
        source, mode, length, _, temp, seed = key
        entry = results.setdefault(source, dict(rows=0, output_matches=0, counter_matches=0))
        entry['rows'] += 1
        entry['output_matches'] += int(output == y[key][1])
        entry['counter_matches'] += int(counts == y[key][2])
        if output != y[key][1] and 'first_mismatch' not in entry:
            entry['first_mismatch'] = dict(mode=mode, length=length, temperature=temp, seed=seed)
    return dict(greedy=pair(a, b), groups=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate)))
