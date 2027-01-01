"""将小批通信策略和本地专家计算的变化分开比较。"""
import csv
import math
import sys
from memory import ROOT

SPEC = ('drafts', 'proposed', 'verified', 'accepted')
SHAPES = ((128, 0), (131072, 0), (131072, 130944), (131072, 130944),
          (524288, 0), (524288, 524160))
ARMS = (3066, 3081, 3082)


def read():
    with (ROOT / 'ep_requests.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            yield {k: float(v) if k in ('ttft_ms', 'decode_s', 'batch_s') else int(v)
                   for k, v in row.items()}


def compare(records):
    table = {}
    prompts = {}
    for r in records:
        key = r['run'], r['case']
        i = r['case']
        if key in table or r['run'] not in ARMS or not 0 <= i < len(SHAPES):
            raise ValueError('duplicated or unexpected call')
        if ((r['input'], r['cached']) != SHAPES[i] or r['output'] != (256 if i else 64)
                or min(r['input_group'], r['output_group']) < 1
                or prompts.setdefault(r['input'], r['input_group']) != r['input_group']):
            raise ValueError('mismatched request')
        if (r['drafts'] < 1 or r['proposed'] != 5 * r['drafts']
                or not 0 <= r['accepted'] <= r['verified'] <= r['proposed']):
            raise ValueError('invalid speculative counters')
        if (not all(math.isfinite(r[k]) and r[k] > 0 for k in ('ttft_ms', 'decode_s', 'batch_s'))
                or r['ttft_ms'] / 1000 + r['decode_s'] > r['batch_s'] + .001):
            raise ValueError('invalid time bounds')
        table[key] = r
    if len(table) != len(ARMS) * len(SHAPES) or len(set(prompts.values())) != len(prompts):
        raise ValueError('incomplete or ambiguous controls')
    yield ('control', 'candidate', 'case', 'input', 'cached', 'output_match',
           'counts_match', 'control_decode_s', 'candidate_decode_s',
           'matched_decode_speedup', 'matched_batch_speedup')
    for a, b in zip(ARMS, ARMS[1:]):
        for i, (length, cached) in enumerate(SHAPES):
            ref, trial = table[a, i], table[b, i]
            match = ref['output_group'] == trial['output_group']
            counts = all(ref[k] == trial[k] for k in SPEC)
            ratios = (None, None)
            if match and counts:
                ratios = tuple(round(ref[k] / trial[k], 5) for k in ('decode_s', 'batch_s'))
            yield (a, b, i, length, cached, int(match), int(counts),
                   ref['decode_s'], trial['decode_s'], *ratios)


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(compare(read()))
