"""Score request replay against its own cold reference, with output and counter gates."""
import csv
import math
from memory import ROOT


def read():
    with (ROOT / 'suffix.csv').open(newline='') as f:
        rows = [{k: None if v == '' else float(v) if '.' in v else int(v)
                 for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows or [x['case'] for x in rows] != list(range(len(rows))):
        raise ValueError('unexpected ordering')
    for row in rows:
        verify(row, rows[row['reference']])
    return rows


def verify(row, ref):
    keys = ('input', 'output', 'temperature', 'seed', 'task', 'logprobs')
    if (row['reference'] != ref['case'] or ref['reference'] != ref['case']
            or ref['case'] > row['case'] or ref['cached'] or ref['suffix'] is not None
            or any(row[k] != ref[k] for k in keys)):
        raise ValueError('reference is not a matching cold run')
    if row['suffix'] is None:
        if row['cached'] != 0:
            raise ValueError('cold request has cache hits')
    elif (row['suffix'] < 128 or row['suffix'] % 128 or row['cached'] % 128
          or not 0 <= row['cached'] <= row['input'] - row['suffix']):
        raise ValueError('invalid cache hit length')
    aligned = all(row[k] == ref[k] for k in ('drafts', 'verified', 'accepted'))
    if (row['counts_match'] != int(aligned) or not 0 <= row['matching_start'] <= row['output']
            or not 0 <= row['accepted'] <= row['verified'] <= 5 * row['drafts']
            or not 0 < row['decode_s'] <= row['generate_s']
            or not math.isfinite(row['generate_s']) or row['ttft_ms'] <= 0
            or (row['first_logp_equal'] is not None) != bool(row['logprobs'])):
        raise ValueError('invalid measurements')
    if ref['case'] == row['case'] and row['matching_start'] != row['output']:
        raise ValueError('reference must match itself')


def matched(row):
    return (row['counts_match'] == 1 and row['matching_start'] == row['output']
            and row['first_logp_equal'] != 0)


def summary(rows):
    for suffix in sorted({r['suffix'] for r in rows if r['suffix'] is not None}):
        group = [r for r in rows if r['suffix'] == suffix and not r['logprobs']]
        if not group:
            continue
        ok = [r for r in group if matched(r) and r['cached'] == r['input'] - suffix]
        yield (suffix, len(ok), len(group), sorted({r['input'] for r in ok}),
               max((r['generate_s'] for r in ok), default=None))


if __name__ == '__main__':
    print('suffix matches trials matched_lengths slowest_match_s')
    for values in summary(read()):
        print(*values)
