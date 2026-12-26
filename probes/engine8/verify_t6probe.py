"""Reconcile dummy T6 W1 and draft sampler probes with the native shard records."""
import json
import math
from pathlib import Path
from statistics import median

from verify import ADD_DQ, read, operators

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 't6probe'


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def check_sampler():
    results = records(ARCHIVE / 'biascheck.jsonl')
    bf, fp, i64, i32 = ('torch.' + s for s in ('bfloat16', 'float32', 'int64', 'int32'))
    assert [(r['dtype'], r['positions'], r['cache'], r['index_dtype'],
             r['rows'], r['pad']) for r in results] == [
                 (bf, i64, bf, i64, 1, 0), (bf, i64, fp, i64, 1, 0),
                 (bf, i64, fp, i32, 4, 32), (fp, i64, fp, i32, 4, 32),
                 (bf, i32, fp, i32, 4, 32)]
    for row in results:
        assert row['eager'] == 12 and row['replay'] == 96 and row['repeats'] == 32
        assert row['seed'] == 170101 and row['steps'] == 5 and row['vocab'] == 129280
        assert len(row['us']) == 2
        for times in row['us']:
            assert len(times) == 92 and all(math.isfinite(v) and v > 0 for v in times)
        assert row['medians'] == list(map(median, row['us']))
        print('T5 bias', row['dtype'], row['cache'], row['index_dtype'],
              'rows', row['rows'], 'us', *(round(v, 3) for v in row['medians']))


def check_run(path, physical, native=False):
    if native:
        tag, extras = 'native', ''
    else:
        tag, extras = ADD_DQ, 'meta910,engram910,scan910,dynamic910'
    digests, stats = read(path, physical, tag, extras, reject=True)
    data = records(path)
    counters = [r['counters'] for r in data if r['kind'] == 'timing']
    assert len(digests) == 7 and len(counters) == 6
    return (digests, counters), stats


def check_trace(long):
    suffix = 'Lkernels.csv' if long else 'kernels.csv'
    paired = operators.summarize(ARCHIVE / ('mix2x' + suffix))
    old = operators.summarize(ROOT / ('tpaddrej2' + suffix))
    for info in (paired, old):
        assert info['cycles'] >= 6 and info['fixed_order']
        assert info['stage_map'] == 'T6K5-boundary-v1'
        assert abs(sum(info['stage_cycle_ms'].values()) - info['device_cycle_ms']) < 1e-5
        calls = {r['op']: r['calls_per_step'] for r in info['by_name']}
        assert calls['hcom_allReduce'] == 88 and calls['lxr_categorical_finalize_1k'] == 1
        name = 'lx_nz_resident' if info is paired else 'lx_nz8_up'
        assert sum(v for k, v in calls.items() if name in k) == 40
        if info is paired:
            assert calls['lxr_bias_categorical_prepare_mass'] == calls['lxr_bias_categorical_sample_1k'] == 5
            assert 'lxr_categorical_sample_1k' not in calls and 'categorical_prepare_mass' not in calls
    assert old['records_per_cycle'] - paired['records_per_cycle'] == 25
    print('TP8 probe', 2048 if long else 128, 'old/new tasks',
          old['records_per_cycle'], paired['records_per_cycle'], 'draft sampling ms',
          *(round(t['stage_cycle_ms']['draft_sample'], 5) for t in (old, paired)))


def main():
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    check_sampler()
    for physical, tags in [(1, ['baseNew1', 'res1', 'baseNew2', 'res2', 'mbias1']),
                           (2, ['base2r', 'mix2r', 'mix2x'])]:
        reference, _ = check_run(ROOT / f'tprej{physical}.jsonl', physical, native=True)
        for tag in tags:
            path = ARCHIVE / (tag + '.jsonl')
            if tag == 'mix2x':
                cfg = records(path)[0]
                assert cfg['resident_w1'] and cfg['draft_bias']
                assert all(s['bias_steps'] == list(range(5)) for s in cfg['shards'])
            print('Checking', tag)
            actual, stats = check_run(path, physical)
            assert actual == reference, tag
    for long in (False, True):
        check_trace(long)


if __name__ == '__main__':
    main()
