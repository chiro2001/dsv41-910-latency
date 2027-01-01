"""从逐请求标量复算八路引擎的保序查询分片快筛。"""
import csv
from itertools import groupby
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODES = ('control', 'check', 'on', 'control', 'on', 'on', 'control')
FIELDS = ('output', 'drafts', 'proposed', 'verified', 'accepted')


def load(name):
    with (HERE / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def require(valid, why):
    if not valid:
        raise ValueError(why)


def summarize(rows, native):
    reference = {int(r['input']): tuple(int(r[k]) for k in
                 ('output', 'drafts', 'draft_tokens', 'verified', 'accepted'))
                 for r in native if r['run'] == '3073' and r['sessions'] == '1'}
    seen = set()
    for run, group in groupby(rows, lambda r: int(r['run'])):
        batch = list(group)
        require(run not in seen and len(batch) in (7, 14), '重复或残缺的进程记录')
        seen.add(run)
        require(len({(r['peak_ratio'], r['free_mib']) for r in batch}) == 1, '进程内资源值不一致')
        peak, free = float(batch[0]['peak_ratio']), int(batch[0]['free_mib'])
        require(0 < peak <= 1.02 and free >= 1024, '进程显存约束')
        for i in range(0, len(batch), 7):
            length = 131072 if i == 0 else 524288
            trial = batch[i:i + 7]
            for j, (mode, r) in enumerate(zip(MODES, trial)):
                require((int(r['case']), int(r['input']), r['mode']) ==
                        (i + j + 4, length, mode), '长度或执行顺序')
                calls = 3 * (length // 2048)
                require(int(r['calls']) == calls and
                        int(r['custom_calls']) == (0 if mode == 'control' else calls), '分片覆盖')
                require(tuple(int(r[k]) for k in FIELDS) == reference[length], '原生投机计数')
                t, first, decode = (float(r[k]) for k in ('elapsed_s', 'ttft_ms', 'decode_s'))
                require(all(math.isfinite(x) and x > 0 for x in (t, first, decode))
                        and abs(t - first / 1000 - decode) < 0.02, '请求计时')
            # 前三个请求只用于验证、预热。后四个按相反顺序执行两对。
            a, b, c, d = trial[3:]
            def metrics(x, y):
                return (512 / (float(x['elapsed_s']) + float(y['elapsed_s'])),
                        (float(x['ttft_ms']) + float(y['ttft_ms'])) / 2,
                        (float(x['decode_s']) + float(y['decode_s'])) * 1000 / 510)
            base, candidate = metrics(a, d), metrics(b, c)
            pair = [float(x['elapsed_s']) / float(y['elapsed_s'])
                    for x, y in ((a, b), (d, c))]
            yield (run, length, *(round(v, 5) for v in (
                base[0], candidate[0], candidate[0] / base[0], *pair, base[1],
                candidate[1], candidate[1] / base[1], base[2], candidate[2])), peak, free)
    require(seen, '缺少记录')


if __name__ == '__main__':
    results = list(summarize(load('qli_calls.csv'), load('native_calls.csv')))
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow('run input control_tps on_tps ratio forward reverse control_ttft_ms on_ttft_ms '
               'ttft_ratio control_mean_tpot_ms on_mean_tpot_ms peak_ratio free_mib'.split())
    w.writerows(results)
