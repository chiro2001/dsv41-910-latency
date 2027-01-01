"""复核冷请求的成对计时，分别显示均值、顺序敏感性和请求约束。"""
import csv
from statistics import mean, median
from collections import defaultdict
import sys
from compact_compare import HERE, FIELDS, normalize, require, validate
from compact_latency import request_metrics
import compact_compare, front_compare, cache_compare, long_pair, scatter_compare

SOURCES = {'compact': compact_compare, 'front': front_compare, 'cache': cache_compare,
           'long': long_pair, 'scatter': scatter_compare}
HEADER = ('run input sessions candidate requests native_tps tps ratio forward reverse '
          'gap_ms ttft_median_ratio ttft_p95_ratio tpot_p95_ratio peak_ratio free_mib '
          'min_common_ms constraints directional').split()


def load(name):
    with (HERE / (name + '.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def generate(tag):
    runs = load(tag + '_runs')
    requests = load(tag + '_requests')
    source = SOURCES[tag]
    proof = source.compare(runs) if source is compact_compare else source.compare(runs, requests)
    require(list(proof), '原复核结果为空')
    yield from screen(runs, requests)


def screen(runs, requests):
    segments = defaultdict(list)
    seen = set()
    for raw in runs:
        r = normalize({k: raw[k] for k in FIELDS})
        ident = r['run'], r['case']
        require(ident not in seen, '计时批号重复')
        seen.add(ident)
        length = int(raw.get('input', 131072))
        require(length in (131072, 524288) and r['sessions'] in (1, 2, 4, 8), '范围不符')
        segments[r['run'], length, r['sessions']].append(r)
    by_case = defaultdict(list)
    for row in requests:
        by_case[int(row['run']), int(row['case'])].append(row)
    require(seen and set(by_case) == seen, '请求和计时不配对')
    for (n, length, b), group in segments.items():
        labels = [r['candidate'] for r in group[1:len(group)//2]]
        require(labels and len(set(labels)) == len(labels) and 'baseline' not in labels, '候选名重复或为空')
        validate(group, b, labels, group[0]['case'])
        queries = [q for r in group for q in by_case[n, r['case']]]
        stats = {line[2]: line for line in request_metrics(group, queries)}
        a, d = group[0]['elapsed_s'], group[-1]['elapsed_s']
        base = mean((a, d))

        def latency(arm):
            vals = [q for r in group if r['candidate'] == arm for q in by_case[n, r['case']]]
            require(len(vals) == 2*b <= 16, '成对请求数')
            ttft = [float(q['ttft_ms']) for q in vals]
            # 每臂至多 16 个请求，最近秩 P95 就是最大值。TPOT 分母同为 255。
            return median(ttft), max(ttft), max(float(q['decode_ms']) for q in vals)

        ref = latency('baseline')
        for label in labels:
            x, y = [r for r in group if r['candidate'] == label]
            u, v = x['elapsed_s'], y['elapsed_s']
            cand = mean((u, v))
            t50, t95, p95 = stats[label][-3:]
            # 门槛直接比较请求时长，输出的比值只用于显示。
            constraints = all(f <= scale * g for f, g, scale
                              in zip(latency(label), ref, (1.05, 1.05, 1.0), strict=True))
            values = (256*b/base, 256*b/cand, base/cand, a/u, d/v, (cand-base/1.30)*1000,
                      t50, t95, p95, x['peak_ratio'])
            yield [n, length, b, label, 2*b, *(round(s, 7) for s in values), x['free_mib'],
                   min(x['common_ms'], y['common_ms']), int(constraints), int(a/u >= 1.30 and d/v >= 1.30)]


if __name__ == '__main__':
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(HEADER)
    for tag in SOURCES:
        w.writerows(generate(tag))
