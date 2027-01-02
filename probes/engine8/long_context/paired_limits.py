"""把八路正式运行的 1M 冷热边界与同一轮的 128K 热请求按实验号关联。"""
import csv
import sys

from memory import ROOT
from stream_rates import TARGET, load, rates


LIMIT = 1 << 20
PAIRS = {256: (3201, 3220), 1024: (3218, 3223)}
FIELDS = ('run case limit input requested sent cached returns drafts proposed verified accepted '
          'paired preemptions rejected_sizes min_free_mib peak_growth_ppm').split()
COLUMNS = ('output native mixed edge_total paired_edges sessions target_tps '
           'native_min_tps mixed_min_tps native_joint_min_tps mixed_joint_min_tps '
           'min_free_mib peak_growth_ppm both_rates_met').split()


def read(name='paired_limits.csv'):
    with (ROOT/name).open(newline='') as f:
        records = csv.DictReader(f)
        if records.fieldnames != FIELDS:
            raise ValueError('容量字段不一致')
        for row in records:
            yield {k: int(v) for k, v in row.items()}


def boundary(rows, pairs=PAIRS):
    found = {}
    for r in rows:
        run, k = r['run'], r['requested']
        key = run, r['case']
        if (set(r) != set(FIELDS) or key in found or run not in pairs.get(k, ()) or
                any(type(v) is not int for v in r.values())):
            raise ValueError('未知或重复的实验')
        native, _ = pairs[k]
        cold = {256: 14, 1024: 13}[k]
        if r['case'] not in (cold, cold+1) or r['cached'] != (0 if r['case'] == cold else LIMIT-k-128):
            raise ValueError('缺少对应的冷热请求')
        if (r['limit'] != LIMIT or r['sent'] != k or r['input'] + k != LIMIT or
                r['paired'] != 1 or r['preemptions'] or r['rejected_sizes'] != 2):
            raise ValueError('上下文上限、实际发出、配对或超限检查失败')
        if (r['min_free_mib'] < 1024 or r['peak_growth_ppm'] > 20000 or
                (run == native and r['peak_growth_ppm'] != 0) or r['peak_growth_ppm'] <= -1000000):
            raise ValueError('显存筛选失败')
        if not (0 < r['drafts'] < r['returns'] <= k and
                0 <= r['accepted'] <= r['verified'] <= r['proposed'] == r['drafts']*5 and
                0 <= r['returns']+r['accepted']-k <= 5):
            raise ValueError('末端投机与实发数量不符')
        found[key] = r
    for k, (native, mixed) in pairs.items():
        cases = {256: (14, 15), 1024: (13, 14)}[k]
        for run in (native, mixed):
            if any((run, i) not in found for i in cases):
                raise ValueError('必须覆盖同轮的两个边界请求')
            if len({(found[run, i]['min_free_mib'], found[run, i]['peak_growth_ppm']) for i in cases}) != 1:
                raise ValueError('全程显存峰值应一致')
        for i in cases:
            if any(found[native, i][f] != found[mixed, i][f] for f in FIELDS[1:-2]):
                raise ValueError('原生与接管的边界记录不匹配')
    return found


def report(rows, streams, pairs=PAIRS):
    bounds = boundary(rows, pairs)
    for k, (native, mixed) in pairs.items():
        data = [s for s in streams(k) if s.run in (native, mixed)]
        if any(s.limit != LIMIT or s.output != k for s in data):
            raise ValueError('性能测量更改了上下文上限或输出长度')
        rates_by_run = list(rates(data))
        def signature(run):
            return sorted((s.case, s.sessions, s.position, s.intervals, s.joint_tokens,
                           s.joint_intervals, s.batch_accepted) for s in data if s.run == run)
        if signature(native) != signature(mixed):
            raise ValueError('逐流返回或投机计数不匹配')
        mem = bounds[mixed, 14]
        for b, target in TARGET.items():
            def slow(run, col):
                values = [r[col] for r in rates_by_run if r[0] == run and r[2] == b]
                if len(values) != b:
                    raise ValueError('会话数量不完整')
                return min(values)
            speeds = [slow(run, column) for column in (5, 6) for run in (native, mixed)]
            # 阈值用原始整数计数，避免将略低于目标的速率四舍五入为达标。
            def reached(pos):
                points = [s for s in data if s.run == mixed and s.sessions == b and s.position == pos]
                return (2*(k-1)*10**9 >= target*sum(s.elapsed_ns for s in points) and
                        sum(s.joint_tokens for s in points)*10**9 >= target*sum(s.joint_ns for s in points))
            yield [k, native, mixed, LIMIT, 2, b, target, *speeds, mem['min_free_mib'],
                   mem['peak_growth_ppm'], int(all(reached(p) for p in range(1, b+1)))]


if __name__ == '__main__':
    values = list(report(read(), load))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(COLUMNS)
    out.writerows(values)
