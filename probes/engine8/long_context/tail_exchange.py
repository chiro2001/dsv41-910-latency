"""八路合成 FFN 出口测试，先筛除位型不等价的通信路径。"""
import csv
import sys

from split_sweep import read, stats

CASES = (6, 5, 12, 10, 24, 20, 48, 40)
KEY = 'rows variant'.split()
ERRORS = 'output_diffs sum_diffs nonfinite'.split()
FIELDS = KEY + ['ranks', 'repeats'] + ERRORS + ['captured'] + [f'ns_{i}' for i in range(24)]
RESULT = KEY + ERRORS + 'base_us trial_us base_p95_us trial_p95_us paired_gain_us wins state'.split()


def report(rows):
    found = set()
    for row in rows:
        n, arm = (row[k] for k in KEY)
        if ((n, arm) in found or n not in CASES or arm not in ('tensor', 'scatter') or
                row['ranks'] != 8 or row['repeats'] != 12):
            raise ValueError('形状、分支、采样次数或参与路数有误')
        found.add((n, arm))
        errors = [row[k] for k in ERRORS]
        times = [row[f'ns_{i}'] for i in range(24)]
        # 每个候选在三组输入上各执行两遍。RS 的共享分量每行只核对一次。
        count = n*5120*6
        if (min(errors) < 0 or max(errors) > count*8 or
                (arm == 'scatter' and errors[1] > count)):
            raise ValueError('错误数超过核对范围')
        if any(errors):
            if row['captured'] or any(times):
                raise ValueError('有位差时禁止计时')
            yield [n, arm, *errors, *(['']*6), 'different']
            continue
        if row['captured'] != 1:
            raise ValueError('缺少图回放检查')
        a, b, p, q, g, wins = stats(times)
        ok = a > b and p > q and g > 0 and wins >= 5
        yield [n, arm, *errors, *(round(t/1000, 4) for t in (a, b, p, q, g)), wins,
               'local' if ok else 'omit']
    if found != {(n, arm) for n in CASES for arm in ('tensor', 'scatter')}:
        raise ValueError('未覆盖全部组合')


if __name__ == '__main__':
    table = list(report(read('tail_exchange.csv', FIELDS)))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(RESULT)
    out.writerows(table)
