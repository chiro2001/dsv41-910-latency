"""从真实冷批的最慢首 token 耗时，算出达到吞吐目标所需的最低改进。"""
import csv
import math
import sys
import cold_matrix


def budget(seconds, ttft, target=1.30):
    if (not all(map(math.isfinite, (seconds, ttft, target)))
            or not 0 < ttft <= seconds or target <= 1):
        raise ValueError("invalid time or target")
    deadline = seconds / target
    # 任何单请求的首 token 耗时都不能大于整批墙钟。
    # 即使末尾生成免费，最慢的首 token 也必须落在新预算内。
    return deadline, seconds / ttft, max(0., ttft - deadline)


def rows():
    batch = cold_matrix.matrix()
    header = next(batch)
    yield ("run", "case", "input", "sessions", "max_batch_s", "speedup_ceiling_fixed_max_ttft",
           "min_required_max_ttft_drop_s")
    for record in batch:
        point = dict(zip(header, record, strict=True))
        values = budget(point['generate_s'], point['max_ttft_s'])
        yield (*record[:4], *(round(v, 5) for v in values))


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(rows())
