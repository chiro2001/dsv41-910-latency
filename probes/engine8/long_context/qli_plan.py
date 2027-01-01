"""A3 预填充 QLI 分行诊断。只划分查询，保留所有因果可见键。"""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

CHUNKS = (2048, 3072, 4096)
TP = 8
CANDIDATES = 2048
TOPK = 512
POST_ROWS = 1024
WIDTH = 128
HEADS = 32
MAX_CONTEXT = 525440


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Slice:
    first: int
    stop: int
    ratio: int
    keys: int
    residual: int

    @property
    def rows(self):
        return self.stop - self.first

    def visible(self, i):
        """i 使用原批行号，按本片独立的压缩键长及余数重建逐行上界。"""
        require(self.first <= i < self.stop, '查询越界')
        return (self.keys * self.ratio + self.residual - self.rows + i - self.first + 1) // self.ratio


def segment(past, first, stop, ratio):
    require(type(past) is int and 0 <= past and 0 <= first < stop and past + stop <= MAX_CONTEXT
            and ratio in (1, 2), '长度或压缩率不合法')
    keys, residual = divmod(past + stop, ratio)
    return Slice(first, stop, ratio, keys, residual)


def split(past, rows, ratio, ranks=TP):
    require(rows in CHUNKS and ranks in (1, TP), '仅允许固定快测行数和完整或八路分片')
    size = rows // ranks
    return tuple(segment(past, i, i + size, ratio) for i in range(0, rows, size))


def post_ranges(n):
    require(n in CHUNKS, '后处理行数不支持')
    return tuple((i, i + POST_ROWS) for i in range(0, n, POST_ROWS))


def work(past, n, ratio):
    """逐行可见键数求和，不含硬件对齐和剪枝。"""
    def integral(x):
        return x * (x + 1) // 2 if ratio == 1 else x * x // 4
    segment(past, 0, n, ratio)
    return integral(past + n) - integral(past)


def gathered_bytes(n, ratio):
    """每路需接收的逻辑数据字节。仅传原始 TopK，C1 另传候选块与候选长度。"""
    require(n in CHUNKS and ratio in (1, 2), '不支持的形状')
    width = TOPK + (CANDIDATES + 1 if ratio == 1 else 0)
    return n // TP * (TP - 1) * width * 4


def eligible(total, rows, limit):
    """只筛选调度层面满足一次纯预填充的步骤；实际张量仍须在 worker 复核。"""
    if len(rows) != 1 or total not in CHUNKS:
        return False
    _, past, n, drafts = rows[0]
    return total == n and drafts == 0 and past >= 0 and past + n <= limit <= MAX_CONTEXT


def budget(length, steps):
    """从调度序列量化可覆盖部分，每请求输出一次，拒绝前缀命中与跨会话拼接。"""
    totals = [0, 0]
    split_work = [0, 0]
    received = [0, 0]
    eligible_rows = rows = 0
    covered = {}
    for total, entries in steps:
        require(sum(n for _, _, n, _ in entries) == total and len({r[0] for r in entries}) == len(entries),
                '调度计数错误或请求重复')
        ok = eligible(total, entries, length)
        for request, past, n, draft in entries:
            require(n > 0 and 0 <= draft <= min(n, 5) and 0 <= past, '非法调度段')
            if past >= length:
                require(covered.get(request) == length, '尚未完成预填充')
                continue
            require(past == covered.get(request, 0), '存在缓存命中、预填充跳跃或重放')
            count = min(n, length - past)
            covered[request] = past + count
            rows += count
            eligible_rows += count * ok
            for ratio, layers in ((2, 3), (1, 1)):
                cost = layers * work(past, count, ratio)
                totals[ratio - 1] += cost
                if ok:
                    split_work[ratio - 1] += cost
                    received[ratio - 1] += layers * gathered_bytes(n, ratio)
    require(covered and all(v == length for v in covered.values()), '预填充未完整覆盖')
    return [length, len(covered), rows, eligible_rows, *totals, *split_work, *received]


def planned(length, chunk):
    require(chunk in CHUNKS, '未知步长')
    return [[min(chunk, length - past), [[0, past, min(chunk, length - past), 0]]]
            for past in range(0, length, chunk)]


def table(progress=None):
    yield ['source', 'case', 'chunk', 'input', 'batch', 'prompt_rows', 'eligible_rows',
           'full_c1_pairs', 'c2_pairs', 'eligible_full_c1_pairs', 'eligible_c2_pairs', 'full_c1_receive_B', 'c2_receive_B']
    if progress is not None:
        starts = {}
        with Path(progress).open() as src:
            for line in src:
                row = json.loads(line)
                if row['event'] == 'seal':
                    begin = starts[row['case']]
                    values = budget(begin['prompt'], row['steps'])
                    require(begin['batch'] == values[1], '调度请求数不足')
                    yield ['schedule', row['case'], row['limit'], *values]
                elif row['event'] == 'begin':
                    starts[row['case']] = row
        return
    for length in (131072, 524288):
        for chunk in CHUNKS:
            yield ['single_plan', '-', chunk, *budget(length, planned(length, chunk))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--progress', help='可选，读取包含 begin 与 seal 事件的调度快测记录')
    args = parser.parse_args()
    csv.writer(sys.stdout, lineterminator='\n').writerows(table(args.progress))
