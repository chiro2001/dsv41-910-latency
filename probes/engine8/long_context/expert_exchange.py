"""真实解码帧的分派与合并。公开记录只含差异数，原生输入在引擎侧核对。"""
import csv
from collections import Counter
import sys

import numpy as np

from memory import ROOT

KEYS = 'sessions frame experts same_routes'.split()
COLUMNS = ('routes outputs reordered ties unresolved rows '
           'quant_ratio quant_div quant_mul quant_rd quant_rm quant_normalized quant_device '
           'scale_div scale_mul scale_inv scale_device '
           'diff_seq diff_fma diff_reverse diff_by_rank diff_by_expert diff_tree '
           'diff_bf_weight diff_bf_product diff_local diff_bf_local').split()
SUMMARY = ['scope', 'pairs', *COLUMNS]


def quantize(x):
    """输入为 BF16 值精确展开的 FP32 行。只覆盖非零、有限且无上下溢的行。"""
    if x.dtype != np.float32 or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('激活应为有限的二维 FP32 数组')
    if (x.view(np.uint32) & 65535).any():
        raise ValueError('输入须先经过 BF16 边界')
    peak = np.max(np.abs(x), axis=1)
    if not (peak > 0).all():
        raise ValueError('未覆盖零行')
    with np.errstate(over='raise', under='raise', invalid='raise'):
        gain = np.float32(127.) / peak
        return np.rint(x * gain[:, None]).astype(np.int8), np.float32(1.) / gain


def expand(bits):
    if bits.dtype != np.uint16:
        raise ValueError('BF16 按无符号 16 位输入')
    return (bits.astype(np.uint32) << 16).view(np.float32)


def fold(values, weights):
    """values 为按原 Top-K 槽排列的 W2 返回。末轴为隐藏维，返回 BF16 位型。"""
    if (values.ndim != 3 or weights.shape != values.shape[:2] or weights.dtype != np.float32
            or values.shape[1] not in (3, 6) or not np.isfinite(weights).all()):
        raise ValueError('返回形状或权重不符合约定')
    y = np.zeros(values.shape[::2], dtype=np.float32)
    for j in range(values.shape[1]):
        term = expand(values[:, j]) * weights[:, j, None]
        y += term
    if not np.isfinite(y).all():
        raise ValueError('合并产生非有限结果')
    u = y.view(np.uint32)
    return ((u + np.uint32(32767) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def read():
    with (ROOT / 'expert_exchange.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != KEYS + COLUMNS:
            raise ValueError('列不符')
        for row in reader:
            yield {k: int(v) for k, v in row.items()}


def summary(rows):
    expected = {(b, f, e) for b in (1, 2, 4, 8) for f in (2, 3) for e in (48, 16)}
    groups = {name: Counter() for name in ('all', 'matched', 'different')}
    for row in rows:
        if (row.keys() != set(KEYS + COLUMNS)
                or any(type(v) is not int or v < 0 for v in row.values())):
            raise ValueError('字段或计数非法')
        b, f, e, matched = (row[k] for k in KEYS)
        if (b, f, e) not in expected or matched not in (0, 1):
            raise ValueError('未识别的帧或重复记录')
        expected.remove((b, f, e))
        layers, tokens, k = (40, 6, 6) if e == 48 else (3, 5, 3)
        inputs = b * layers * tokens
        if (row['routes'], row['outputs']) != (inputs*k, inputs*5120):
            raise ValueError('有效行数或输出列数不符')
        for col in COLUMNS[2:]:
            total = row['routes']
            if col.startswith('quant_'):
                total *= 5120
            if col.startswith('diff_'):
                total = row['outputs']
            if row[col] > total:
                raise ValueError('差异超出检查范围')
        if any(row[c] for c in ('reordered', 'ties', 'unresolved', 'rows',
                                'quant_ratio', 'scale_inv', 'diff_seq')):
            raise ValueError('分组顺序、分派数值或合并结果不符')
        for key in ('all', 'matched' if matched else 'different'):
            groups[key].update({col: row[col] for col in COLUMNS})
            groups[key]['pairs'] += 1
    if expected:
        raise ValueError('缺少会话、帧或模型')
    for kind, counts in groups.items():
        yield [kind, *(counts[col] for col in SUMMARY[1:])]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(SUMMARY)
    writer.writerows(summary(read()))
