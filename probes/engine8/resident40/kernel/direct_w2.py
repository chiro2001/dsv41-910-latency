"""T6 的八路 W2 参考实现。物理行按专家排序，归约仍按原选择顺序。"""

from dataclasses import dataclass

import numpy as np

from probes.engine8.gather_boundary.cases import bf16, fp32


@dataclass(frozen=True)
class Task:
    cube: int
    expert: int
    row: int
    hits: int
    column: int

    @property
    def owner(self):
        return self.expert // 48


def plan(experts, *, rotate=True):
    """返回按原选择排列的行号、按物理行排列的标签、按发射次序排列的任务。"""
    if (not isinstance(experts, np.ndarray) or experts.shape != (6, 6)
            or experts.dtype.kind not in "iu" or np.any(experts < 0) or np.any(experts >= 384)
            or np.any(np.diff(np.sort(experts, axis=1), axis=1) == 0)):
        raise ValueError("每个位置必须选择六个不同的全局专家")
    flat = experts.ravel().astype(np.int32)
    order = np.argsort(flat, kind="stable")
    rows = np.empty(36, dtype=np.int32)
    rows[order] = np.arange(36)
    ids, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
    tags = np.repeat((ids << 8) | counts, counts).astype(np.int32)

    # 比较两个四路组的独立专家数，旋转任务列表不改变输出地址。
    split = int(np.count_nonzero(ids < 192))
    groups = list(zip(ids.tolist(), starts.tolist(), counts.tolist()))
    if rotate and split * 2 > len(groups):
        groups = groups[split:] + groups[:split]
    tasks = [Task((2 * i + j) % 24, expert, row, hits, 320 * j)
             for i, (expert, row, hits) in enumerate(groups) for j in range(2)]
    return rows.reshape(6, 6), tags, tasks


def check_activations(tasks, markers, generation):
    """从实际读取的 owner 核对每一行的 (代次, 行号, 专家号)。"""
    if not isinstance(markers, np.ndarray) or markers.shape != (8, 36, 3) or markers.dtype.kind not in "iu":
        raise ValueError("激活标记应有八路，每路 36 行")
    for task in tasks:
        for row in range(task.row, task.row + task.hits):
            if tuple(markers[task.owner, row]) != (generation, row, task.expert):
                raise ValueError(f"激活标记不符，来源 {task.owner}，行 {row}")


def _array(value, shape, dtype):
    if not (isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype):
        raise ValueError(f"预期 {shape} 的 {np.dtype(dtype)} 数组")
    if not np.isfinite(fp32(value) if dtype == np.uint16 else value).all():
        raise ValueError("只支持有限输入")


def merge(experts, scores, raw, bias, scale, shared):
    """计算一个 640 列分片，返回六行 BF16 位型。raw、scale 使用全局排序后的行号。"""
    rows, _, _ = plan(experts)
    _array(scores, (6, 6), np.float32)
    _array(raw, (36, 2, 640), np.float16)
    _array(bias, (384, 640), np.float32)
    _array(scale, (36,), np.float32)
    _array(shared, (8, 6, 640), np.uint16)
    weights = fp32(bf16(scores))
    sums = np.zeros((8, 6, 640), dtype=np.float32)
    for t in range(6):
        for j in range(6):
            row = rows[t, j]
            expert = int(experts[t, j])
            high, low = raw[row].astype(np.float32)
            value = (high * 16 + low + bias[expert]) * scale[row]
            sums[expert // 48, t] += fp32(bf16(value)) * weights[t, j]
    # 每次跨路相加前均读回已舍入的 BF16。一次 float32 全量求和会改变结果。
    tree = bf16(fp32(shared) + fp32(bf16(sums)))
    while tree.shape[0] > 1:
        tree = bf16(fp32(tree[::2]) + fp32(tree[1::2]))
    return tree[0]
