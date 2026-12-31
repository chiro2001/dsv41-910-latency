"""T6 联合头到 T5 的 CPU 回放协议。BF16 一律使用 uint16 原始位。"""
import numpy as np


def bf16(x, shape):
    if not isinstance(x, np.ndarray) or x.dtype != np.uint16 or x.shape != shape:
        raise ValueError(f"需要 BF16 原始位，形状为 {shape}")
    return x


def take_rows(local, full, indices):
    """按动态顺序复制两张独立的 logits 表，含负索引和重复行。"""
    bf16(local, (6, 16160))
    bf16(full, (6, 129280))
    if indices.shape != (6,) or indices.dtype not in (np.int32, np.int64):
        raise ValueError("需要六个 int32 或 int64 行号")
    if not all(x.flags.c_contiguous for x in (local, full, indices)):
        raise ValueError("需要连续输入")
    if np.any((indices < -6) | (indices >= 6)):
        raise IndexError("T6 行号越界")
    return local[indices], full[indices]


def _views(aux):
    if len(aux) != 3:
        raise ValueError("需要三层辅助状态")
    for x in aux:
        bf16(x[:6], (6, 5120))
    return tuple((x.ctypes.data, x.strides) for x in aux)


def _stage(aux):
    return np.concatenate([x[:6] for x in aux], axis=1)


def project(staged, local_proj, all_gather, norm, wkv):
    """调用原数值算子，保留各 BF16 舍入点和一次按列汇集。"""
    shard = bf16(local_proj(bf16(staged, (6, 15360))), (6, 640))
    hidden = bf16(all_gather(shard), (6, 5120))
    context = bf16(norm(hidden), (6, 5120))
    return context, bf16(wkv(context), (6, 1536))


def _pair(outputs):
    context, kv = outputs
    return bf16(context, (6, 5120)), bf16(kv, (6, 1536))


class ContextHandoff:
    """按路维护单个在途投影。submit 返回句柄，join 等待该句柄并返回两个张量。"""

    def __init__(self, submit, join):
        self.submit = submit
        self.join = join
        self.pending = None
        self.issued = self.full = self.prefill = self.kv_only = 0
        self._writing = False

    def _idle(self):
        if self.pending is not None or self._writing:
            raise ValueError("上轮上下文尚未消费完毕")

    def after_gather(self, epoch, aux):
        """联合头的原汇集完成之后调用。保留输入引用，防止提前复用内存。"""
        self._idle()
        if type(epoch) is not int or epoch != self.issued + 1:
            raise ValueError("联合头代次不连续")
        key = _views(aux)
        staged = _stage(aux)
        self.pending = key, tuple(aux), staged, self.submit(staged)
        self.issued += 1

    def stage_prefill(self, original_stage, graph_rows):
        """原准备函数负责预填充的切片和填充，仅有 T5 图时投影。"""
        self._idle()
        if graph_rows not in (0, 6):
            raise ValueError("预填充图行数异常")
        staged = original_stage()
        if not graph_rows:
            return None
        pair = _pair(self.join(self.submit(bf16(staged, (6, 15360)))))
        self.prefill += 1
        return pair

    def consume(self, epoch, aux, valid_rows, graph_rows, *, original=None):
        """六行有效输入可对应零行图。此时必须提供原路径，返回值只用于 KV 写回。"""
        if self.pending is None or self._writing or epoch != self.issued:
            raise ValueError("代次错误或重复消费")
        key, _, staged, ticket = self.pending
        if valid_rows != 6 or graph_rows not in (0, 6) or key != _views(aux):
            raise ValueError("行数、地址或步幅变化")
        if not graph_rows and original is None:
            raise ValueError("末步需要原始上下文与 WKV 投影")
        early = _pair(self.join(ticket))
        if not np.array_equal(staged, _stage(aux)):
            raise ValueError("辅助状态发生逐位变化")
        if original is not None:
            reference = _pair(original(aux))
            for name, x, y in zip(("上下文", "WKV"), early, reference):
                if not np.array_equal(x, y):
                    raise ValueError(f"{name}逐位不一致")
        self.pending = None
        if graph_rows:
            self.full += 1
            return early
        self._writing = True
        self._original = reference
        return None

    def write_last(self, positions, slot_table, layer_groups, store):
        """由原 KV 算子执行归一化、RoPE 和写回，保留位置和每层的原槽位。"""
        if not self._writing:
            raise ValueError("没有待写入的末步 KV")
        if (positions.ndim != 1 or positions.size < 6 or slot_table.ndim != 2 or
                slot_table.shape[1] < 6 or len(layer_groups) != 3 or
                any(not 0 <= i < len(slot_table) for i in layer_groups)):
            raise ValueError("位置或分层槽表异常")
        slots = tuple(slot_table[i, :6] for i in layer_groups)
        store(*self._original, positions[:6], slots)
        self._original = None
        self._writing = False
        self.kv_only += 1

    def verify(self, joint, t5, prefill, *, proof=None, embed=True):
        self._idle()
        if (joint != self.issued or joint != self.full + self.kv_only or
                prefill != self.prefill or t5 != self.full + prefill):
            raise ValueError("投影、草稿图或末步 KV 代次异常")
        if proof is not None:
            total = t5 + self.kv_only
            expected = [0, 0, 0, joint, total, total, total, 0,
                        t5 if embed else 0, self.kv_only, self.kv_only]
            if list(proof) != expected:
                raise ValueError("逐位差异或设备检查覆盖不足")
