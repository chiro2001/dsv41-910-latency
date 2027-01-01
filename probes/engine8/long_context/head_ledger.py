"""逐段比较同一串行序列的两种分块，输出首个变化区间。只在内存保留摘要。"""
from hashlib import sha256


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Checkpoints:
    """每个命名检查点分别按逻辑行写入，遍历所有列。

    两轮之间可以改变分块大小、交错不同检查点的写入次序。每轮结束调用
    seal，第一轮存储各区间的摘要，第二轮返回发生变化的区间起始行。
    输入由调用方确保为连续且等宽的原始字节，dtype 和 shape 描述每行
    的实际类型和维度。摘要相同仅作定位依据。检查失败请丢弃当前实例。
    """
    def __init__(self, names, rows=4096, tile=128):
        self.names = tuple(names)
        self.rows, self.tile = rows, tile
        require(type(rows) is int and type(tile) is int and 0 < tile <= rows
                and len(set(self.names)) == len(self.names) > 0
                and rows % tile == 0, '检查点或块长错误')
        self.bank = {}
        self.meta = {}
        self.checking = False
        self.finished = False
        self.cursor = dict.fromkeys(self.names, 0)
        self.diff = {}
        self.bytes = 0

    def put(self, key, start, count, dtype, shape, buf):
        require(not self.finished and type(count) is int and type(start) is int
                and key in self.cursor and self.cursor[key] == start
                and 0 < count <= self.rows - start and count % self.tile == 0, '位置缺失、重叠或越界')
        data = memoryview(buf).cast('B')
        size = len(data)
        require(size >= count and size % count == 0, '数据长度不符')
        stride = size // count
        meta = (dtype, tuple(shape), stride)
        require(self.meta.setdefault(key, meta) == meta, '行布局变化')
        for i in range(0, count, self.tile):
            k = (key, start + i)
            val = sha256(data[i * stride:(i + self.tile) * stride]).digest()
            if self.checking:
                if self.bank.pop(k) != val:
                    self.diff.setdefault(key, []).append(start + i)
            else:
                self.bank[k] = val
        self.cursor[key] += count
        self.bytes += size

    def seal(self):
        require(not self.finished and all(n == self.rows for n in self.cursor.values()), '缺少检查点')
        if self.checking:
            require(not self.bank and self.total == self.bytes, '留存了无对应数据的区段')
            self.finished = True
        else:
            self.total = self.bytes
            self.cursor = dict.fromkeys(self.names, 0)
            self.checking = True
        self.bytes = 0
        return dict(stages=len(self.names), tiles=len(self.names) * self.rows // self.tile,
                    checked_bytes=self.total, retained=len(self.bank),
                    changed={k:self.diff[k] for k in self.names if k in self.diff})
