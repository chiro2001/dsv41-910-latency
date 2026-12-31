"""使用 CANN 算子仿真器检查合成输入，单进程显式生成各 rank 的数据。"""
import argparse
from contextlib import ExitStack
import ctypes as C
import json
import os
from pathlib import Path

import numpy as np

from cases import (OUTPUTS, contributions, equal, ffn, rank_sum, roll_buffers,
                   roll_inputs, verify)
from native import DEFAULT, PTR, consumer, producer


class Device:
    def __init__(self, soc, cleanup):
        self.cleanup = cleanup
        self.acl = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL | os.RTLD_LAZY)
        self.call("rtSetSocVersion", soc.encode())
        self.call("aclInit", None)
        cleanup.callback(self.call, "aclFinalize")
        self.call("aclrtSetDevice", 0)
        cleanup.callback(self.call, "aclrtResetDevice", 0)
        self.stream = PTR()
        self.call("aclrtCreateStream", C.byref(self.stream))
        cleanup.callback(self.call, "aclrtDestroyStream", self.stream)

    def call(self, key, *args):
        code = getattr(self.acl, key)(*args)
        if code:
            self.acl.aclGetRecentErrMsg.restype = C.c_char_p
            raise RuntimeError(key, code, self.acl.aclGetRecentErrMsg())

    def upload(self, x):
        if not x.flags.c_contiguous:
            raise ValueError(x.shape)
        device = PTR()
        size = C.c_size_t(x.nbytes)
        self.call("aclrtMalloc", C.byref(device), size, 2)
        self.cleanup.callback(self.call, "aclrtFree", device)
        self.call("aclrtMemcpy", device, size, PTR(x.ctypes.data), size, 1)
        return device

    def download(self, device, x):
        size = C.c_size_t(x.nbytes)
        self.call("aclrtMemcpy", PTR(x.ctypes.data), size, device, size, 2)

    def run(self, kernel):
        kernel(self.stream)
        self.call("aclrtSynchronizeStream", self.stream)


def check(d, build, n, world, case, seed, rank):
    if case in ("ep", "tp"):
        # 仿真一个 rank 的收尾，其余分片以同一公式在 CPU 生成。
        src, expected = ffn(n, rank, case, seed)
        y = np.full_like(expected, 17)
        local = d.upload(y)
        d.run(producer(build, n, case, [d.upload(a) for a in src], local))
        d.download(local, y)
        equal("FFN 收尾", expected, y)
        parts = np.stack([y if r == rank else ffn(n, r, case, seed)[1] for r in range(world)])
    else:
        parts = contributions(n, world, case, seed)
    total = rank_sum(parts)
    inputs = roll_inputs(n, seed, case == "round")
    fixed = {i: d.upload(x) for i, x in inputs.items()}

    def project(x, ranks, poison):
        buffers = roll_buffers(n, poison)
        ptrs = {i: d.upload(a) for i, a in buffers.items()}
        d.run(consumer(build, n, ranks, {**fixed, **ptrs, 0: d.upload(x)}))
        for i in OUTPUTS:
            d.download(ptrs[i], buffers[i])
        return buffers

    reference = project(total, 1, 13)
    candidate = project(parts, world, 47)
    if case == "round":
        equal("求和舍入", np.repeat(total[:, None], 4, axis=1), candidate[9])
    return verify(inputs, reference, candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=DEFAULT)
    parser.add_argument("--soc", required=True)
    parser.add_argument("--tokens", type=int, choices=(5, 6), required=True)
    parser.add_argument("--world", type=int, choices=(2, 8), required=True)
    parser.add_argument("--case", choices=("random", "zero", "round", "tp", "ep"), required=True)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--rank", type=int, default=0)
    a = parser.parse_args()
    if not 0 <= a.rank < a.world:
        parser.error("rank 超出范围")
    with ExitStack() as stack:
        count = check(Device(a.soc, stack), a.build, a.tokens, a.world, a.case, a.seed, a.rank)
    print(json.dumps(dict(simulated=True, soc=a.soc, tokens=a.tokens, world=a.world, case=a.case,
                          rank=a.rank, seed=a.seed, outputs=len(OUTPUTS), elements=count, different=0)))


if __name__ == "__main__":
    main()
