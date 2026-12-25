"""Experimental TP2 Wo_A BF16 kernel. Build with 'bash build_asc_queue.sh && bash build_asc910.sh' first.

The device path calls a precompiled CANN kernel on the current NPU stream.
The independent CPU test imports neither torch_npu nor the device library.
"""
from __future__ import annotations

import ctypes as ct
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SIZE = (4, 4096, 1024)
PARTS = ((0, 4, 176), (704, 2, 160))


@lru_cache(None)
def _load(tag):
    lib = ct.CDLL(str(ROOT / "tmp" / ("woa_" + tag + ".so")))
    fn = lib.lx_woa910_launch
    fn.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint32)
    fn.restype = None
    if os.getenv("LX_WO_ASC_QUEUE", "1") == "0":
        return lib, fn, None
    queue = ct.CDLL(str(ROOT / "tmp" / "woa_queue.so")).lx_woa_queue
    queue.argtypes = fn.argtypes
    queue.restype = ct.c_char_p
    return lib, fn, queue


@dataclass(frozen=True)
class AscTile:
    chunk: int = 256
    stages: int = 4
    no_l2: int = 0
    nk: int = 0
    layout = "asc"

    def __post_init__(self):
        if (self.chunk not in (128, 256, 512) or not 2 <= self.stages <= 8
                or self.chunk * self.stages > 1024 or self.no_l2 not in (0, 1)
                or self.nk not in (0, 1)):
            raise ValueError(self.tag)

    @classmethod
    def parse(cls, name):
        if not name.startswith("asc:"):
            raise ValueError(name)
        return cls(*map(int, name[4:].split("x")))

    @property
    def tag(self):
        return f"{self.chunk}x{self.stages}x{self.no_l2}x{self.nk}"

    def pack(self, w):
        if w.shape != SIZE or w.dtype != torch.bfloat16:
            raise ValueError((w.shape, w.dtype))
        if w.device.type == "npu":
            _load(self.tag)
        if self.nk:
            return w.transpose(1, 2).contiguous().transpose(1, 2)
        # Each W-column stripe is a contiguous [256, W, 16] NZ panel.
        pieces = []
        for first, count, width in PARTS:
            p = w[..., first:first + count * width].reshape(4, 256, 16, count, width)
            pieces.append(p.permute(0, 3, 1, 4, 2).contiguous().view(4, -1))
        return torch.cat(pieces, dim=1).view(SIZE)

    def unpack(self, packed):
        if self.nk:
            return packed.contiguous()
        flat = packed.view(4, -1)
        pieces = []
        for first, count, width in PARTS:
            p = flat[:, first * 4096:(first + count * width) * 4096]
            p = p.reshape(4, count, 256, width, 16).permute(0, 2, 4, 1, 3)
            pieces.append(p.contiguous().view(4, 4096, count * width))
        return torch.cat(pieces, dim=-1)

    def run(self, x, packed, n):
        if (x.shape[0] not in (4, 5, 6) or x.shape[1:] != (4, 4096)
                or x.dtype != torch.bfloat16 or x.device.type != "npu"
                or not x.is_contiguous() or n != 1024 or packed.shape != SIZE
                or packed.device != x.device or packed.dtype != x.dtype
                or not (packed.transpose(1, 2) if self.nk else packed).is_contiguous()):
            raise ValueError("asc Wo_A expects ND BF16 TP2 activations and prepacked weights")
        y = x.new_empty((x.size(0), 4, n))
        _, fn, queue = _load(self.tag)
        if queue is None:
            stream = torch.npu.current_stream(x.device).npu_stream
            fn(stream, x.data_ptr(), packed.data_ptr(), y.data_ptr(), x.size(0))
        else:
            error = queue(fn, x.data_ptr(), packed.data_ptr(), y.data_ptr(), x.size(0))
            if error:
                raise RuntimeError(error.decode())
        return y


def check_cpu(spec, rows, simulator):
    import subprocess
    from tempfile import TemporaryDirectory

    torch.manual_seed(1214)
    torch.set_num_threads(2)
    cfg = AscTile.parse(spec)
    # Small integer operands make the FP32 sum exact for the full K.
    w = torch.randint(-2, 3, SIZE).to(torch.bfloat16)
    packed = cfg.pack(w)
    assert torch.equal(cfg.unpack(packed), w)
    flat = (packed.transpose(1, 2) if cfg.nk else packed).view(4, -1)
    count = 0
    for j in range(6):
        width = 176 if j < 4 else 160
        col = min(j, 4) * 176 + max(0, j - 4) * 160
        p = flat[:, col * 4096:(col + width) * 4096]
        if cfg.nk:
            actual = p.view(4, width, 4096).transpose(1, 2)
        else:
            actual = p.reshape(4, 256, width, 16).transpose(2, 3).reshape(4, 4096, width)
        assert torch.equal(actual, w[:, :, col:col + width])
        count += actual.numel()
    assert count == w.numel()
    print("PASS", cfg.tag, "weights", count, flush=True)
    if not simulator:
        return
    tmp = ROOT / "tmp"
    exe = tmp / f"cpu{cfg.chunk}_{cfg.stages}_{cfg.nk}" / "woa_cpu"
    with TemporaryDirectory(dir=tmp) as directory:
        px, pw, py = [Path(directory) / name for name in ("x", "w", "y")]
        flat.view(torch.int16).numpy().tofile(pw)
        for t in rows:
            x = torch.randint(-2, 3, (t, 4, 4096)).to(torch.bfloat16)
            x.view(torch.int16).numpy().tofile(px)
            ref = torch.einsum("tgk,gkn->tgn", x.float(), w.float()).to(torch.bfloat16)
            subprocess.run([exe, str(t), px, pw, py], check=True, cwd=directory)
            y = torch.from_file(str(py), size=t * 4 * 1024, dtype=torch.bfloat16).view_as(ref)
            diff = (ref != y).sum().item()
            print("CPUDEBUG", cfg.tag, t, "diff", diff, "/", y.numel(), flush=True)
            if diff:
                bad = torch.nonzero(y != ref)
                raise AssertionError([(i.tolist(), y[tuple(i)].item(), ref[tuple(i)].item())
                                      for i in bad[:8]])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default="asc:256x4")
    p.add_argument("--rows", default="6,5,4")
    p.add_argument("--simulator", action="store_true")
    a = p.parse_args()
    check_cpu(a.spec, list(map(int, a.rows.split(","))), a.simulator)
