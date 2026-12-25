"""BF16 packing for short projection experiments.

W has logical shape [groups, K, N] and is never rounded or rescaled. Layout
'nz' names the physical order of a CANN FRACTAL_NZ BF16 matrix. Layout
'fractal' places the same 16x16 blocks in the order touched by one Cube tile.
The functions in this file are usable with CPU PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Tile:
    layout: str
    bn: int
    bk: int
    unroll: int = 0

    @classmethod
    def parse(cls, spec):
        if spec.startswith("asc:"):
            if __package__:
                from .asc910 import AscTile
            else:
                from asc910 import AscTile
            return AscTile.parse(spec)
        name, dims = spec.split(":", 1)
        return cls(name, *map(int, dims.split("x")))

    def __post_init__(self):
        if self.layout not in ("nk", "kn", "nz", "blocked", "fractal", "split"):
            raise ValueError(self.layout)
        if self.layout == "split":
            if not 4 <= self.bn <= 64 or self.bk not in (128, 256, 512) or self.unroll not in (1, 2, 4):
                raise ValueError("split expects groups of 4..64 output tiles and explicit unroll")
            return
        if self.bn not in (32, 64, 128, 256) or self.bk not in (128, 256, 512, 1024):
            raise ValueError("Use 16-aligned power-of-two tile dimensions")
        if self.unroll not in (0, 1, 2, 4, 8):
            raise ValueError("Unroll can be 0 (padding to 16 rows), 1, 2, 4 or 8")
        if self.bn * self.bk > 65536:
            raise ValueError("Avoid tiles exceeding 128 KiB in BF16")

    @property
    def spec(self):
        return f"{self.layout}:{self.bn}x{self.bk}" + (f"x{self.unroll}" if self.unroll else "")

    def pack(self, w):
        g, k, n = w.shape
        bn, bk = self.bn, self.bk
        if self.layout == "split":
            if n % 16 or n < bn * 16 or k % (bk * self.unroll) or w.dtype != torch.bfloat16:
                raise ValueError((w.shape, w.dtype, self.spec))
            return w.transpose(1, 2).contiguous().transpose(1, 2)
        if k % (bk * max(1, self.unroll)) or n % bn or w.dtype != torch.bfloat16:
            raise ValueError((w.shape, w.dtype, self.spec))
        if self.layout == "kn":
            return w.contiguous()
        if self.layout == "nk":
            return w.transpose(1, 2).contiguous().transpose(1, 2)
        if self.layout == "blocked":
            # [G, N/BN, K/BK, BN, BK]
            return w.reshape(g, k // bk, bk, n // bn, bn).permute(0, 3, 1, 4, 2).contiguous()
        if self.layout == "nz":
            # [G, N/16, K/16, 16, 16]
            return w.reshape(g, k // 16, 16, n // 16, 16).permute(0, 3, 1, 2, 4).contiguous()
        # [G, N/BN, K/BK, BN/16, BK/16, 16, 16]
        return w.reshape(g, k // bk, bk // 16, 16, n // bn, bn // 16, 16).permute(
            0, 4, 1, 5, 2, 3, 6).contiguous()

    def unpack(self, p):
        # Test-only inverse. No runtime unpacking in a graph.
        if self.layout in ("kn", "nk", "split"):
            return p
        if self.layout == "blocked":
            g, nt, kt, bn, bk = p.shape
            return p.permute(0, 2, 4, 1, 3).reshape(g, kt * bk, nt * bn)
        if self.layout == "nz":
            g, nt, kt, _, _ = p.shape
            return p.permute(0, 2, 3, 1, 4).reshape(g, kt * 16, nt * 16)
        g, nt, kt, _, _, _, _ = p.shape
        return p.permute(0, 2, 4, 5, 1, 3, 6).reshape(g, kt * self.bk, nt * self.bn)

    def read_cpu(self, p, i, j, h, k, n):
        """Read the same tile as the kernel from the flat packed buffer."""
        bn, bk = self.bn, self.bk
        if self.layout == "split":
            q, r = divmod(n // 16, bn)
            start = (j * q + min(j, r)) * 16
            stop = start + (q + int(j < r)) * 16
            block = p.transpose(1, 2).view(-1, k)[i*n + start:i*n + stop]
            return block[:, h * bk:(h + 1) * bk].t()
        oid = i * (n // bn) + j
        if self.layout == "nk":
            return p.transpose(1, 2).view(-1, k)[oid * bn:(oid + 1) * bn, h * bk:(h + 1) * bk].t()
        if self.layout == "kn":
            return p[i, h * bk:(h + 1) * bk, j * bn:(j + 1) * bn]
        if self.layout == "blocked":
            return p.view(-1, k // bk, bn, bk)[oid, h].t()
        if self.layout == "fractal":
            tile = p.view(-1, k // bk, bn // 16, bk // 16, 16, 16)[oid, h]
        else:
            tile = p.view(-1, bn // 16, k // 16, 16, 16)[oid, :, h * bk // 16:(h + 1) * bk // 16]
        return tile.permute(1, 2, 0, 3).reshape(bk, bn)

    def run(self, x, packed, n):
        if __package__:
            from .tile_kernel910 import project
        else:
            from tile_kernel910 import project
        return project(x, packed, n, self)


A_SPECS = ("native", "nz", "nk:64x512", "nk:128x256", "nk:64x1024", "nk:64x512x1", "nk:64x512x2", "nk:64x512x4",
           "split:5x128x1", "split:6x128x1", "split:6x256x1", "split:12x256x1",
           "kn:128x256", "blocked:64x512", "blocked:128x256", "blocked:64x1024", "blocked:64x512x1", "blocked:64x512x2",
           "fractal:64x512", "fractal:128x256", "fractal:64x512x1", "nz:64x512", "nz:128x256")
B_SPECS = ("native", "nz", "nk:128x256", "nk:128x256x2", "blocked:128x256", "fractal:128x256")


def verify_cpu(groups=4):
    torch.set_num_threads(2)
    torch.manual_seed(1214)
    total = 0
    for rows, k, n, specs in ((groups, 4096, 1024, A_SPECS), (1, groups * 1024, 5120, B_SPECS)):
        x = torch.randn(rows, n, k, dtype=torch.bfloat16).transpose(1, 2)
        if rows != 1:
            x = x.contiguous()
        for spec in specs:
            if ":" not in spec:
                continue
            tile = Tile.parse(spec)
            p = tile.pack(x)
            assert torch.equal(tile.unpack(p), x)
            for i in range(rows):
                offset = 0
                for j in range(tile.bn if tile.layout == "split" else n // tile.bn):
                    for h in range(k // tile.bk):
                        got = tile.read_cpu(p, i, j, h, k, n)
                        expected = x[i, h * tile.bk:(h + 1) * tile.bk, offset:offset + got.shape[1]]
                        assert torch.equal(got, expected), (spec, i, j, h)
                        total += 1
                    offset += got.shape[1]
                assert offset == n
            del p
    print(f"PASS {total} BF16 tiles, groups={groups}", flush=True)
