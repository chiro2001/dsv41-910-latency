"""CPU-only tests for K traversal, grouping and padding. Requires PyTorch."""
import unittest

import torch

from wkv import BLOCKS, GROUPS, K, N, decode_orders, pack, runs


class Tests(unittest.TestCase):
    def test_order(self):
        orders = [(i % GROUPS, 1 if i % 2 else -1) for i in range(BLOCKS)]
        x = torch.zeros((BLOCKS, 16, 96))
        for i, (k, d) in enumerate(orders):
            x[i, :, k * 4] = 96
            x[i, :, ((k + d) % GROUPS) * 4] = 92
        table = x.reshape(N, 96)
        self.assertEqual(decode_orders(table), orders)
        x[0, 1, 3] = 1
        with self.assertRaises(ValueError):
            decode_orders(table)
        x[0].zero_()
        with self.assertRaises(ValueError):
            decode_orders(table)

    def test_invalid_orders(self):
        for bad in ([], [(0, 1)] * (BLOCKS - 1), [(24, 1)] * BLOCKS, [(0, 0)] * BLOCKS):
            with self.assertRaises(ValueError):
                runs(bad)

    def test_roundtrip(self):
        orders = [(23, 1)] * 3 + [(0, -1)] * 7 + [(15, 1)] * (BLOCKS - 10)
        gen = torch.Generator().manual_seed(6851)
        w = torch.randint(-127, 128, (N, K), dtype=torch.int8, generator=gen).bfloat16()
        packed, meta = pack(w, orders)
        pos = 0
        for tile, (col, width, start, direction) in zip(packed, meta.tolist(), strict=True):
            self.assertEqual(pos, col)
            self.assertIn(width, (16, 32, 48, 64))
            self.assertEqual(tile[:, :, width//16:].count_nonzero().item(), 0)
            for j in range(GROUPS):
                orig = (start + direction * j) % GROUPS
                got = tile[j, :, :width//16].permute(1, 2, 0, 3).reshape(width, 256)
                self.assertTrue(torch.equal(got, w[col:col+width, orig*256:(orig+1)*256]))
            pos += width
        self.assertEqual(pos, N)


if __name__ == '__main__':
    unittest.main()
