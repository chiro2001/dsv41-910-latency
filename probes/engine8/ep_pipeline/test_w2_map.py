import unittest

import numpy as np
from w2_map import delegate


class TestMap(unittest.TestCase):
    def test_bounds(self):
        x = np.full(36, 255, dtype=np.uint8)
        np.testing.assert_array_equal(delegate(x, 0), [65535]*36 + [0]*36)
        for n in (-1, 49, 1.0, True):
            self.assertRaises(ValueError, delegate, x, n)
        for bad in ([0]*36, [192]*36, [-1]*36, x.astype(float), x[:35]):
            self.assertRaises(ValueError, delegate, bad, 8)

    def test_repeated_expert_and_load(self):
        x = np.full(36, 255, dtype=np.int32)
        x[:6] = [0, 3, 5, 11, 48, 255]
        x[6:9] = [3, 0, 9]
        y = delegate(x, 8)
        np.testing.assert_array_equal(y[:9], [144, 147, 5, 11, 96, 65535, 147, 144, 9])
        self.assertEqual(y[36], (1 << 18) + (1 << 16) + 2)
        self.assertEqual(y[42], (1 << 18) + (1 << 16) + (3 << 8) + 5)
        self.assertEqual(y[43], (1 << 16) + 3)
        self.assertEqual(y[38], (5 << 8) + 1)
        self.assertEqual(y[40], 0)

    def test_inverse_and_handshake(self):
        rng = np.random.default_rng(812)
        x = np.array([rng.choice(384, 6, replace=False) for _ in range(192)]).reshape(-1, 36)
        for replicas in (0, 8, 24, 48):
            for base in (0, 2):
                lanes = []
                for rank in (base, base + 1):
                    local = np.where(x < 192, ((x//48)^rank)*48 + x%48, 255)
                    lanes.append(delegate(local, replicas))
                for left, right in zip(lanes, lanes[::-1]):
                    for j, (data, other) in enumerate(zip(left, right)):
                        pages = data[36:]
                        mine, peer = data[:36], other[:36]
                        valid = mine != 65535
                        np.testing.assert_array_equal(mine[valid]//96, (peer[valid]//96)^1)
                        np.testing.assert_array_equal(mine[valid]%96, peer[valid]%96)
                        np.testing.assert_array_equal(pages[::6] >> 17 & 1, other[36::6] >> 18 & 1)
                        for src, packed in enumerate(pages):
                            owner, eid = divmod(x[j, src], 48)
                            rank = base if left is lanes[0] else base + 1
                            if owner != rank:
                                self.assertEqual(packed & 0x1ffff, 0)
                                continue
                            remote = packed >> 16 & 1
                            keys = peer if remote else mine
                            ordered = np.argsort(keys, kind="stable")
                            self.assertGreater(packed & 255, 0)
                            self.assertEqual(ordered[(packed & 255)-1], src)
                            self.assertEqual(packed >> 8 & 255, eid)
                            self.assertEqual(keys[src], eid + 48*remote)
                            if remote:
                                self.assertLess(eid, replicas)
                                self.assertTrue(pages[src//6*6] & (1 << 18))
