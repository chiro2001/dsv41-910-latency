import unittest

import numpy as np

from cycle_bounds import align, closure, span


def example():
    offsets = np.arange(8, dtype=np.int64) * 10_000
    v = np.zeros((8, 36, 16), dtype=np.int64)
    f = np.zeros((8, 24, 16), dtype=np.int64)
    f[..., 15] = 1
    for j in range(8):
        f[j, :, 3] = 100_000 + 100 * j - offsets[j]
        for b in range(24):
            for d in range(7):
                i = (j + 7 - (b % 7 + d) % 7) % 8
                f[j, b, 5 + d] = 100_000 + 100 * i + 800 + d - offsets[j]
        for row in range(36):
            p = j ^ (row % 8)
            if p < 4:
                v[j, row, 13] = p + 1
                v[j, row, 5] = 90_000 - offsets[j]
                v[j, row, [14, 15, 8]] = 90_000 + np.arange(1, 4) - offsets[j]
    return v, f, offsets


class TestCycleBounds(unittest.TestCase):
    def test_wrap(self):
        v, f, o = example()
        u = align(v, f, False)
        np.testing.assert_array_equal(u, o[None, :] - o[:, None] + 800 * (1 - np.eye(8)))

    def test_act(self):
        v, f, o = example()
        u = align(v, f)
        for j in range(8):
            for p in (1, 2, 3):
                self.assertEqual(u[j, j ^ p], o[j ^ p] - o[j] + p)

    def test_extrema(self):
        v, f, o = example()
        u = align(v, f)
        t = 100_000 + np.arange(8) * 2000 - o
        lo, hi, sure = span(t, u)
        self.assertLessEqual(lo, 14000)
        self.assertGreaterEqual(hi, 14000)
        self.assertEqual(np.flatnonzero(sure).tolist(), [7])
        self.assertFalse(span(100_000 - o, u)[2].any())

    def test_batch(self):
        v, f, o = example()
        u = align(np.tile(v, (2, 3, 1, 1, 1)), np.tile(f, (2, 3, 1, 1, 1)))
        rng = np.random.default_rng(17)
        times = rng.integers(100_000, 120_000, (2, 3, 8), dtype=np.int64)
        lo, hi, sure = span(times - o, u)
        exact = np.ptp(times, axis=-1)
        self.assertTrue(np.all((lo <= exact) & (exact <= hi)))
        self.assertFalse(np.any(sure & (times < times.max(-1, keepdims=True))))

    def test_bad_signal(self):
        v, f, _ = example()
        f[1, 0, 15] = 0
        with self.assertRaises(ValueError):
            align(v, f)
        f[1, 0, 15] = 1
        v[1, 0, 13] = 0
        with self.assertRaises(ValueError):
            align(v, f)

    def test_negative_cycle(self):
        with self.assertRaisesRegex(ValueError, "负环"):
            closure(np.array([[0, -2, 4], [3, 0, -2], [1, 3, 0]], dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
