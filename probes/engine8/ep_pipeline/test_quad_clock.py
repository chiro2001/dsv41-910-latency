"""四路核内时标的边界和坏数据测试。"""
import unittest

import numpy as np

from quad_clock import inspect_lane, summarize


class ClockTest(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((2, 40, 38, 72, 3), dtype=np.int64)
        for ring, left, right, start, end in [
            (0, 0, 24, 1, 40), (1, 0, 36, 40, 70), (0, 24, 46, 71, 500),
            (0, 46, 48, 272, 600), (0, 60, 66, 10, 50),
            (0, 66, 68, 70, 250), (0, 68, 72, 100, 501), (1, 36, 60, 600, 700),
        ]:
            part = self.data[ring, :, :, left:right]
            part[:, 0, :, 0] = 15
            part[:, 1:16, :, 0] = np.arange(1, 16)[None, :, None]
            offset = np.arange(40)[:, None, None] * 1000
            part[:, 1:16, :, 1] = offset + start
            part[:, 1:16, :, 2] = offset + end

    def inspect(self):
        return inspect_lane(self.data, (7, 8), 24)

    def test_counts(self):
        metrics = self.inspect()
        result = summarize([metrics])
        self.assertEqual(result["samples"], 120)
        self.assertEqual(result["p95"], 201)
        self.assertEqual(result["before_gap"], {22: 120})
        self.assertEqual(result["across_shared_cube_end"], 120)
        self.assertEqual(result["shared_later"], 0)
        self.assertEqual(summarize([metrics], 201)["late"], 0)

    def test_checks_discarded_frame(self):
        self.data[0, 0, 1, 67, 0] += 1
        self.assertRaises(ValueError, self.inspect)

    def test_wrong_grid(self):
        self.assertRaises(ValueError, inspect_lane, self.data, (7, 8), 22)

    def test_merge_too_early(self):
        self.data[0, 0, 3, 68, 2] = 601
        self.assertRaises(ValueError, self.inspect)

    def test_layer_overlap(self):
        self.data[1, 1, 1, 59, 2] = 2002
        self.assertRaises(ValueError, self.inspect)

    def test_empty_slot(self):
        self.data[0, 0, 1, 47, 1] = 0
        self.assertRaises(ValueError, self.inspect)


if __name__ == "__main__":
    unittest.main()
