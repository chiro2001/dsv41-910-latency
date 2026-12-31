"""验证真实批次、独立种子等权和缺少对照的边界。"""
from pathlib import Path
import unittest

from compare import CASES, compare, select


class CompareTests(unittest.TestCase):
    def test_weight_seeds_equally(self):
        frames = {}
        for run, seed, gain in [(1, 77, 2), (2, 77, 4), (3, 78, -1)]:
            for mode, length in CASES:
                frames[run, seed, mode, length] = {8: (10, 12), 9: (10-gain, 11-gain)}
        seeds, gains, worst = compare(frames, 8, 9)
        self.assertEqual(seeds, [77, 78])
        self.assertEqual(gains, [1]*4 + [2]*4)
        self.assertEqual(worst, [-1, 0])
        with self.assertRaises(ValueError):
            compare(frames, 10, 9)
        del frames[3, 78, "steady", 2048]
        with self.assertRaises(ValueError):
            compare(frames, 8, 9)

    def test_saved_results(self):
        frames = select(Path(__file__).resolve().parent, [1188, 1197, 1206])
        seeds, gains, worst = compare(frames, 1030, 1186)
        self.assertEqual(seeds, [77, 78, 79, 80])
        self.assertEqual([round(x, 2) for x in gains], [
            23.76, 22.11, 27.25, 21.69, 21.03, 22.50, 27.65, 19.51,
        ])
        self.assertEqual([round(x, 2) for x in worst], [9.55, 6.39])
        self.assertLess(compare(frames, 1030, 1195)[2][1], 0)
        with self.assertRaises(ValueError):
            compare(frames, 1030, 1188)


if __name__ == "__main__":
    unittest.main()
