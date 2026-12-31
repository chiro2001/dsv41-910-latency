"""确保缺种子、尾部回退与重复批次不会掩盖实测风险。"""
import unittest
from screen import CASES, screen


class TestScreen(unittest.TestCase):
    def setUp(self):
        self.frames = {}
        for n, s, x in [(1, 77, 10), (2, 77, 12), (3, 78, 3)]:
            for mode, length in CASES:
                row = {1: (100, 120), 2: (100-x, 120-x),
                       3: (95, 119), 4: (90, 121 if n == 1 else 95)}
                if n != 3:
                    row[5] = (70, 90)
                self.frames[n, s, mode, length] = row

    def test_frontier(self):
        reports = screen(self.frames, 1, {77, 78})
        self.assertEqual([r["build"] for r in reports], [2, 3, 4, 5])
        self.assertEqual(reports[0]["floor"], 7)
        self.assertEqual(reports[0]["worst"], [3, 3])
        # 构建 3 最差帧均值更高，构建 2 最弱条件下的平均收益更高。
        self.assertEqual([r["frontier"] for r in reports], [True, True, False, False])
        self.assertFalse(reports[2]["clean"])
        self.assertFalse(reports[3]["complete"])

    def test_domination(self):
        for row in self.frames.values():
            row[3] = (99, 119)
        reports = screen(self.frames, 1, {77, 78}, shared=True)
        self.assertEqual([r["build"] for r in reports if r["frontier"]], [2])
        self.assertNotIn(5, [r["build"] for r in reports])

    def test_missing_frame(self):
        self.frames[1, 77, "mixed", 128].pop(2)
        with self.assertRaises(ValueError):
            screen(self.frames, 1, {77, 78})

    def test_missing_base(self):
        self.frames[3, 78, "steady", 2048].pop(1)
        with self.assertRaises(ValueError):
            screen(self.frames, 1, {77, 78})


if __name__ == "__main__":
    unittest.main()
