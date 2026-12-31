"""组合收益的方向、重复批次权重和缺失单项。"""
import unittest
from interaction import CASES, interaction


class TestInteraction(unittest.TestCase):
    def setUp(self):
        self.frames = {}
        for run, seed, last in [(1, 77, 90), (2, 77, 92), (3, 79, 97)]:
            for mode, length in CASES:
                self.frames[run, seed, mode, length] = {
                    1: (100, 115), 2: (98, 112), 3: (97, 111), 4: (last, 106)
                }

    def test_seed_weight(self):
        # 种子 77 平均快 9，79 快 3。联合节省 6，超过单项之和 1。
        self.assertEqual(list(interaction(self.frames, 1, 2, 3, 4)),
                         [(m, l, 2, 2, 3, 6, 1, 9) for m, l in CASES])

    def test_one_missing(self):
        self.frames[2, 77, "mixed", 128].pop(3)
        with self.assertRaises(ValueError):
            list(interaction(self.frames, 1, 2, 3, 4))

    def test_not_a_pair(self):
        with self.assertRaises(ValueError):
            list(interaction(self.frames, 1, 2, 3, 2))

    def test_no_long_frame(self):
        del self.frames[3, 79, "steady", 2048]
        with self.assertRaises(ValueError):
            list(interaction(self.frames, 1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
