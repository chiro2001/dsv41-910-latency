import unittest

from compare import CASES
from placement import effects, summarize


class TestPlacement(unittest.TestCase):
    def test_cancellation(self):
        x = effects(100, 90, 130, 115)
        self.assertEqual(x, dict(placement=-30, prefetch=15, total=-15, interaction=5))
        with self.assertRaises(ValueError):
            effects(1, float("nan"), 2, 3)

    def test_matching(self):
        frames = {}
        pairs = {0: (1, 2), 448: (3, 4)}
        for run, seed in [(1, 77), (2, 77), (3, 79)]:
            for mode, length in CASES:
                times = [100, 90, 130, 115 if seed == 77 else 135]
                frames[run, seed, mode, length] = {j: (x, x+10) for j, x in enumerate(times, 1)}
        x = summarize(frames, pairs)["positions"][448]
        self.assertEqual(x["prefetch"]["average"], [5]*4)
        self.assertEqual(x["prefetch"]["worst"], [-5, -5])
        self.assertEqual(x["interaction"]["p95"], [-5]*4)
        with self.assertRaises(ValueError):
            summarize(frames, {0: (1, 2), 448: (2, 4)})
        del frames[1, 77, "steady", 128][2]
        with self.assertRaises(ValueError):
            summarize(frames, pairs)
        del frames[1, 77, "steady", 128]
        with self.assertRaises(ValueError):
            summarize(frames, pairs)
