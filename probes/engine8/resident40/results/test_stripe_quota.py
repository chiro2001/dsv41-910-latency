import unittest

from compare import CASES
from stripe_quota import QUOTAS, analyze


class TestQuota(unittest.TestCase):
    def test_separate_comparisons(self):
        frames = {(2000 + i, seed, m, l): {k: (6000 - (k - 1994), 6100 + (k - 1994))
                  for k in [1965, *QUOTAS]} for i, seed in enumerate((79, 77, 78, 80))
                  for m, l in CASES}
        result = analyze(frames)
        self.assertEqual(result[1996]["gain"], [2] * 4)
        self.assertEqual(result[1996]["parent"], [31] * 4)
        self.assertEqual(result[1996]["worst"], [2, -2])
        self.assertEqual(result[1996]["wins"], 16)
        self.assertEqual(result[1999]["helper"], 192)
        del frames[2003, 80, "steady", 128][1994]
        with self.assertRaises(ValueError):
            analyze(frames)
