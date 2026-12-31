import unittest

from compare import CASES
from factor import analyze, coefficients


class FactorTests(unittest.TestCase):
    def setUp(self):
        self.builds = list(range(8))
        self.frames = {}
        for run, seed, x in [(1, 77, 1), (2, 77, 3), (3, 78, 6), (4, 79, 7)]:
            for mode, length in CASES:
                self.frames[run, seed, mode, length] = {
                    b: (100 - b - x*(b == 7), 110 - 2*b) for b in self.builds
                }

    def test_reconstruction(self):
        self.assertEqual(coefficients([50, 49, 48, 45]), [0, 1, 2, 2])
        self.assertEqual(coefficients([50, 49, 48, 45, 46, 45, 44, 39]), [0, 1, 2, 2, 4, 0, 0, 2])

    def test_per_seed(self):
        rows = list(analyze(self.frames, self.builds))
        self.assertEqual(len(rows), 56)
        for _, _, field, mask, count, avg, lo, hi in rows:
            self.assertEqual(count, 3)
            if mask == 7:
                self.assertEqual((avg, lo, hi), (0, 0, 0) if field else (5, 4, 6.5))
            elif mask in (1, 2, 4):
                self.assertEqual(avg, mask * (1 + field))
            else:
                self.assertEqual(avg, 0)

    def test_invalid_design(self):
        for invalid in ([], [2], [0, 0], self.builds[:-1], self.builds + [15]):
            with self.assertRaises(ValueError):
                list(analyze(self.frames, invalid))
        del self.frames[next(iter(self.frames))][3]
        with self.assertRaises(ValueError):
            list(analyze(self.frames, self.builds))

    def test_missing_seed(self):
        del self.frames[3, 78, "mixed", 128]
        with self.assertRaises(ValueError):
            list(analyze(self.frames, self.builds))
