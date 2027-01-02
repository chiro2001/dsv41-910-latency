import unittest

from ix_gaps import first_gaps, report


class GapTest(unittest.TestCase):
    def test_totals(self):
        rows = list(report(first_gaps()))
        self.assertEqual(len(rows), 8)
        for size, run, n, first, other, rest, full, total in rows:
            self.assertAlmostEqual(first + other + (n - 2) * rest, total, delta=.00005)
            self.assertAlmostEqual(n * full, total, delta=.00005)
            self.assertEqual(n, 88 if size == 1 else 86)
        before, after = rows[4:6]
        self.assertEqual((before[0], after[0]), (4, 4))
        self.assertGreater(after[-1], before[-1])
        self.assertLess(after[-3], before[-3])

    def test_missing_or_invalid(self):
        data = list(first_gaps())
        run, case, _ = data[0]
        for extra in ([], data[:2], [(run, case, 0)], [(run, case, 10**11)], [(run, 3, 1)]):
            with self.assertRaises(ValueError):
                list(report(data[1:] + extra))
