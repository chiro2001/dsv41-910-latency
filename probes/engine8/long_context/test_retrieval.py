import unittest

from retrieval import FIELDS, SIZES, summary


def fixture():
    for n in SIZES:
        for v in (0, 1):
            for q, pos in enumerate((n//20, n//2, 19*n//20)):
                yield dict(zip(FIELDS, (n, v, q, pos, n-128 if q else 0, 256, 51,
                                       50, 250, 250, 205, 1, 1, 1, 0), strict=True))


class Paired(unittest.TestCase):
    def test_score(self):
        rows = list(fixture())
        self.assertEqual(list(summary(rows))[-1], (1048320, 256, 1048576, 6, 6, 6, 6, 1, 1, 1))
        rows[-1].update(native_hit=0, mixed_hit=0)
        self.assertEqual(list(summary(rows))[-1][4:], (5, 5, 6, 1, 1, 0))

    def test_wrong_pairs(self):
        for key in ('offset', 'cached', 'sent', 'paired', 'proposed', 'mixed_hit', 'preemptions'):
            rows = list(fixture())
            rows[2][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(summary(rows))
        rows = list(fixture())
        for invalid in (rows[:-1], rows + [rows[-1]]):
            with self.assertRaises(ValueError):
                list(summary(invalid))
