import itertools
from pathlib import Path
import unittest

import history_window as h


class HistoryWindow(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual([h.opportunities(n) for n in h.SHAPES], [0, 6, 6, 5, 6, 6])
        for page in range(2, 20):
            self.assertEqual([h.opportunities(128 * page + i) for i in range(-1, 6)],
                             [6, 5, 2, 3, 4, 5, 6])

    def test_lower_bound(self):
        # 取跨页的任意递增位置。允许超过六的跳步可给出更保守的上限。
        for pos in itertools.combinations(range(252, 264), 4):
            self.assertGreaterEqual(sum(map(h.opportunities, pos)), h.envelope(128, 4, 135))
        with self.assertRaises(ValueError):
            h.envelope(128, 9, 10)

    def test_measurement_counts(self):
        expected = {(r, p): (n * 6 - 44, n * 6)
                    for r in (2005, 2006) for p, n in ((128, 159), (2048, 161))}
        self.assertEqual(h.coverage(Path(__file__).parent), expected)
