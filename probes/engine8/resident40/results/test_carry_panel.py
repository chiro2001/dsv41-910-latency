import unittest
from pathlib import Path

from carry_panel import bounds, review, table, FIELDS, prefetches


class TestPanel(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(len(set(prefetches())), 703)
        self.assertEqual(bounds(96)[-1][1], 512)
        self.assertEqual(bounds(120)[-2][1], 384)
        for n in (96, 120):
            with self.assertRaises(ValueError):
                bounds(n, 2)

    def test_scenarios(self):
        rows = table(Path(__file__).resolve().parent, "pressure-2382.csv", FIELDS)
        self.assertEqual(len(review(rows)), 4)
        for bad in (rows[:-1], rows+rows[:1], [dict(rows[0], cost50_us=-1), *rows[1:]]):
            with self.assertRaises(ValueError):
                review(bad)
