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

    def test_matching(self):
        from flat_pairs import control_for
        for b in range(2371, 2383, 3):
            for i in range(3):
                self.assertEqual(control_for(2383, b+i), b)
        with self.assertRaises(ValueError):
            control_for(2383, 2383)

    def test_frozen_vs_new_seeds(self):
        import csv
        from carry_panel import compare_predictions
        root = Path(__file__).resolve().parent
        with (root / "carry-2386.csv").open(newline="") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(rows, [list(map(str, r)) for r in compare_predictions(root)])
        self.assertEqual(len(rows), 32)
        self.assertEqual(sum(int(row[9]) for row in rows), 0)
