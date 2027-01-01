from pathlib import Path
import unittest

from owner_layout import ORDER, effects, load


class TestOwner(unittest.TestCase):
    def test_paired(self):
        rows = load(Path(__file__).resolve().parent)
        self.assertEqual(len(rows), 16)
        results = list(effects(rows))
        self.assertEqual([r[0] for r in results], ORDER[-12:])
        self.assertEqual(results[-1][6:8], (16, 16))
        self.assertLess(results[6][4], 0)
        self.assertGreater(results[7][4], 0)

    def test_sign_change(self):
        base = {n: (100, 101) for n in ORDER}
        base[2265] = (80, 90)
        rows = [{**base, 2315: (110, 111), 2316: (70, 72)} for _ in range(16)]
        results = list(effects(rows))
        self.assertEqual(results[-2][4:8], (-10, -10, 0, 0))
        self.assertEqual(results[-1][4:8], (10, 18, 16, 16))

    def test_load_rotation(self):
        import csv
        from latin_owner import balanced, ORDERS, SLOTS, SOURCES
        from latin import report

        root = Path(__file__).resolve().parent
        with (root / "latin-2331.csv").open() as f:
            saved = list(csv.reader(f))[1:]
        self.assertEqual(saved, [list(map(str, row)) for row in balanced(root)])
        with self.assertRaises(ValueError):
            list(report({}, ORDERS, SLOTS, SOURCES[:3] * 3))
