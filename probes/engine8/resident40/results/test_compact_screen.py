from pathlib import Path
import unittest

from compact_screen import ARMS, CONTROL, forecast, assess
from flat_pairs import indexed


class Compact(unittest.TestCase):
    def test_subset(self):
        root = Path(__file__).resolve().parent
        full = indexed(root, 2526)
        copy = {k: {b: frame[b] for b in CONTROL+ARMS} for k, frame in full.items()}
        rows = list(assess(full, copy))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all((a, m, p, 16, x) == (b, n, q, c, y)
                            for _, a, b, m, n, p, q, c, x, y in rows))
        self.assertEqual([r[0] for r in rows if r[1] == 1], [2525])
        a, b = forecast(root)
        self.assertTrue(55 < a < 60 and 140 < b < 145)
        del copy[next(iter(full))][1503]
        with self.assertRaises(ValueError):
            list(assess(full, copy))
