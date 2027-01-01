from pathlib import Path
import unittest

from cold_fence import FIELDS, review, table


class TestCold(unittest.TestCase):
    def test_recheck(self):
        rows = table(Path(__file__).resolve().parent, "cold-2367.csv", FIELDS)
        self.assertEqual(review(rows), [(6, 0), (7, 0)])
        for bad in (rows[1:], rows + rows[:1], [dict(rows[0], after_wait_exact=0), *rows[1:]],
                    [*rows[:-1], dict(rows[-1], immediate_exact=0)]):
            with self.assertRaises(ValueError):
                review(bad)
