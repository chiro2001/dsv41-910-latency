import unittest
from pathlib import Path

from stripe_release import FIELDS, FLAGS, check_assignment, check_timing, split, summary, table

HERE = Path(__file__).resolve().parent


class TestStripe(unittest.TestCase):
    def test_split(self):
        for last in (False, True):
            main, aux = split(last)
            self.assertEqual(check_assignment(main, aux), 11)
            self.assertEqual(len({(p, j) for _, p, j in main + aux}), 240)
            with self.assertRaises(ValueError):
                check_assignment(main, aux[1:] + aux[1:2])
            with self.assertRaises(ValueError):
                check_assignment(main[1:] + aux[-1:], aux[:-1] + main[:1])

    def test_bounds(self):
        result = summary(HERE)
        self.assertEqual(result[128]["gain50_us"], 19.475)
        self.assertEqual(result[2048]["gain50_us"], 19.4425)
        for k, bad in (("samples", 593), ("right", 0.5), ("gain50_tail4_us", 100),
                       ("gain100_us", 41), ("post_last", 0.9)):
            rows = table(HERE, "stripe-1893.csv", FLAGS + FIELDS)
            rows[0][k] = bad
            with self.assertRaises(ValueError):
                check_timing(rows)

    def test_assignment_quota(self):
        for q, size in enumerate((60, 120, 168, 216, 252), 1):
            main, aux = split(False, q)
            self.assertEqual(len(main), size)
            self.assertEqual(len(aux), 252 - size)
            self.assertEqual(check_assignment(main, aux, q) == 0, q == 5)
            with self.assertRaises(ValueError):
                check_assignment(main, aux, q % 5 + 1)
        for bad in (0, 6, -1, 1.5, True):
            with self.assertRaises(ValueError):
                split(False, bad)
