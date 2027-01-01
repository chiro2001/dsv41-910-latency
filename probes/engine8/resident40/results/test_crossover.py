import unittest
from crossover import CASES, STARTS, SEEDS, order, split, validate


class Crossover(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(split(11, -8, 9), (1, 9, -2))
        self.assertEqual(split(4, 4, 4), (4, 0, 0))

    def test_sequence(self):
        a, b, c = map(order, STARTS)
        self.assertEqual(a, c)
        self.assertEqual(set(a), set(b))
        self.assertEqual(sum(x != y for x, y in zip(a, b)), 8)
        for start in STARTS:
            rows = [dict(run=start, seed=SEEDS[0], samples=20, predecessor=mode,
                         length=length, build=n, mean_us=10, p95_us=11)
                    for mode, length in CASES for n in order(start)]
            self.assertEqual(len(validate(rows, start, 0)), 4)
            with self.assertRaises(ValueError):
                validate(rows[:-1], start, 0)
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                validate(rows, start, 0)
