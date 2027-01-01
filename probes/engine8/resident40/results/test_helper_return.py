import unittest
from itertools import product
from random import Random

from helper_graph import RANKS, loads, mapping
from helper_return import balance, lower_bound, pairs


class Return(unittest.TestCase):
    def test_edges_and_load(self):
        rnd = Random(2174)
        for pattern in range(64):
            plan = mapping(pattern, False)
            for stage in (1, 2, 3):
                edges = list(pairs(plan, stage))
                self.assertEqual(sorted(s for pair in edges for s in pair), list(RANKS))
            for _ in range(4):
                counts = [0] * 8
                for _ in range(30):
                    counts[rnd.randrange(8)] += 1
                floor = lower_bound(plan, counts)
                for prefix in (0, 4, 8, 36):
                    actual, moved = balance(counts, pattern, prefix=prefix)
                    self.assertGreaterEqual(max(actual), floor)
                    ref = list(loads(plan, counts))
                    for (i, j), n in moved.items():
                        self.assertTrue(0 <= n <= counts[i])
                        self.assertTrue(plan[j] >> i & 1)
                        ref[i] += n
                        ref[j] -= n
                    self.assertEqual(tuple(ref), actual)
                    if prefix == 36:
                        self.assertEqual(actual, loads(plan, counts))

    def test_independent_bound(self):
        counts = (1, 2, 0, 0, 1, 0, 2, 0)
        for k in (0, 21, 63):
            m = mapping(k, False)
            edges = [(i, j) for i in RANKS for j in RANKS
                     if i != j and m[i] >> j & 1 and counts[i]]
            best = 36
            for steps in product(*(range(counts[i]+1) for i, _ in edges)):
                work = list(loads(m, counts))
                for (i, j), n in zip(edges, steps, strict=True):
                    work[i] += n
                    work[j] -= n
                best = min(best, max(work))
            self.assertEqual(lower_bound(m, counts), best)

    def test_guards(self):
        x = [3] * 8
        for args in (dict(order=(1, 3, 1)), dict(order=(0, 3)),
                     dict(estimates=[2] * 8), dict(prefix=37)):
            with self.assertRaises(ValueError):
                balance(x, **args)
