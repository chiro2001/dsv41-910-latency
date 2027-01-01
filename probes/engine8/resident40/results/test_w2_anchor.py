from itertools import product
from random import Random
import unittest
from w2_anchor import PLACES, plan, summarize


class W2Anchor(unittest.TestCase):
    def test_boundaries(self):
        for width in range(1, 7):
            for pos in range(37-width):
                rest = list(range(36-width))
                route = rest[:pos]+[pos]*width+[e+1 for e in rest[pos:]]
                for place in PLACES[1:]:
                    work, count = plan(route, place)
                    self.assertEqual(sum(map(len, work)), (37-width)*2)
                    self.assertTrue(72 <= count <= 144)

    def test_repeated(self):
        rand = Random(2997)
        rows = [[e for _ in range(6) for e in rand.sample(range(384), 6)] for _ in range(40)]
        for offset in (0, 192):
            rows[offset//192] = list(range(offset, offset+6))*6
        for place, fixed in product(PLACES, (False, True)):
            for route in rows:
                work, n = plan(route, place, fixed)
                if place == "compact":
                    self.assertEqual(n, 24*len(set(route)))
                for i in range(0, 24, 2):
                    self.assertEqual([v[:3] for v in work[i]], [v[:3] for v in work[i+1]])
        self.assertEqual(len(list(summarize(rows))), 6)
        with self.assertRaises(ValueError):
            plan([0]*36, "first")
