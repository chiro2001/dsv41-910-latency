import unittest

from flat_pairs import control_for, parent
from top6_issue import plan


class Top6(unittest.TestCase):
    def test_split(self):
        self.assertEqual(parent(2709), 2525)
        for b in range(2697, 2709):
            deps = plan(b)
            k = (b-2697) % 6
            self.assertEqual(control_for(2709, b), b-k%3)
            self.assertEqual("norm" in deps["store_ids"], k < 3)
            self.assertEqual("mask" in deps["den"], k % 3 < 2)
            self.assertEqual("sum" in deps["mask"], k % 3 != 1)
        for b in (2698, 2701, 2704, 2707):
            for omit in ("index", "sum", "score"):
                with self.assertRaises(ValueError):
                    plan(b, omit=omit)
