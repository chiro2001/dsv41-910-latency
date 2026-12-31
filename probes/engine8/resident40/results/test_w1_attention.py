import unittest

from compare import CASES
from w1_attention import explain


class TestJoint(unittest.TestCase):
    def test_change(self):
        t = {1817: 100, 1832: 91, 1818: 80, 1834: 77, 1686: 98, 1810: 75}
        frames = {(1, 77, *c): {n: (x, x+1) for n, x in t.items()} for c in CASES}
        scores = explain(frames, ["ring"])["ring"]
        for label, value in (("w1", 20), ("attention", 3), ("interaction", -6),
                             ("joint", 23), ("1686", 21), ("1810", -2)):
            self.assertEqual(scores[label]["average"], [value]*4)
            self.assertEqual(scores[label]["worst"], [value, value])
        for options in (["ring", "ring"], ["unknown"], ["ring", "split"]):
            with self.assertRaises(ValueError):
                explain(frames, options)
        del frames[1, 77, "steady", 128][1810]
        with self.assertRaises(ValueError):
            explain(frames, ["ring"])
