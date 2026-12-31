import unittest
from compare import CASES
from pair_selection import propose, FIXED, ARMS


class TestSelectPairs(unittest.TestCase):
    def test_partner(self):
        ids = FIXED.union(*ARMS.values())
        data = {s: {b: {case: (2000-b, 2010-b, 24) for case in CASES} for b in ids}
                for s in [77, 79]}
        pick = propose(data, 1840)
        self.assertEqual(pick["top"], ["ring120", "split120"])
        self.assertEqual(len(pick["builds"]), 20)
        self.assertIn(pick["explore"], ("split", "one"))
        for a, b in ARMS.values():
            self.assertEqual(a in pick["builds"], b in pick["builds"])
        with self.assertRaises(ValueError):
            propose({77: data[77]}, 1840)
        for seed in data:
            del data[seed][1839]
        with self.assertRaises(ValueError):
            propose(data, 1840)
