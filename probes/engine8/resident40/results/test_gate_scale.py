import unittest

from gate_scale import MATRIX, ORDER, interactions


class Factor(unittest.TestCase):
    def test_additive(self):
        self.assertEqual(len(set(ORDER)), 26)
        self.assertTrue(set(sum(MATRIX, ())) <= set(ORDER))
        row = {k: [10-i-j, 20-i-2*j] for i, r in enumerate(MATRIX)
               for j, k in enumerate(r)}
        row[2599][0] -= 4
        out = list(interactions([row]*16))
        self.assertEqual([r[-2] for r in out], [0]*5+[4])
        self.assertEqual([r[-1] for r in out], [0]*6)
