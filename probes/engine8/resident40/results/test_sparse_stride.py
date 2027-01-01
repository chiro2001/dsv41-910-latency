import unittest

from flat_pairs import parent, control_for
from sparse_stride import transfer


class SparseStride(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(parent(2677), 2525)
        for start in (2665, 2671):
            for i, gap in enumerate((0, 1, 2, 4, 8, 16)):
                self.assertEqual(control_for(2677, start+i), start)
                self.assertEqual(transfer(start+i), ((64+gap)*1024, 1+(start == 2671)))

    def test_bad_stride(self):
        for b in (2665, 2669, 2671, 2676):
            for kwargs in (dict(extra=-1), dict(extra=1), dict(ahead=True)):
                with self.assertRaises(ValueError):
                    transfer(b, **kwargs)
