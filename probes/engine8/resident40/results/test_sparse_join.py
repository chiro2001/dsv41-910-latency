import unittest

from flat_pairs import first, parent, control_for
from sparse_join import replay


class Join(unittest.TestCase):
    def test_order(self):
        self.assertEqual((first(2542), parent(2542)), (2530, 2397))
        for b in range(2530, 2542):
            mode, warm, edges = replay(b)
            self.assertEqual(control_for(2542, b), b-mode)
            self.assertEqual(warm, (b-2530) % 6 >= 3)
            self.assertEqual("gathered" in edges["preload", 21], mode == 0)
            self.assertEqual("gathered" in edges["local_qk", 0], not warm)
            for v in (0, 11, 47):
                with self.assertRaises(ValueError):
                    replay(b, missing=v)
            if mode == 2:
                with self.assertRaises(ValueError):
                    replay(b, late=True)
