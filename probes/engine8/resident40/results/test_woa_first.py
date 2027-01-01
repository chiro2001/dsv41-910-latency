from itertools import product
import unittest
from woa_first import simulate


class WoAFirst(unittest.TestCase):
    def test_tiles(self):
        for i, p, group in product(range(22), range(3), (True, False)):
            pairs, copies, size = simulate(i, p, group)
            self.assertEqual(pairs, simulate(i, 0, False)[0])
            self.assertEqual(sorted(j for k, j in pairs), list(range(16)))
            self.assertEqual(copies, 1 if group else 4)
            self.assertIn(size, (0, 16384, 24576, 32768, 49152))
            with self.assertRaises(ValueError):
                simulate(i, p, group, no_release=True)
            if p:
                with self.assertRaises(ValueError):
                    simulate(i, p, group, skip=True)
