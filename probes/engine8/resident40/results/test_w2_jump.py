import random
import unittest

from w2_jump import verify, walk


class Walk(unittest.TestCase):
    def test_sides(self):
        rng = random.Random(236)
        for n in range(37):
            for span in (6, 9, 12, 24, 36):
                route = [i % span for i in range(n)]+[192+i % span for i in range(36-n)]
                rng.shuffle(route)
                verify(route)
        with self.assertRaises(ValueError):
            list(walk([0]*36, 6))
