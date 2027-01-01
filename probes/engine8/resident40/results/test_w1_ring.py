import unittest

from flat_pairs import parent, control_for
from w1_ring import simulate


class Lookahead(unittest.TestCase):
    def test_ring(self):
        self.assertEqual(parent(2526), 2397)
        for b in range(2514, 2526):
            lag = (0, 1, 1, 0, 2, 2)[(b-2514) % 6]
            self.assertEqual(control_for(2526, b), b-(b-2514) % 3)
            for waves in range(10):
                for tail in (0, 64, 128, 192):
                    self.assertEqual(simulate(b, waves, tail), lag*max(waves-1, 0))
            if lag:
                for options in (dict(leak=True), dict(bad_slot=True)):
                    with self.assertRaises(ValueError):
                        simulate(b, 4, 192, **options)
