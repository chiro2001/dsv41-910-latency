from itertools import product
import unittest

from flat_pairs import control_for, parent
from wob_ready import simulate


class WoBReady(unittest.TestCase):
    def test_schedule(self):
        for pre, merge, ahead in product(range(3), (False, True), (False, True)):
            args = (pre, merge, ahead)
            order, events = simulate(*args)
            self.assertEqual(order, tuple(range(16)))
            initial = (0,) if merge and ahead else tuple(range(5))
            self.assertEqual(events, (*initial, 0, 1, 2))
            for guard in ("ack", "initial", "release", "refill"):
                with self.assertRaises(ValueError):
                    simulate(*args, **{guard: False})

    def test_controls(self):
        self.assertEqual(parent(2977), 2717)
        for j in range(12):
            self.assertEqual(control_for(2977, 2965+j), 2965+j//3*3)
