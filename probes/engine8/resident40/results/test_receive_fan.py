from itertools import product
import unittest

from receive_fan import schedule, check


class ReceiveFan(unittest.TestCase):
    def test_order(self):
        for r, t, ahead, group, w in product(range(8), range(30), range(2), range(2), (2, 4, 7)):
            steps = list(schedule(r, t, ahead, group, w))
            self.assertEqual(check(r, t, steps, 255), 7 * ahead)
            self.assertEqual(check(r, t, steps), 0)
            self.assertEqual(steps.count(("fence", None)), (7 + w - 1) // w if group else 7)

    def test_missing(self):
        for group, w in product(range(2), (2, 4, 7)):
            steps = list(schedule(5, 23, True, group, w))
            for j, (op, _) in enumerate(steps):
                if op == "invalidate":
                    continue
                with self.assertRaises(ValueError):
                    check(5, 23, steps[:j]+steps[j+1:], 255)
