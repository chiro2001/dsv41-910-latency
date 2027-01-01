import unittest
from unittest.mock import patch

from fan_tree import Step, budget, tree, validate


class FanTree(unittest.TestCase):
    def test_all(self):
        validate()

    def test_bounds(self):
        self.assertEqual(budget((8,)), (7, 17472000, 0, 0))
        self.assertEqual(budget((4, 2)), (4, 9984000, 74.88, 1.872))
        self.assertEqual(budget((2, 2, 2)), (3, 7488000, 99.84, 1.248))
        self.assertEqual(budget((2, 4), 50)[2], 149.76)
        for args in [((4,), 100), ((8,), float('nan')), ((2, 4), 0)]:
            with self.assertRaises(ValueError):
                budget(*args)

    def test_negative_controls(self):
        with patch.object(Step, "slot", return_value=0), self.assertRaises(ValueError):
            tree((2, 4), 0, True)
        with patch.object(Step, "peers", return_value=(1, 2)), self.assertRaises(ValueError):
            tree((4, 2), 0, True)
        with patch.object(Step, "slot", Step.lane), self.assertRaises(ValueError):
            validate()
