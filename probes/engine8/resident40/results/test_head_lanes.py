import unittest
from head_lanes import coverage, paired_flow, verify


class TestLanes(unittest.TestCase):
    def test_full(self):
        self.assertEqual(verify(), 9276)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            coverage(0, 128, 0, 512, (1, 1))
        with self.assertRaises(ValueError):
            coverage(5, 513, 1, 512, (1, 0))
        with self.assertRaises(ValueError):
            paired_flow((1, 0), (0, 1))
