import unittest
from w2_events import check, owners


class TestOwnership(unittest.TestCase):
    def test_conflict(self):
        for whole in (False, True):
            with self.assertRaises(ValueError):
                owners(True, whole)
            for n in range(5):
                self.assertEqual(check(n, whole), 12*n)
