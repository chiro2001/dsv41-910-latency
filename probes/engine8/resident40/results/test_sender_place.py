import unittest

from sender_place import slots


class SenderPlace(unittest.TestCase):
    def test_groups(self):
        eligible = tuple(range(1, 36, 2)) + tuple(range(36, 48))
        for start in range(25):
            self.assertEqual(slots(start), eligible[start:start+6])
            if start >= 6:
                self.assertEqual(slots(start, swap=True), slots(start))
        for args in ((25,), (-1,), (5, True)):
            with self.assertRaises(ValueError):
                slots(*args)
