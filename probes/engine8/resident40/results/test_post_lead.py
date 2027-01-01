from itertools import product
import unittest

from post_lead import schedule


class PostLead(unittest.TestCase):
    def test_all(self):
        base = [r[:3] for r in schedule(0, 0)]
        for mode in product(range(2), range(3)):
            rows = schedule(*mode)
            self.assertEqual([r[:3] for r in rows], base)
            for v in range(44):
                with self.assertRaises(ValueError):
                    schedule(*mode, missing=v)
            for key in ("scale", "shared"):
                with self.assertRaises(ValueError):
                    schedule(*mode, advance=(key,))
            if mode[1]:
                with self.assertRaises(ValueError):
                    schedule(*mode, advance=("index",))
