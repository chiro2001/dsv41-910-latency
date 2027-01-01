import unittest

from flat_pairs import parent, control_for
from post_fan import verify, senders


class Fanout(unittest.TestCase):
    def test_load(self):
        self.assertEqual(parent(2645), 2525)
        for base in (2633, 2639):
            for i, groups in enumerate((1, 2, 4, 2, 4, 1)):
                self.assertEqual(control_for(2645, base+i), base)
                cols = 5 if i == 5 else 1
                self.assertEqual(verify(base+i), (3840*groups, 48*cols, 640//cols, 8//groups))
            self.assertEqual(list(senders(base+1, 7, 5))[0][2], (4, 5, 6, 7))
            self.assertEqual(list(senders(base+3, 7, 5))[0][2], (4, 6, 0, 2))

    def test_missing_duplicate(self):
        for b in (2634, 2637, 2638):
            with self.assertRaises(ValueError):
                verify(b, drop=True)
            with self.assertRaises(ValueError):
                verify(b, duplicate=True)
