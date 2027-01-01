import unittest
from itertools import product

from helper_epoch import conflicts, group, markers, switches


class Generations(unittest.TestCase):
    def test_membership(self):
        self.assertFalse(conflicts(False, False))
        self.assertFalse(conflicts(False, True))
        self.assertFalse(conflicts(True, True))
        bad = conflicts(True, False)
        self.assertEqual(len(bad), 48)
        for a, b in product(range(8), repeat=2):
            x, y = set(group(a, True)), set(group(b, True))
            self.assertEqual((a, b) in bad, 0 < len(x & y) < 4)
        self.assertEqual(switches([2, 0], [5, 6]), (2, 4))

    def test_persistent_mailboxes(self):
        for owners in product(range(8), repeat=4):
            seq = list(zip((1, 3, 4, 99), owners))
            boxes = {}
            for (step, owner), stamps in zip(seq, markers(seq), strict=True):
                self.assertEqual(stamps, (step,) * 4)
                for p in range(1, 4):
                    key = owner, p, step & 1
                    self.assertLess(boxes.get(key, 0), step)
                    boxes[key] = stamps[p]
                    self.assertEqual(boxes[key], stamps[0])

    def test_invalid(self):
        for seq in [[(0, 0)], [(1, 8)], [(2, 1), (2, 5)], [(2**31, 1)]]:
            with self.assertRaises(ValueError):
                list(markers(seq))
        with self.assertRaises(ValueError):
            switches([0, 1], [0])
