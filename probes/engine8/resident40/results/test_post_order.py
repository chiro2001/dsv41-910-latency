import unittest

from flat_pairs import control_for, parent
from post_order import check, turn


class Publication(unittest.TestCase):
    def test_order(self):
        self.assertEqual(parent(2558), 2397)
        scores = {}
        for b in range(2546, 2558):
            self.assertEqual(control_for(2558, b), b - b%2)
            scores[b] = check(b)
        self.assertEqual([scores[b] for b in range(2546, 2558, 2)], [504, 504, 240, 504, 504, 576])
        for b in (2556, 2557):
            self.assertEqual(check(b, correct_reverse=True), 240)

    def test_sender(self):
        for src in range(8):
            for token in range(6):
                for direction in (0, 1):
                    self.assertEqual(sorted(turn(src, d, token, direction) for d in range(8)),
                                     list(range(8)))
