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

    def test_joint(self):
        self.assertEqual(parent(2584), 2397)
        for start in (2572, 2578):
            for b in range(start, start+6):
                self.assertEqual(control_for(2584, b), b - b%2)
                source = 2546 + b%2 if b < start+2 else 2556 + b%2
                total = check(source, correct_reverse=(b >= start+4))
                self.assertEqual(total, (504, 576, 240)[(b-start)//2])
