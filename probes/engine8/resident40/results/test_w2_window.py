import random
import unittest
from pathlib import Path

from w2_window import owners, senders, windows


class Window(unittest.TestCase):
    def test_coverage(self):
        rng = random.Random(229)
        shapes = [[6]*6, [1]*36, [2]*18, [3, 1]*9]
        for _ in range(40):
            hits = []
            while sum(hits) < 36:
                hits.append(rng.randint(1, min(6, 36-sum(hits))))
            shapes.append(hits)
        for h in shapes:
            for rot in range(len(h)):
                a, b = [owners(h, rot, w) for w in (1, 2)]
                self.assertTrue(a < b)
                self.assertEqual([len(a), len(b)], [12, 24])
        for args in [([7]*5+[1], 0, 1), ([3]*12, 12, 1), ([6]*6, 0, 3)]:
            with self.assertRaises(ValueError):
                owners(*args)

    def test_sender(self):
        for first in (36, 42):
            jobs = dict(senders(first))
            self.assertEqual(sorted(jobs.values()), list(range(30)))
            self.assertEqual([jobs[i] for i in range(first, first+6)], list(range(6)))
            self.assertFalse(set(range(0, 36, 2)) & jobs.keys())
        for waves in (1, 2):
            for n in range(4):
                issued = sum(t == waves for t in range(1, n+1))
                self.assertEqual(issued + int(n < waves), 1)

    def test_windows(self):
        points = list(windows(Path(__file__).resolve().parent))
        self.assertEqual(len(points), 8)
        for row in points:
            self.assertEqual(list(row[3:]), sorted(row[3:], reverse=True))
