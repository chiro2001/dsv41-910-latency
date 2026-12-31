import unittest

from compare import CASES
from pair_selection import FIXED, ARMS, propose
from paired_holdout import SEEDS, WIDTHS, concordance, rounds


class TestHoldout(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(run=1840+i, verify="fast", builds=n) for i, n in enumerate(WIDTHS)]
        self.data = {}
        pool = FIXED.union(*ARMS.values(), {1766, 1812})
        for i, (seed, width) in enumerate(zip(SEEDS, WIDTHS)):
            if i == 2:
                train = {s: self.data[1840+j][s] for j, s in enumerate(SEEDS[:2])}
                pool = propose(train, 1840)["builds"]
            self.data[1840+i] = {seed: {b: {c: (2000-b, 2010-b, width) for c in CASES}
                                        for b in pool}}

    def test_rounds(self):
        frames, plan = rounds(self.data, self.rows)
        self.assertEqual(len(plan["builds"]), 20)
        self.assertEqual(set(frames), set(SEEDS))

    def test_counts(self):
        x = concordance({1: 0, 2: 1, 3: 2, 4: 2}, {1: 0, 2: 2, 3: 1, 4: 3, 5: 0})
        self.assertEqual((x["builds"], x["agree"], x["disagree"], x["tied"]), (4, 4, 1, 1))
        with self.assertRaises(ValueError):
            concordance({1: 0}, {1: 0, 2: 2})

    def test_bad_width(self):
        self.data[1843][80][1810][CASES[0]] = (5000, 5100, 19)
        with self.assertRaises(ValueError):
            rounds(self.data, self.rows)

    def test_substitution(self):
        frame = self.data[1842][78]
        frame[1900] = frame.pop(1834)
        with self.assertRaises(ValueError):
            rounds(self.data, self.rows)

    def test_labels(self):
        self.data[1843][79] = self.data[1843].pop(80)
        with self.assertRaises(ValueError):
            rounds(self.data, self.rows)
