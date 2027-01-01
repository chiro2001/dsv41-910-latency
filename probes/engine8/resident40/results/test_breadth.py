import unittest
from math import nan
from breadth import CASES, FIRST, GATE, TOP6, Sweep, report


class Breadth(unittest.TestCase):
    def setUp(self):
        self.plan = Sweep(("a", "b"), (100, 101, 102, 103), ((1, 77), (2, 78), (3, 77)), 3, 4)
        self.frames = {}
        for run, seed in self.plan.runs:
            for mode, length in CASES:
                x = 110 if seed == 77 else 100
                self.frames[run, seed, mode, length] = {
                    3: (105, 120, 8), 4: (115, 121, 8), 100: (x, 120, 8),
                    101: (106, 119, 8), 102: (108, 120, 8), 103: (105, 121, 8)}

    def test_conditional_reversal_and_repeated_seed(self):
        rows = list(report(self.frames, self.plan))
        self.assertEqual(len(rows), 12 * 4)
        self.assertEqual(rows[0][6:], (2, 1, 2, -1, 1, -6, 1))
        self.assertEqual(rows[4][:4], ("a", "b", 102, 103))
        self.assertEqual(rows[4][6:], (2, 2, 0, 3, -1, 3, -1))
        self.assertEqual(len(list(FIRST.edges())), 28)

    def test_two_history_parents(self):
        edges = list(GATE.edges())
        self.assertEqual([e[2:] for e in edges if e[0] == "products"],
                         [(2125, 2126), (2127, 2128), (2129, 2130), (2131, 2132)])
        self.assertIn(("after_release", "products+history120", 2130, 2132), edges)
        self.assertIn(("history120", "after_release", 2127, 2131), edges)
        self.assertIn(("parent", "off", 1965, 2125), edges)
        self.assertIn(("baseline", "history120", 2090, 2129), edges)

    def test_index_producer(self):
        edges = list(TOP6.edges())
        self.assertEqual([e[2:] for e in edges if e[0] == "index_first"],
                         [(2145, 2147), (2146, 2148), (2149, 2151), (2150, 2152)])
        self.assertIn(("history120", "index_first", 2147, 2151), edges)
        self.assertIn(("quotient", "index_first+history120", 2151, 2152), edges)

    def test_invalid_measurements(self):
        one = next(iter(self.frames.values()))
        for v in [(1, 1, 7), (nan, 1, 8), (2, 0, 8)]:
            one[100] = v
            with self.assertRaises(ValueError):
                list(report(self.frames, self.plan))
        del one[100]
        with self.assertRaises(ValueError):
            list(report(self.frames, self.plan))

    def test_incomplete(self):
        self.frames.popitem()
        with self.assertRaises(ValueError):
            list(report(self.frames, self.plan))
        with self.assertRaises(ValueError):
            Sweep(("a", "b"), (1, 2, 3), ((9, 8),), 4, 5)
