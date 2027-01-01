from itertools import product
from pathlib import Path
from unittest import TestCase
from w2_anchor import plan
from w2_wave import assign, report, slot


class W2Wave(TestCase):
    def test_permutations(self):
        for offsets in product(range(12), repeat=2):
            slots = [[slot(i, j, offsets) for i in range(24)] for j in range(3)]
            self.assertEqual(sorted(sum(slots, [])), list(range(72)))
            for a, b, c in zip(*slots):
                self.assertTrue(a < b < c and a%2 == b%2 == c%2)
        for n in range(6, 37):
            jobs = plan([i%n for i in range(36)], "compact")[0]
            for offsets in ((0, 0), (0, 11), (5, 3), (11, 1)):
                jobs2 = assign(jobs, offsets)
                self.assertEqual(sum(map(len, jobs2)), n*2)
        with self.assertRaises(ValueError):
            slot(0, 1, (0, 12))

    def test_all_inputs(self):
        data = list(report(Path(__file__).resolve().parent))
        self.assertEqual(data[0], (0, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(len(data), 144)
