import unittest
from pathlib import Path

from operation_pairs import PLANS, collect, controls, evidence


class PairOperation(unittest.TestCase):
    def test_pairs(self):
        for start in PLANS:
            seq = list(controls(start))
            self.assertEqual(len(seq), len(set(r[-2:] for r in seq)))
            self.assertEqual(len({k for r in seq for k in r[-2:]}), 12)
            self.assertTrue(all(a != b for *_, a, b in seq))
        for start, a, b in ((2526, 2524, 2525), (2584, 2581, 2583),
                            (2600, 2453, 2597), (2661, 2659, 2660), (2709, 2700, 2706),
                            (2729, 2719, 2720), (2729, 2727, 2728),
                            (2830, 2819, 2822), (2830, 2822, 2828), (2830, 2821, 2822)):
            self.assertIn((a, b), {r[-2:] for r in controls(start)})
        with self.assertRaises(ValueError):
            list(evidence(2526, {}))

    def test_empirical(self):
        rows = collect(Path(__file__).resolve().parent, 2526)
        target, = [r for r in rows if r[5:7] == (2524, 2525)]
        self.assertEqual(target[13:17], (21.735, 19.446, 16, 15))
        self.assertGreater(target[7], 50)
