import unittest
from w2_issue import schedule, simulate
from flat_pairs import first, control_for, parent


class Issue(unittest.TestCase):
    def test_combinations(self):
        self.assertEqual((first(2510), parent(2510)), (2498, 2397))
        for b in range(2498, 2510):
            p, early = schedule(b)
            self.assertEqual(control_for(2510, b), 2498 if b < 2504 else 2504)
            for n in range(4):
                for fail in [None, *range(n)]:
                    seq = simulate(b, n, fail)
                    for t in range(n if fail is None else fail):
                        act = seq.index(("activation", t))
                        read = seq.index(("scale", t))
                        self.assertEqual(read < act, bool(p))
                        self.assertEqual(seq[act+1] == ("ready", t), early or p != 0)
                        if t:
                            self.assertEqual(read < seq.index(("fix", t-1)), p == 2)
                    if fail is not None and p != 0:
                        with self.assertRaises(ValueError):
                            simulate(b, n, fail, drain=False)

    def test_negative(self):
        for b in range(2498, 2510):
            for opts in (dict(stride=2048), dict(stride=65536), dict(signal=False)):
                with self.assertRaises(ValueError):
                    simulate(b, 3, **opts)
