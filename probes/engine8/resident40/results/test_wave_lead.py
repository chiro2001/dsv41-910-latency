import unittest

from wave_lead import RUNS, SEEDS, CASES, split, scenario, wave_counts


class TestWaves(unittest.TestCase):
    def test_count(self):
        rows = [dict(run=1893, length=l, seed=s, half=h, layers=40, active=641, full=160,
                     tail0=39, tail1=1, tail2=0, tail3=0, adjacent=120)
                for l in (128, 2048) for s in (77, 79) for h in (0, 1)]
        self.assertEqual(wave_counts(rows), {128: 120, 2048: 120})
        for change in (dict(full=161), dict(active=640), dict(adjacent=1), dict(tail0=40),
                       dict(half=1), dict(tail1=1.5)):
            with self.assertRaises(ValueError):
                wave_counts([dict(rows[0], **change), *rows[1:]])

    def test_scale(self):
        self.assertEqual(scenario(110.5)["scenario_us"], 13.15)
        self.assertEqual(scenario(112)["moved_bytes"], 330301440)
        self.assertIsNone(scenario(0)["break_even_us"])
        self.assertEqual(scenario(40, hidden=1, start=1)["scenario_us"], 0)
        with self.assertRaises(ValueError):
            scenario(1, hidden=-1)

    def test_sign(self):
        members = (600, 813, 1030, 1503, 1612, 1642, 1686, 1688, 1767, 1810,
                   1862, 1905, *range(1916, 1922))
        values = {n: (100, 110) for n in members}
        values.update({1916: (108, 110), 1917: (97, 110), 1919: (95, 105), 1920: (99, 111)})
        cases = {(r, s, m, l): dict(values) for r, s in zip(RUNS, SEEDS) for m, l in CASES}
        a = split(cases)
        for name, n in (("dispatch", -8), ("vs_dispatch_1917", 11), ("vs_base_1917", 3),
                        ("first_read", 2), ("shift_x_first_read", -1)):
            self.assertEqual(a[name], [n]*4)
        del next(iter(cases.values()))[1916]
        with self.assertRaises(ValueError):
            split(cases)
