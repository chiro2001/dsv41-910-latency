import unittest

from l1_lifetime import PLANS, lifetimes, routes


class TestLifetime(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(len(set(routes())), 28)
        for plan in PLANS:
            for widths in routes():
                self.assertEqual(lifetimes(plan, widths) > 0, bool(widths))

    def test_hazards(self):
        for plan in PLANS:
            with self.assertRaises(ValueError):
                lifetimes(plan, [192], handoff=False)
            with self.assertRaises(ValueError):
                lifetimes(plan, [192, 64], retire=False)
        for plan in ("4", "21", "1012"):
            with self.assertRaises(ValueError):
                lifetimes(plan, [192])
        with self.assertRaises(ValueError):
            lifetimes("1111", [192], stride=128*1024)

    def test_four_slice_runs(self):
        from pathlib import Path
        from flat_pairs import frames, paired

        rows = frames(Path(__file__).resolve().parent, 2347)
        self.assertEqual(len(PLANS), 6)
        for n in range(2335, 2347):
            self.assertEqual(paired(rows, 2316, n)[2:], (0, 0))
