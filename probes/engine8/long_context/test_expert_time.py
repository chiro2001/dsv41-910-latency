import unittest

import expert_time


class TestExpertTime(unittest.TestCase):
    def test_schedule(self):
        rows = [dict(order=i, ranks=8, repeats=4, tiles=t, min_ms=.1,
                     median_ms=.5, max_ms=2 - t)
                for i, t in enumerate(expert_time.ORDER)]
        self.assertEqual(expert_time.aggregate(rows), (2., 1., 2., 1.))
        with self.assertRaises(ValueError):
            expert_time.aggregate(rows[:-1])
        for change in (dict(tiles=1), dict(ranks=7), dict(max_ms=float('inf')),
                       dict(min_ms=2), dict(repeats=3), dict(order=1)):
            with self.assertRaises(ValueError):
                expert_time.aggregate([dict(rows[0], **change), *rows[1:]])

    def test_measured(self):
        _, *groups = expert_time.report()
        self.assertEqual([(r[1], r[2]) for r in groups],
                         [(e, b) for e in (48, 16) for b in (1, 2, 4, 8)])
