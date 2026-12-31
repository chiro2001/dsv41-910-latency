import unittest

from compare import CASES
from prefix_pairs import FULL, MANDATORY, PAIRS, choose, replay


def samples(builds):
    return {b: {c: (2000-b, 2010-b, len(builds)) for c in CASES} for b in builds}


class TestPrefix(unittest.TestCase):
    def test_choose(self):
        data = {s: samples(FULL) for s in (77, 79)}
        p = choose(data, 1866)
        self.assertEqual(p["best"], "head_pv")
        self.assertTrue(MANDATORY <= set(p["builds"]))
        for a, b in PAIRS.values():
            self.assertEqual(a in p["builds"], b in p["builds"])
        for n in (1810, 1854, 1860, 1861):
            bad = {s: samples(FULL - {n}) for s in data}
            with self.assertRaises(ValueError):
                choose(bad, 1866)

    def test_replay(self):
        batches = {1866: {77: samples(FULL)}, 1867: {79: samples(FULL)}}
        plan = replay(batches, 1866, None)
        for i, s in enumerate((78, 80)):
            batches[1868+i] = {s: samples(plan["builds"])}
        self.assertEqual(plan, replay(batches, 1866, 1868))
        reduced = batches[1869][80]
        reduced[1856] = reduced.pop(1857)
        with self.assertRaises(ValueError):
            replay(batches, 1866, 1868)
        with self.assertRaises(ValueError):
            replay(batches, 1866, 1867)
