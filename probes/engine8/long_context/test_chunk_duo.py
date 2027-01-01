import unittest
from chunk_duo import OUTPUT, load, summary


class Tests(unittest.TestCase):
    def test_pair(self):
        rows = list(summary(load()))
        for row in rows:
            r = dict(zip(OUTPUT, row, strict=True))
            self.assertAlmostEqual(512/r['candidate_s'], r['tps'], places=5)
            self.assertAlmostEqual(r['tps']/r['native_tps'], r['ratio'], places=6)
            if r['input'] == 131072:
                self.assertEqual((r['big'], r['full_small'], r['seven']), (32, 64, 64))

    def test_bad(self):
        for i, k, v in ((1, 'elapsed_s', '20'), (2, 'different', '1'), (2, 'checked_exits', '0'),
                        (3, 'capture', '0'), (3, 'ref_small', '0'), (4, 'plays', '0'), (5, 'big', '1'),
                        (6, 'ref_big', '1'), (6, 'full_small', '0'), (7, 'c2_big', '0'),
                        (7, 'common_ms', 'inf'), (8, 'accepted', '0')):
            with self.subTest(i=i, k=k):
                xs = load()
                xs[i-1][k] = v
                with self.assertRaises(ValueError):
                    list(summary(xs))

    def test_complete(self):
        xs = load()
        for rows in ([], xs + xs, xs[1:], xs[:7]):
            with self.assertRaises(ValueError):
                list(summary(rows))
