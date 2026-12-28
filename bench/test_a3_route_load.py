import unittest

from a3_route_load import COUNTS, DEFAULT, align, analyze, pair_requests, read


class TestRouteLoad(unittest.TestCase):
    def setUp(self):
        self.timing = read(DEFAULT)
        self.counts = read(COUNTS)

    def test_archive(self):
        paired = pair_requests(self.timing, self.counts[::-1])
        for n, expected in [(128, (241, .2428, .9269, 13.01)), (2048, (236, .2441, .9824, 12.48))]:
            size, r, slope = analyze(paired[n])
            self.assertEqual((size, round(r[0], 4), round(r[1], 4), round(slope, 2)), expected)
            for p in paired[n]:
                _, one, _ = analyze([p])
                self.assertEqual(max(one, key=one.get), 1)

    def test_offsets_do_not_cross_requests(self):
        pairs = [({'rank0': list(range(6))}, list(range(j, j+6))) for j in (10, 30)]
        for lag in range(-2, 3):
            x, y = align(pairs, lag)
            self.assertEqual(x.tolist(), [2, 3, 2, 3])
            self.assertEqual(y.tolist(), [12+lag, 13+lag, 32+lag, 33+lag])

    def test_integrity(self):
        for bad in (self.counts[1:], self.counts+[self.counts[0]]):
            with self.assertRaises(ValueError):
                pair_requests(self.timing, bad)
        for value in (-1, True, 1441, self.counts[0]['layer_max'][0]+1):
            self.counts[0]['rank0'][0] = value
            with self.assertRaises(ValueError):
                pair_requests(self.timing, self.counts)
        self.counts[0]['rank0'].pop(0)
        with self.assertRaises(ValueError):
            pair_requests(self.timing, self.counts)


if __name__ == '__main__':
    unittest.main()
