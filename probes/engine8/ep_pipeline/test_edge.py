"""Offline audit of the clock layout and rank-local accounting."""
import unittest
import numpy as np
import edge
import edge_report as report


def traces():
    edges = np.zeros((8, 40, 2, 64, 16), dtype=np.int64)
    route = np.zeros((8, 40, 2, 74, 6), dtype=np.int64)
    for i in range(8):
        for j in range(40):
            start = (i+1)*1000000+j*1000
            for grp, a, b in [(slice(18), 10, 60+i), (slice(18, 54), 62+i, 70+i), (slice(54, 74), 72+i, 90+i)]:
                route[i, j, :, grp, 1] = start+a
                route[i, j, :, grp, 4] = start+b
            lane = edges[i, j, :, :24]
            lane[..., 1:7] = start+np.array([100, 103, 104, 109, 112, 130])
            lane[..., 7] = 9-i
            lane[..., 14] = start+134
            lane[..., 15] = 1
            if j in report.PAIRS:
                for marker, t in zip([1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 14], range(143, 156)):
                    edges[i, j, :, 24:44, marker] = start+t
                for marker, t in zip([1, 2, 3, 4, 5, 6, 9, 7, 8, 14], range(143, 153)):
                    edges[i, j, :, 44:, marker] = start+t
    return route, edges


class TestBoundary(unittest.TestCase):
    def test_sources(self):
        merge, binding = edge.merge()
        self.assertIn('publish<4>', merge)
        self.assertIn('edge_merge(', binding)
        self.assertIn('m.z[6+delta]', merge)
        join, op = edge.join()
        self.assertEqual(join.count('rounds,f,d,a[37]'), 8)
        self.assertIn('U,38>', op)
        self.assertEqual(join.count('m.mark(8);'), 4)

    def test_local_clocks(self):
        route, edge = traces()
        for x in edge:
            report.validate(x)
        stats = report.analyze(route, edge)
        self.assertEqual(stats['layers'], 80)
        self.assertEqual(stats['comparisons']['fast_waits_more'], 80)
        self.assertEqual(stats['comparisons']['poll_to_route_gap'], 1)
        self.assertEqual(stats['comparisons']['abs_end_delta_p50_p95'], [0, 0])
        self.assertEqual(stats['comparisons']['abs_route_delta_p50_p95'], [7, 7])
        self.assertEqual(stats['reuse'], 60)
        self.assertEqual(stats['slow_fast_avg']['poll'], [2, 9, 5.5])
        self.assertEqual(stats['bridge_mean_p50_p95']['to_read'][0], 10)
        self.assertEqual(stats['slow_fast_avg']['w1_to_merge_end'], [124]*3)

    def test_bad_ranges(self):
        route, edge = traces()
        edge[1, 1, 1, 1, 7] = 999
        with self.assertRaises(ValueError):
            report.validate(edge[1])
        edge[0, 0, 0, 44, 0] = 1
        with self.assertRaises(ValueError):
            report.validate(edge[0])
        route[1, 4, 0, 0, 4] += 900
        with self.assertRaises(ValueError):
            report.analyze(route, edge)


if __name__ == '__main__':
    unittest.main()
