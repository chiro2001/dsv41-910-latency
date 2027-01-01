import unittest

from mc2_replay import DIMS, ORDER, report


def fixture():
    captures, blocks = [], []
    for e, (t, k) in DIMS.items():
        l = 40 if e == 48 else 3
        key = dict(run=1, case=3, sessions=1, local_experts=e, ranks=8)
        captures.append(dict(**key, layers=l, input=131072, output=256, cached=130944,
                             frames=2, replays=10, route_match=1, request_match=1,
                             elements=t*k*l*5120, native_errors=0, candidate_errors=0,
                             capacity=8*k, sum_layer_max_rows=10*l, timed=1))
        for i, arm in enumerate(ORDER):
            blocks.append(dict(**key, order=i, candidate=arm, repeats=4, min_ms=.1,
                               median_ms=.15, max_ms=(2-arm) + (i == 0)))
    return captures, blocks


class MC2(unittest.TestCase):
    def test_statistics(self):
        a, b = fixture()
        result = list(report(a, reversed(b)))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][5:], (2, 1, 3, 1, 2, 1, 6))

    def test_bitwise_and_frames(self):
        for name, value in (('native_errors', 1), ('candidate_errors', 1), ('request_match', 0),
                            ('replays', 2), ('sum_layer_max_rows', 0), ('cached', 0),
                            ('route_match', 0), ('layers', 39), ('elements', 0), ('timed', 0)):
            a, b = fixture()
            a[0][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                list(report(a, b))

    def test_incomplete(self):
        a, b = fixture()
        for c, x in (([], []), (a[:1], b[:24]), (a+a, b), (a, b[:24]), (a, b[1:])):
            with self.assertRaises(ValueError):
                list(report(c, x))
        for key, value in (('repeats', 1), ('ranks', 7), ('max_ms', float('inf')),
                           ('order', 1), ('candidate', 1)):
            a, b = fixture()
            b[0][key] = value
            with self.assertRaises(ValueError):
                list(report(a, b))
