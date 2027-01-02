from copy import deepcopy
import unittest

from ffn_clock import PARTS, report


def make():
    for variant in ('serial', 'side'):
        for b in (1, 2, 4, 8):
            for i in range(2, 34):
                times = dict.fromkeys(PARTS, 100)
                times['shared_wait' if variant == 'serial' else 'shared_mlp'] = 0
                yield dict(variant=variant, sessions=b, frame=i, markers=496,
                           body=50000, all_ffn=10000, sample_ffn=sum(times.values()), **times)


class Decomposition(unittest.TestCase):
    def setUp(self):
        self.rows = list(make())

    def test_wait(self):
        result = list(report(self.rows))
        self.assertEqual([r[0] for r in result if r[2] == 'shared_wait'], ['side']*4)
        self.assertEqual([r[0] for r in result if r[2] == 'shared_mlp'], ['serial']*4)

    def test_mismatch(self):
        for key, value in [('sample_ffn', 123), ('body', 1), ('frame', 3),
                           ('markers', 190), ('up', -1), ('variant', 'none')]:
            broken = deepcopy(self.rows)
            broken[0][key] = value
            with self.assertRaises(ValueError):
                list(report(broken))
        with self.assertRaises(ValueError):
            list(report(self.rows[1:]))

    def test_disjoint(self):
        for row in (self.rows[0], self.rows[-1]):
            old = dict(row)
            row['shared_mlp'] = row['shared_wait'] = 50
            with self.assertRaises(ValueError):
                list(report(self.rows))
            row.update(old)
