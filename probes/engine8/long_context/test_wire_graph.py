from copy import deepcopy
import unittest

from wire_graph import FIELDS, checks, report, streams


class WireGraph(unittest.TestCase):
    def setUp(self):
        self.base = list(checks())
        self.ref = list(streams())
        self.rows = []
        for v in self.base:
            n, i = v['sessions'], v['case']
            for b in (1, 2):
                f = v['joint_frames'] if n == b else 0
                if b == 1:
                    f += v['target_rows']//1440 if i == 4 else v['tail_frames']
                self.rows.append(dict(zip(FIELDS, (i, n, b, 8, 40, f, n, f*b*240, f*b*1440, *([0]*6)),
                                          strict=True)))

    def test_counts(self):
        rows = list(report(self.rows, self.base, self.ref))
        self.assertEqual([v[2] for v in rows], [473, 88])
        for _, _, _, active, received, output, projected in rows:
            self.assertEqual(6 * active, received)
            self.assertEqual(output, 5120 * active)
            self.assertEqual(projected, 5120 * received)

    def test_empty_or_changed(self):
        for data in [self.rows[:-1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                list(report(data, self.base, self.ref))
        for k in FIELDS:
            data = deepcopy(self.rows)
            data[0][k] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                list(report(data, self.base, self.ref))

    def test_bad_tail(self):
        for i in (4, 8):
            data = deepcopy(self.rows)
            data[2*i].update(frames=0, active_rows=0, received_rows=0)
            with self.subTest(i=i), self.assertRaises(ValueError):
                list(report(data, self.base, self.ref))
