from dataclasses import replace
import unittest

from decode_clock import Frame, PARTS, summary


class ClockTest(unittest.TestCase):
    def setUp(self):
        self.rows = [Frame(b, i, 9000, (1000,)*len(PARTS), 5000,
                           10000 if i < 21 else 0, 9800 if i < 21 else 0,
                           (80000 if i == 1 else 9000 + i) if i < 21 else 0,
                           9200 if i < 21 else 0)
                     for b in (1, 2, 4, 8) for i in range(1, 22)]

    def test_windows(self):
        report = {(b, k): (n, avg, mid, hi) for b, k, n, avg, mid, hi in summary(self.rows)}
        self.assertEqual(report[1, 'span'], (21, 0.009, 0.009, 0.009))
        self.assertEqual(report[2, 'interval'][0], 20)
        self.assertEqual(report[4, 'emit'][-1], 0.009020)
        self.assertEqual(report[8, 'emit_after_first'][:2], (19, 0.009011))
        self.assertEqual(report[8, 'target'][1], 0.001)

    def test_bounds(self):
        for edits in (dict(parts=(1000,)*8), dict(parts=(-1, 2001) + (1000,)*7),
                      dict(span=8999), dict(interval=8999), dict(host_interval=0),
                      dict(emit=0), dict(frame=2), dict(control=0)):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                list(summary([replace(self.rows[0], **edits)] + self.rows[1:]))
        with self.assertRaises(ValueError):
            list(summary(self.rows[:-21]))
        with self.assertRaises(ValueError):
            list(summary(self.rows[:-1]))
        with self.assertRaises(ValueError):
            list(summary(self.rows[1:]))
