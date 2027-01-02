import unittest
from split_sweep import DIFF, MEASURE, ORDER, read, report, stats


class Sweep(unittest.TestCase):
    def setUp(self):
        self.checks = list(read('split_checks.csv', DIFF))
        self.times = list(read('split_times.csv', MEASURE))

    def test_result(self):
        rows = list(report(self.checks, self.times))
        self.assertEqual(len(rows), 105)
        self.assertEqual(stats([200-flag*25 for flag in ORDER]),
                         (200, 175, 200, 175, 25, 6))
        chosen = [x[:4] for x in rows if x[-1]]
        self.assertIn(['main', 8, 2, '128-512-5-5'], chosen)
        self.assertIn(['c2', 8, 3, '1'], chosen)
        self.assertNotIn(['consumer', 8, 3, '1'], chosen)

    def test_differences(self):
        for key in ('top', 'candidate', 'padding', 'transport_errors', 'reference_errors'):
            altered = list(self.checks)
            altered[0] = dict(altered[0], **{key: 1})
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(report(altered, self.times))
        with self.assertRaises(ValueError):
            list(report(self.checks[:-1], self.times))
        added = dict(self.times[0], role='source', frame=3, sessions=8, variant='1', repeats=16)
        with self.assertRaises(ValueError):
            list(report(self.checks, self.times + [added]))

    def test_missing(self):
        for altered in (self.times[1:], self.times*2, self.times[:-1],
                        [dict(self.times[0], ns_0=0)] + self.times[1:]):
            with self.assertRaises(ValueError):
                list(report(self.checks, altered))
