import unittest

from decode_clock import load
from projection_steps import mixed_counts
from stream_rates import load as streams
from wire_steps import compare
from tail_exchange import report, read, FIELDS


class ExchangeTest(unittest.TestCase):
    def steps(self, extra):
        counts = mixed_counts(list(streams()))
        counts[1] += extra
        return list(compare(counts, load('projection_mixed_frames.csv'), load('wire_step_frames.csv')))

    def test_frames(self):
        rows = self.steps(0)
        self.assertEqual(len(rows), 20)
        self.assertEqual([(r[0], r[2], r[-2]) for r in rows if r[1] == 'span'],
                         [(1, 45, -0.454761), (2, 44, -0.760264),
                          (4, 44, 0.257425), (8, 44, 0.061243)])
        self.assertEqual([r[2] for r in rows if r[1] == 'emit'], [44, 43, 43, 43])

    def test_bad_frame_count(self):
        with self.assertRaises(ValueError):
            self.steps(1)

    def test_tail(self):
        rows = list(read('tail_exchange.csv', FIELDS))
        table = list(report(rows))
        self.assertEqual([r[0] for r in table if r[-1] == 'local'], [20, 48])
        self.assertEqual(sum(r[-1] == 'different' for r in table), 8)
        for broken in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                list(report(broken))

    def test_unsafe_times(self):
        for index, column, value in ((0, 'sum_diffs', 1), (1, 'ns_0', 10),
                                     (0, 'ns_3', 0), (0, 'captured', 0)):
            rows = list(read('tail_exchange.csv', FIELDS))
            rows[index][column] = value
            with self.assertRaises(ValueError):
                list(report(rows))
