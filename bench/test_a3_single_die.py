"""Regression checks for the published single-DIE request archive."""
import json
import unittest

from a3_single_die import DEFAULT, summarize, validate


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        with DEFAULT.open() as fh:
            self.rows = [json.loads(line) for line in fh]

    def test_pooled(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, avg, p95, norm in [(128, 1012, 6.6296, 7.8212, 703.1),
                                             (2048, 992, 7.0966, 8.2627, 656.8)]:
            steps, mean, _, tail, tps, _ = got['guard', 'pool', length]
            self.assertEqual((steps, round(mean, 4), round(tail, 4), round(tps, 1)), (count, avg, p95, norm))

    def test_missing_and_duplicate(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                validate(rows)

    def test_invalid_sample(self):
        first = self.rows[0]
        for patch in ({'step_ns': first['step_ns'][1:]}, {'step_ns': [0] + first['step_ns'][1:]},
                      {'accepted': first['accepted'] - 1}, {'unexpected': True}):
            with self.assertRaises(ValueError):
                validate([dict(first, **patch)] + self.rows[1:])


if __name__ == '__main__':
    unittest.main()
