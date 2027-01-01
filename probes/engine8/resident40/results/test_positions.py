import unittest

from positions import CAL, TEST, LENGTHS, SEEDS, MODES, SLOTS, SOURCES, C, cases, report, validate_cost


class Positions(unittest.TestCase):
    def test_case_lists(self):
        self.assertEqual([len(cases(x)) for x in (CAL, TEST)], [12, 8])
        self.assertEqual(set(LENGTHS[CAL]) - set(LENGTHS[TEST]), {128, 2048})

    def test_equally_weighted(self):
        frames = {}
        for i, seed in enumerate(SEEDS):
            for mode, length in cases(TEST):
                v = {}
                for n, (build, src) in enumerate(zip(SLOTS, SOURCES, strict=True)):
                    bias = n // 3 + n % 3
                    v[build] = 100 + bias - (src == C) * i, 110 + bias
                frames[seed, mode, length] = v
        rows = list(report(frames))
        self.assertEqual(len(rows), 32)
        for b, mode, length, metric, gain, wins, *rest in rows:
            self.assertEqual((gain, wins), (1.5, 3) if b == C and metric == 'mean' else (0, 0))

    def test_time_guard(self):
        rows = [dict(run=CAL+i, position=i+1, builds=12, seeds=1, verify='shadow', frames=6, calls=1950,
                     batch_s=10, verify_s=4, measure_s=5, remainder_s=1, cumulative_s=12+11*i,
                     wall_s=50, first_s=22, active_s=51) for i in range(4)]
        validate_cost(rows, CAL)
        for bad in (dict(verify='fast'), dict(calls=1722), dict(wall_s=100), dict(batch_s=9)):
            with self.assertRaises(ValueError):
                validate_cost([dict(rows[0], **bad), *rows[1:]], CAL)
