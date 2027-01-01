import unittest
from pathlib import Path

from project_back import RUNS, SEEDS, forecast, project, select

HERE = Path(__file__).resolve().parent


class TestPairedProjection(unittest.TestCase):
    def test_estimates(self):
        r = project(HERE)
        best = r[1862]
        self.assertEqual((best["mean_wins"], best["p95_wins"]), (64, 64))
        self.assertGreater(min(best["worst_us"]), 0)
        self.assertGreater(r[1962]["gain_us"][0], 0)
        self.assertLess(r[1962]["gain_us"][1], 0)

    def test_missing_or_wrong_seed(self):
        rows = select(HERE, RUNS)
        frame = RUNS[0], SEEDS[0], "mixed", 128
        record = rows.pop(frame)
        with self.assertRaises(ValueError):
            forecast(rows, 1862, [7, 7.5])
        rows[(frame[0], SEEDS[1], *frame[2:])] = record
        with self.assertRaises(ValueError):
            forecast(rows, 1862, [7, 7.5])
