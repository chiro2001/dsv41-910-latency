import unittest
from pathlib import Path
from first_rank import TRAIN_END, model, estimate, report, validate_later, verify_rows

HERE = Path(__file__).resolve().parent


class TestFirstRank(unittest.TestCase):
    def setUp(self):
        self.rows = verify_rows(HERE)
        self.m = model(HERE, self.rows)

    def test_wait_overlap(self):
        immediate = estimate(self.m, 18)
        during = estimate(self.m, 18, self.m["ready"] / 2)
        self.assertEqual(immediate, during)
        delayed = estimate(self.m, 18, 310)
        self.assertAlmostEqual(delayed["submit_first_s"], delayed["start_first_s"] + 310)
        self.assertAlmostEqual(delayed["queue_after_ready_s"], 310 - self.m["ready"])
        self.assertEqual(delayed["next_hot_s"], immediate["next_hot_s"])

    def test_holdout(self):
        for r in self.rows:
            if r["last"] > TRAIN_END:
                r["start_first_s"] += 100
        self.assertEqual(model(HERE, self.rows), self.m)
        results = report(HERE, 0)
        self.assertEqual(results["held"], 12)
        self.assertAlmostEqual(results["mean_absolute_error_s"], 0.711481, places=5)
        self.assertAlmostEqual(results["max_absolute_error_s"], 2.370865, places=5)

    def test_range(self):
        for width in (12, 15, 24.0, 26):
            with self.assertRaises(ValueError):
                estimate(self.m, width)
        for s in (float("inf"), float("nan"), -1):
            with self.assertRaises(ValueError):
                estimate(self.m, 16, s)

    def test_later_queue(self):
        result, = validate_later(HERE, 1983)
        self.assertEqual(result["run"], 1980)
        self.assertAlmostEqual(result["start_error_s"], 0.778181, places=5)
        self.assertAlmostEqual(result["submit_error_s"], 1.031130, places=5)
        busy, = validate_later(HERE, 1983, 30)
        self.assertEqual(busy["start_error_s"], result["start_error_s"])
        self.assertAlmostEqual(busy["submit_error_s"] - result["submit_error_s"], 30 - self.m["ready"])
        with self.assertRaises(ValueError):
            validate_later(HERE, 1970)
