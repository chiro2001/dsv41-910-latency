import csv
import tempfile
import unittest
from pathlib import Path

from queue_cost import FIELDS, batch, counts, fit, predict, score

HERE = Path(__file__).resolve().parent


class TestQueueCost(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(sum(counts(16)) + 2, 1122)
        self.assertEqual(sum(counts(24)) + 2, 2450)
        self.assertEqual(counts(23), (92, 4324))
        with self.assertRaises(ValueError):
            counts(0)

    def test_cost(self):
        m = fit(HERE)
        y = predict(m, [20] * 4)
        self.assertAlmostEqual(y["queue_wall_s"], 154.896215, places=5)
        first, second = y["rows"][:2]
        self.assertAlmostEqual(first["batch_s"] - second["batch_s"], m["first_extra_s"])
        self.assertGreater(predict(m, [23])["queue_wall_s"], predict(m, [24])["queue_wall_s"])

    def test_holdout(self):
        with self.assertRaises(ValueError):
            score(fit(HERE), batch(HERE, 1758))
        if (HERE / "queue-1780.csv").is_file():
            self.assertEqual(len(score(fit(HERE), batch(HERE, 1780))["batch_error_s"]), 4)

    def test_single_process(self):
        r = batch(HERE, 1758)[0]
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for entries in ([], [r], [{**r, "position": 2}]):
                with (folder / "queue-1755.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    w.writeheader()
                    w.writerows(entries)
                with self.assertRaises(ValueError):
                    batch(folder, 1755)
                if entries == [r]:
                    self.assertEqual(batch(folder, 1755, single=True), entries)
                else:
                    with self.assertRaises(ValueError):
                        batch(folder, 1755, single=True)

    def test_reject(self):
        with self.assertRaises(ValueError):
            predict(fit(HERE), [])
        rows = batch(HERE, 1758)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for k, bad in [("calls", 0), ("before_after_s", 100), ("seeds", 2),
                           ("remainder_s", "nan"), ("queue_wall_s", 0), ("position", 2)]:
                with (folder / "queue-1758.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    w.writeheader()
                    w.writerows([{**rows[0], k: bad}, *rows[1:]])
                with self.assertRaises(ValueError):
                    batch(folder, 1758)
