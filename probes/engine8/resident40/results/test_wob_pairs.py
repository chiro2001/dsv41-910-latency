import unittest
from wob_pairs import CASES, SEEDS, effects, summarize
from fan_parts import read
from pathlib import Path


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.row = {1862: 200, 1932: 196, 1951: 202, 1952: 194, 1954: 197, 1955: 187}
        self.data = {(run, seed, mode, length): {k: (v, v * 2) for k, v in self.row.items()}
                     for run, seed in enumerate(SEEDS, 1957) for mode, length in CASES}

    def test_effects(self):
        a = effects(self.row)
        self.assertEqual(a["overlap_normal"], 8)
        self.assertEqual(a["overlap_reverse"], 10)
        self.assertEqual(a["interaction"], a["order_vector"] - a["order_full"])
        self.assertEqual(a["combined_vs_baseline"], 13)
        self.assertEqual(a["full_vs_baseline"], -2)

    def test_p95(self):
        out = {k: (v, lo, hi) for k, v, lo, hi in summarize(self.data, 1)}
        self.assertEqual(out["interaction"], ([4] * 4, 4, 4))

    def test_missing_cell(self):
        del next(iter(self.data.values()))[1954]
        with self.assertRaises(ValueError):
            list(summarize(self.data, 0))

    def test_missing_frame(self):
        self.data.popitem()
        with self.assertRaises(ValueError):
            list(summarize(self.data, 0))

    def test_timing_source(self):
        self.assertEqual(len(read(Path(__file__).resolve().parent)), 16)
