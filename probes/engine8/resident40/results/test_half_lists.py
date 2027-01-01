from pathlib import Path
import unittest

from flat_pairs import frames, paired
from half_lists import check, ledger


class TestPlan(unittest.TestCase):
    def test_order(self):
        self.assertEqual(check(), 4092)
        for bad in ((0, 5, 1), (37, 0, 1), (12, 12, 6)):
            with self.assertRaises(ValueError):
                list(ledger(*bad))

    def test_results(self):
        rows = frames(Path(__file__).resolve().parent, 2363)
        for n in range(2351, 2363):
            self.assertEqual(paired(rows, 2316, n)[2:], (0, 0))
        self.assertEqual(paired(rows, 2357, 2358)[2:], (14, 14))
