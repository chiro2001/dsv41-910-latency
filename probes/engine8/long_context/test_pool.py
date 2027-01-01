import csv
import unittest
from memory import ROOT
from pool import blocks, plan, verify_history, POOL_BLOCK_BYTES


class PoolTest(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(verify_history(), 15)
        self.assertEqual(POOL_BLOCK_BYTES, 540928)
        self.assertEqual(blocks(8192), 439)
        self.assertEqual(1127293952 // POOL_BLOCK_BYTES, 2084)
        self.assertEqual(2084 * 8192 // blocks(8192), 38888)

    def test_plan(self):
        with (ROOT / 'pool.csv').open() as f:
            self.assertEqual(list(csv.reader(f)), [list(map(str, row)) for row in plan()])
        self.assertEqual(blocks(132224), 1408)
        self.assertEqual(blocks(525440), 4480)
        self.assertEqual(blocks(525440, 512), 4216)
        self.assertEqual(blocks(132225), blocks(132224) + 1)
        self.assertGreater(blocks(8192), blocks(8192, 512))
        with self.assertRaises(ValueError):
            blocks(0)
