import tempfile
import unittest
from pathlib import Path

from paired_queue import replay, shape

HERE = Path(__file__).resolve().parent


class TestPairedQueue(unittest.TestCase):
    def test_conditions(self):
        def cells(build, n, t):
            return {77: {build: {("mixed", 128): (t, t + 1, n)}}}
        original = shape(cells(600, 20, 13))
        self.assertEqual(original, shape(cells(600, 20, 12)))
        self.assertNotEqual(original, shape(cells(600, 16, 13)))
        self.assertNotEqual(original, shape(cells(601, 20, 13)))

    def test_nonadjacent(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                replay(Path(folder), 1789, 1792)

    @unittest.skipUnless((HERE / "queue-1790.csv").is_file(), "需要首轮和补测数据")
    def test_joint(self):
        result = replay(HERE, 1789, 1790)
        self.assertEqual(result["widths"], [20, 16])
        self.assertEqual(result["calls"], 2844)
        self.assertIn(1767, result["selected"]["builds"])
        self.assertLess(result["time_to_both_ranks_in_worker_s"], result["joint_s"])

    @unittest.skipUnless((HERE / "queue-1793.csv").is_file(), "需要两次冷启动数据")
    def test_cold(self):
        a = replay(HERE, 1789, 1790, [1792, 1793])
        self.assertAlmostEqual(a["split_s"] - a["joint_s"], a["saved_s"])
        for pair in ([1792, 1792], [1793, 1792]):
            with self.assertRaises(ValueError):
                replay(HERE, 1789, 1790, pair)
