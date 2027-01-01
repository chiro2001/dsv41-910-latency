import unittest
from pathlib import Path
from random import Random

from early_release import compare_replay, early, queue_gain


class Release(unittest.TestCase):
    def test_eligible(self):
        rng = Random(2244)
        for _ in range(256):
            ids = rng.choices(range(384), k=36)
            for k in (4, 8, 12, 16):
                slots = early(ids, k)
                for base in (0, 192):
                    group = [e for e in ids if base <= e < base + 192]
                    first = [ids[i] for i in slots if base <= ids[i] < base + 192]
                    self.assertEqual(sorted(group)[:k], first)
                    self.assertTrue(set(first) <= set(sorted(set(group))[:k]))
        self.assertEqual(early([10]*36, 8), list(range(8)))

    def test_later_wait_can_absorb_gain(self):
        a = [(3.1, 1, 8)]
        self.assertAlmostEqual(queue_gain(a), 3)
        self.assertEqual(queue_gain(a + [(2.1, 1, 0)]), 0)
        self.assertEqual(queue_gain(a + [(0.1, 1, 0)]), 0)
        self.assertAlmostEqual(queue_gain(a + [(0.1, 1, 0)], slack=True), 3)
        self.assertAlmostEqual(queue_gain(a + [(2.2, 2, 4)]), 4)
        with self.assertRaises(ValueError):
            queue_gain([(float("nan"), 2, 4)])

    def test_matched_frames(self):
        self.assertEqual(len(compare_replay(Path(__file__).resolve().parent)), 16)
