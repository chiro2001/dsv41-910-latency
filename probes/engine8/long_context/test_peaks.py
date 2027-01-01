import unittest
from peaks import summary


class PeakTest(unittest.TestCase):
    def test_paired(self):
        s = summary()
        self.assertAlmostEqual(s['first_gib'], 58.688, places=3)
        self.assertAlmostEqual(s['second_gib'], 60.628, places=3)
        self.assertAlmostEqual(s['growth_pct'], 3.307, places=3)
        self.assertEqual(s['first_free_mib'], 2307)
        self.assertEqual(s['second_free_mib'], 321)
        self.assertAlmostEqual(s['excess_mib'], 785.389, places=3)
        self.assertAlmostEqual(s['largest_sampling_gap_ms'], 926.422, places=3)
