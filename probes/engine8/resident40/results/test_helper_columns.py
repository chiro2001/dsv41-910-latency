import unittest
from pathlib import Path

from helper_columns import verify, compare


class Columns(unittest.TestCase):
    def test_paired(self):
        a, b = verify(Path(__file__).parent)
        self.assertAlmostEqual(compare(a, 'original', 'cross_keep4')[-1][0], 89.86, places=2)
        self.assertEqual(compare(b, 'original', 'online4')[-1][1], 8)
        self.assertEqual(compare(b, 'original', 'online4')[1][1], 0)
        self.assertAlmostEqual(compare(b, 'original', 'online4')[-1][0], 48.10, places=2)
        self.assertAlmostEqual(compare(b, 'original', 'online4')[1][0], -25.51, places=2)
        b.pop((128, 77, 0))
        with self.assertRaises(ValueError):
            compare(b, 'original', 'online4')
