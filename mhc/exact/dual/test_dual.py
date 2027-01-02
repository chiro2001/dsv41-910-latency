from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from generate import generate
from report import read, summary, CHECKS, TIMES


class Dual(unittest.TestCase):
    def setUp(self):
        self.checks = read('checks.csv', CHECKS)
        self.times = read('timings.csv', TIMES)

    def test_report(self):
        rows = list(summary(self.checks, self.times))
        self.assertEqual(rows[0][1:], [16655600, 47.880918, 21.776465, 26.10285, 16])
        self.assertEqual(rows[1][1:], [19986720, 46.887951, 21.773887, 25.107288, 16])

    def test_invalid(self):
        for field in range(3, 13):
            rows = [c[:] for c in self.checks]
            rows[-1][field] = '1'
            with self.assertRaises(ValueError):
                list(summary(rows, self.times))
        for field, value in ((0, '12'), (1, '2'), (2, '0'), (3, 'nan'), (4, '0')):
            rows = [r[:] for r in self.times]
            rows[0][field] = value
            with self.assertRaises(ValueError):
                list(summary(self.checks, rows))

    def test_layout(self):
        exact = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            generate(exact/'dual'/'..', d)
            self.assertIn('n==10 || n==12', (d/'binding.cpp').read_text())
            self.assertIn('constexpr int S = 4;', (d/'stages.h').read_text())
            self.assertIn('rm[(t%8)*8]', (d/'vector.h').read_text())
            for n in (10, 12):
                self.assertLessEqual(4*n, 48)
                for t in range(n):
                    for i in range(20):
                        start = 256*i + t*16 + (t//8)*8
                        self.assertEqual(start+t%8, 256*i + t*17)
                        self.assertLessEqual(start+8, 20*256)
