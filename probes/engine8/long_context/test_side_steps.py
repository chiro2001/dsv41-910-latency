import unittest

from decode_clock import load
from projection_steps import mixed_counts
from side_steps import HEADER, compare, report, streams


class MultiStreamTest(unittest.TestCase):
    def test_spans(self):
        rows = list(report())
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(len(row) == len(HEADER) for row in rows))
        self.assertEqual([(r[0], r[2], r[-2], r[-1]) for r in rows if r[1] == 'span'],
                         [(1, 45, 1.401099, 1.503468), (2, 44, 1.39704, 1.387649),
                          (4, 44, 1.831916, 1.833924), (8, 44, 1.906758, 1.91751)])

    def test_returns(self):
        rows = [r for r in report() if r[1] == 'emit']
        self.assertEqual([r[2] for r in rows], [44, 43, 43, 43])
        self.assertEqual([r[-2] for r in rows], [1.403053, 1.370565, 1.806339, 1.855771])

    def test_single_mhc(self):
        rows = list(report(mhc=True))
        self.assertEqual(len(rows), 20)
        self.assertEqual([(r[0], r[2], r[-2], r[-1]) for r in rows if r[1] == 'span'],
                         [(1, 45, 2.394279, 2.361232), (2, 44, 0.128036, 0.061584),
                          (4, 44, -0.036853, 0.123047), (8, 44, 0.041588, -0.027099)])

    def test_dual(self):
        rows = list(report(dual=True))
        self.assertEqual([(r[0], r[2], r[-2], r[-1]) for r in rows if r[1] == 'span'],
                         [(1, 45, 0.087668, 0.014541), (2, 44, 2.243881, 2.284668),
                          (4, 44, 0.060452, -0.010987), (8, 44, 0.158835, 0.196014)])
        with self.assertRaises(ValueError):
            report(mhc=True, dual=True)

    def test_index(self):
        rows = list(report(index=True))
        self.assertEqual([(r[0], r[2], r[-2], r[-1]) for r in rows if r[1] == 'span'],
                         [(1, 45, 0.293617, 0.204041), (2, 44, 0.30846, 0.343384),
                          (4, 44, 0.455358, 0.243744), (8, 44, 0.427657, 0.465881)])
        for other in ('mhc', 'dual'):
            with self.assertRaises(ValueError):
                report(index=True, **{other: True})

    def test_missing_frame(self):
        sizes = mixed_counts(list(streams()))
        trial = list(load('side_step_frames.csv'))
        with self.assertRaises(ValueError):
            list(compare(sizes, load('projection_mixed_frames.csv'), trial[1:]))
