import csv
import unittest
from pathlib import Path
from vocab_batch.report import footprint, summarize


class TestVocabBatch(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name('vocab_batch').joinpath('samples.csv').open(newline='') as src:
            self.data = list(csv.DictReader(src))

    def test_footprint(self):
        self.assertEqual(footprint(6, 8, 'halfk'), (524288, 24576, 32768))
        self.assertEqual(footprint(5, 4, 'full')[0], 524288)
        self.assertEqual(footprint(6, 2, 'full')[0], 491520)
        with self.assertRaises(ValueError):
            footprint(6, 4, 'halfk')

    def test_shape_winners(self):
        got = {(t,b):p for t,b,p,*_ in summarize(self.data)}
        self.assertEqual(got[6,8], 'halfk')
        for key in ((5,4), (6,4), (5,8)):
            self.assertEqual(got[key], 'native')
        for key in ((5,1),(6,1),(5,2),(6,2)):
            self.assertEqual(got[key], 'full')

    def test_ordered(self):
        path = Path(__file__).with_name('vocab_batch').joinpath('ordered.csv')
        with path.open(newline='') as src:
            rows = list(csv.DictReader(src))
        result = {(t,b):p for t,b,p,*_ in summarize(rows)}
        for row in rows:
            if row['plan'] != 'split':
                self.assertEqual(int(row['bit_diffs']), 0)
        self.assertEqual(result[5,8], 'native')
        self.assertEqual(result[6,8], 'halfk')
        self.assertEqual(sum(plan=='full' for plan in result.values()), 6)

    def test_reject(self):
        for rows in (self.data[:-1], self.data+self.data[:1]):
            with self.assertRaises(ValueError):
                list(summarize(rows))
        wrong = next(row for row in self.data if int(row['bit_diffs']) > 0)
        wrong['us1'] = '0.003'
        with self.assertRaises(ValueError):
            list(summarize(self.data))
