import csv
from pathlib import Path
import unittest
from ffn_windows import summarize


class TestWindows(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name('ffn_timings.csv').open() as f:
            self.rows=list(csv.DictReader(f))

    def test_rows(self):
        data=list(summarize(self.rows))
        self.assertEqual(len(data),8)
        self.assertEqual([a[1]for a in data if a[3]==''],[64,256])

    def test_malformed(self):
        for k,v in [('chunk',5),('neighbor_us',''),('return_us','nan'),
                    ('w1act_us',1e10),('split_overlap_cap_us',1e10),('comm_finalize_us',-1)]:
            with self.subTest(k=k),self.assertRaises(ValueError):
                list(summarize([dict(self.rows[0],**{k:v}),*self.rows[1:]]))
