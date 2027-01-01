import csv
from pathlib import Path
import unittest

from chunk_hc import compare


class TestHC(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name('chunk_hc.csv').open(encoding='utf-8')as f:
            self.rows=list(csv.DictReader(f))

    def test_boundaries(self):
        data=list(compare(self.rows))
        self.assertEqual([r[1:3]for r in data],[('chain',24),('shadow',10)])
        for r in data:
            self.assertGreaterEqual(r[4],r[5]+r[6])

    def test_invalid(self):
        for i,k,x in [(0,'comparison','shadow'),(1,'elements',4096),(3,'type','float32'),
                      (20,'type','bfloat16'),(23,'run',9),(26,'split_ar',0),(33,'copies',7)]:
            bad=[r.copy() for r in self.rows]
            bad[i][k]=x
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                list(compare(bad))
        with self.assertRaises(ValueError):list(compare(self.rows[:-1]))
