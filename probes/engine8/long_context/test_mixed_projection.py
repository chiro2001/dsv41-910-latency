import csv
from pathlib import Path
import unittest

from mixed_projection import summary


class Projection(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name('mixed_projection.csv').open(encoding='utf8') as f:
            self.rows=list(csv.DictReader(f))

    def test_times(self):
        self.assertEqual(list(summary(self.rows)),[(599.259,144.227,.23638,8),(653.719,151.681,.22809,8)])

    def test_reject(self):
        for key,value in [('round','2'),('active','0'),('group','9'),('unique','17'),('eager_us','nan')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                list(summary([{**self.rows[0],key:value}]+self.rows[1:]))
        with self.assertRaises(ValueError):list(summary(self.rows[:-1]))
