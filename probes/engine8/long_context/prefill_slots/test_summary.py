from unittest import TestCase
from .summary import PLAN,aggregate,export


class TestSummary(TestCase):
    def setUp(self):
        records=[]
        for size,pair,width in PLAN:
            k=dict(size=size,pair=bool(pair),width=width)
            records.extend([dict(kind='exact',**k,cases=4,elements=24576),
                dict(kind='timed',**k,reps=40,times=dict(base=[20]*6,one=[5,6,7,8,9,10]))])
        records.append({'kind':'done'})
        self.records=records
        self.rows=list(export(records))

    def test_ok(self):
        result=list(aggregate(self.rows))
        self.assertEqual(len(result),9)
        self.assertEqual(result[-1][-4:],(20,7.5,2.66667,2))

    def test_failure(self):
        for k,v in [('fused_us','nan'),('baseline_us',0),('order','BA'),('tile',128),
                    ('iterations',0),('repeat',4),('elements',2048)]:
            with self.subTest(key=k),self.assertRaises(ValueError):
                list(aggregate([dict(self.rows[0],**{k:v}),*self.rows[1:]]))
        with self.assertRaises(ValueError):list(aggregate(self.rows[1:]))
        self.records[0]['cases']=3
        with self.assertRaises(ValueError):list(export(self.records))
