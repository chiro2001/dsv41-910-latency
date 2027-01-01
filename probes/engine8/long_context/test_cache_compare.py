from unittest import TestCase
from cache_compare import ARMS,compare,verify,read


class CacheTest(TestCase):
    def setUp(self):
        self.runs=read('cache_runs.csv')
        self.requests=read('cache_requests.csv')

    def test_both_sequences(self):
        results=list(compare(self.runs,self.requests))
        self.assertEqual(len(results)*2,len(self.runs))
        for row in results:
            self.assertAlmostEqual(row[3]*row[4],256*row[1],places=4)
            self.assertAlmostEqual(row[10],(row[8]+row[9])/2,places=5)
            if row[2]==ARMS[row[1]][0]:
                self.assertEqual(row[8:11],(0,0,0))
            if row[2]=='baseline':
                self.assertEqual(row[5:8],(1,1,1))

    def test_fail(self):
        for key,value in [('slot_checked',0),('ring_checked',0),('pure_ring',1),('compressed',2),
                          ('ordinary',5),('shared',7),('mixed_ring',2),('shards',1)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify(dict(self.runs[4],**{key:value}))
        for key,value in [('mode','check'),('accepted',1),('case',15),('peak_ratio',1.04)]:
            rows=[*self.runs]
            rows[1]=dict(rows[1],**{key:value})
            with self.subTest(key=key),self.assertRaises(ValueError):
                list(compare(rows,self.requests))
