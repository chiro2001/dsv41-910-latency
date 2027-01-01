from unittest import TestCase
from scatter_compare import compare,read


class RealScatter(TestCase):
    def setUp(self):
        self.rows=read('scatter_runs.csv')
        self.customers=read('scatter_requests.csv')

    def test_pairs(self):
        groups=list(compare(self.rows,self.customers))
        self.assertEqual(len(groups),6)
        for i in (0,3):
            a,b,c=groups[i:i+3]
            self.assertEqual((a[5],b[8]),(1,1))
            self.assertAlmostEqual(c[8],b[3]/c[3],places=5)
            self.assertAlmostEqual(c[5],a[3]/c[3],places=5)
            self.assertAlmostEqual(c[11],(c[9]+c[10])/2,places=4)

    def test_reject(self):
        for key,value in [('diff',1),('controls',0),('calls',0),('nonfinite',1),('mode','check'),
                          ('shards',0),('replays',64),('free_mib',0),('accepted',-1)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                bad=self.rows.copy()
                bad[2]=dict(bad[2],**{key:value})
                list(compare(bad,self.customers))
        with self.assertRaises(ValueError):
            list(compare(self.rows,self.customers[1:]))
