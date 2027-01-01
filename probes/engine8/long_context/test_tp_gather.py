from copy import deepcopy
import unittest

import tp_gather as bench


class GatherTest(unittest.TestCase):
    def setUp(self):
        self.data=[dict(rank=i,rounds=20,ok=True,
                   rows=[dict(order=j,mode=m,wall_us=(2 if m=='list' else 1)*(i+1),npu_us=9-i)
                         for j,m in enumerate(bench.ORDER)])for i in range(8)]

    def test_aggregate(self):
        rows=[dict(zip(('order','mode',*bench.FIELDS),r))for r in bench.reduce_reports(self.data)]
        wall,npu=bench.summary(rows)
        self.assertEqual(wall[1:], (16,16,16,8,2,8,8,8))
        self.assertEqual(npu[1:], (16,0,9,9,1,0,0,0))

    def test_reject(self):
        for name,value in [('rounds',19),('ok',False),('rank',1)]:
            bad=deepcopy(self.data)
            bad[0][name]=value
            with self.assertRaises(ValueError):
                list(bench.reduce_reports(bad))
        for name,value in [('order',1),('mode','tensor'),('wall_us',float('nan'))]:
            bad=deepcopy(self.data)
            bad[1]['rows'][0][name]=value
            with self.assertRaises(ValueError):
                list(bench.reduce_reports(bad))
