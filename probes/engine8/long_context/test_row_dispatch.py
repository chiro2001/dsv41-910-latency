import unittest
import numpy as np

import row_dispatch as route
from row_simulate import plan,simulate,mismatches
from row_traffic import reduce_rows


class TestRowDispatch(unittest.TestCase):
    def test_skew(self):
        for skew in (False,True):
            data=plan(skew=skew)
            native=simulate(data,False)
            self.assertFalse(mismatches(native,simulate(data,True)))
            self.assertTrue(mismatches(native,simulate(data,True,'row')))
            with self.assertRaises(RuntimeError):
                simulate(data,True,'source')

    def test_identity(self):
        for rank in range(8):
            sent=np.asarray(route.codes(rank))
            counts=[0]*8
            counts[rank]=256
            got=route.marker_rows(sent,counts)
            np.testing.assert_array_equal(got,np.arange(256)+rank*256)
            sent[0,0]=256
            with self.assertRaises(RuntimeError):
                route.marker_rows(sent,counts)

    def test_traffic(self):
        example=dict(run=1,input=8192,layers=80,routed_rows=983040,local_rows=0,
                     checked_fields=15,mismatches=0,max_busiest_rows=1536,sum_busiest_rows=122880)
        row,=reduce_rows([example])
        self.assertEqual(row[3],983040*5124)
        self.assertEqual(row[4],983040*32)
        self.assertEqual(row[-1],1)
        for k,v in [('checked_fields',14),('max_busiest_rows',20000),('routed_rows',0),('local_rows',-1)]:
            with self.subTest(k=k),self.assertRaises(ValueError):
                list(reduce_rows([dict(example,**{k:v})]))

    def test_performance_gate(self):
        from row_time import compare, load
        rows=load('row_pairs.csv')
        native=load('native_calls.csv')
        reference,candidate=list(compare(rows,native))
        self.assertLess(candidate[3],1)
        for key,val in [('checked','1'),('native','1'),('replaced','0'),('drafts','0'),
                        ('mode','check'),('elapsed_s','nan'),('free_mib','512')]:
            bad=[dict(r) for r in rows]
            bad[-2][key]=val
            with self.subTest(k=key),self.assertRaises(ValueError):
                list(compare(bad,native))
