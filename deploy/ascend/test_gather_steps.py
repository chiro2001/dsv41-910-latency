import unittest
from gather_steps import chunks,report


class GatherTests(unittest.TestCase):
    def test_positions(self):
        def local(t,delay):
            rows=[(t-1,'other',3),(t+delay,'hcom_allGather',10-delay),
                  (t+12,'engram_host_uva_gather_dequant',3),(t+16,'AivKernel',1)]
            return chunks(rows,t,t+20)
        a=local(1,2)
        b=local(1e7,7)
        self.assertEqual(a[1],('AivKernel',1,6,3,1))
        r=report([[(a,True),(b,False)],[(b,True),(a,False)]],False)
        self.assertEqual((r[0]['gap'],r[0]['hole'],r[0]['slow_call'],r[0]['call']),(4.5,2.5,3,5.5))
        self.assertEqual(r[0]['min_call'],3)
        self.assertEqual(r[0]['slow_hole'],5)
        self.assertEqual(sum(x['gap']+x['call'] for x in r),20)
        self.assertEqual(report([[(a,False)],[(a,False)]],True),[])
        with self.assertRaisesRegex(ValueError,'order'):
            report([[(a,True)],[(b[:-1],True)]],True)
        with self.assertRaisesRegex(ValueError,'masks'):
            report([[(a,True)],[(a,False)]],True)

    def test_overlapping(self):
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            chunks([(0,'hcom_allGather',6),(5,'AivKernel',4)],0,10)
