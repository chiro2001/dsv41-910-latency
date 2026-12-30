import unittest
import ep_skew


class SkewTests(unittest.TestCase):
    def test_measured_gap_owner_not_independent_maxima(self):
        # A different rank has the largest W1, but never the longest gap.
        rows=[[(100,50,25,25,50)]*200 for _ in range(8)]
        rows[0]=[(140,45,65,30,10)]*200
        data=ep_skew.summarize(rows,dict(mean_gap_ms=4.2,spread_ms=1.4,mean_reduce_ms=1.8))
        m=data['ms_per_step']
        self.assertEqual(m['w1_excess'],-.175)
        self.assertEqual(m['w2_excess'],1.4)
        self.assertEqual(m['other_gap_excess'],.175)
        self.assertEqual(m['reduce_excess'],-1.4)
        self.assertEqual(data['same_max_fraction'],1.)
        self.assertAlmostEqual(data['within_layer_corr'],1.)
        with self.assertRaises(ValueError):
            ep_skew.summarize(rows,dict(mean_gap_ms=4.2,spread_ms=1.5,mean_reduce_ms=1.8))

    def test_aligned_windows(self):
        cycles=[]
        for tick in range(6):
            rows=[]
            for j in range(88):
                t=(tick*88+j)*20
                if j in list(range(1,80,2))+[82,84,86]:
                    rows.extend([(t-12,'MoeGating',1),(t-10,'lx_ep8_gemmILj5120',4),
                                 (t-4,'lx_ep8_gemmILj2304',3)])
                rows.append((t,'hcom_allReduce',2))
            cycles.append((88*20,rows))
        samples=list(ep_skew.unpack(cycles))
        self.assertEqual(samples,[(18,4,3,11,2)]*200)
        import rank_trace
        traces=[cycles]*8
        summary=rank_trace.summarize(traces)
        aggregate=ep_skew.from_traces(traces,summary)
        self.assertEqual(aggregate['windows'],200)
        self.assertEqual(aggregate['ms_per_step']['gap_excess'],0)
        with self.assertRaisesRegex(ValueError,'cycle count'):
            ep_skew.from_traces(traces[:-1]+[cycles[:-1]],summary)
        cycles[2][1].pop(2)
        with self.assertRaisesRegex(ValueError,'Expected one'):
            list(ep_skew.unpack(cycles))
