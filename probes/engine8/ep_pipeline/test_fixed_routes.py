import unittest
from pathlib import Path

import numpy as np

from column_probe import schedule
from fixed_routes import overlay, packed, representative, stats
from ladder import workload
from balance_routes import balance
from scale_kernel import kernels
from placement import evaluate, placement, rows


class TestFixedRoutes(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(27)
        self.ids=np.stack([rng.choice(384,6,replace=False) for _ in range(240)]).reshape(40,6,6)
        self.ids[0]=[0,31,32,47,48,383]
        self.ids[1]=[378,379,380,381,382,383]

    def test_matches_w2_controls(self):
        for world in (1,2,4,8):
            result=packed(self.ids,world,True)
            self.assertEqual(result.dtype,np.int32)
            x=result[0,:,:36].reshape(40,6,6)
            np.testing.assert_array_equal(stats(x)[:,:world].max(axis=1),stats(self.ids).max(axis=1))
            np.testing.assert_array_equal(x%48,self.ids%48)
            if world==8:
                np.testing.assert_array_equal(x,self.ids)
            for r in range(world):
                np.testing.assert_array_equal(schedule(x,r,8),workload(self.ids,r,world,False))
                np.testing.assert_array_equal(result[r,:,:36],x.reshape(40,36))
                bits=result[r,:,36:].copy().view('<u8')
                for i,row in enumerate(x.reshape(-1,6)):
                    actual=[j for j in range(48) if int(bits.flat[i]) & (1<<j)]
                    self.assertEqual(actual,sorted(int(t)%48 for t in row if t//48==r))

    def test_ideal_balance(self):
        b=balance(self.ids)
        for x,y in zip(self.ids,b,strict=True):
            np.testing.assert_array_equal(np.equal.outer(x.ravel(),x.ravel()),
                                          np.equal.outer(y.ravel(),y.ravel()))
        self.assertTrue((np.ptp(stats(b),axis=1)<=1).all())

    def test_static_layout(self):
        x=rows(np.stack([self.ids,self.ids[:,::-1]]))
        self.assertTrue((x.sum(-1)==36).all())
        m=placement(x)
        self.assertTrue((np.sort(m)==np.arange(384)).all())
        data=evaluate(x,m)
        self.assertGreaterEqual(data['peak'],data['ideal'])
        self.assertGreaterEqual(data['peak_rows'],data['peak'])
        m[3,0]=m[3,1]
        with self.assertRaises(ValueError):
            evaluate(x,m)

    def test_transport(self):
        for n in (1,2,4):
            s=kernels(n)
            self.assertIn(f'v<{8//n}',s['wire.asc'])
            self.assertIn('return 7;',s['merge.asc'])
            if n>1:
                self.assertIn(f'constexpr int P={n};',s['hop.asc'])
                self.assertIn(f'int order=block%{n-1};',s['wire.asc'])
        with self.assertRaises(ValueError):
            kernels(8)

    def test_natural_and_selection(self):
        a=packed(self.ids,2,False)
        np.testing.assert_array_equal(a[1,:,:36],self.ids.reshape(40,36))
        self.assertEqual(representative(np.stack([self.ids]*2)),0)
        with self.assertRaises(ValueError):
            packed(self.ids,3,True)
        self.ids[1,0,0]=383
        with self.assertRaises(ValueError):
            stats(self.ids)

    def test_capture_hook_revision(self):
        source=(Path(__file__).parent.parent/'fast8/route.py').read_text()
        updated=overlay(source)
        self.assertIn("load_format=='dummy'",updated)
        self.assertIn('assert owners[j]==owner',updated)
        with self.assertRaises(ValueError):
            overlay(updated)
