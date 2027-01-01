"""CPU 复算、损坏记录拒绝、行映射和存储语义测试。"""
from unittest import TestCase, main, skipIf
from unittest.mock import patch

if __package__:
    from . import results as r, checks as c, bench
else:
    import results as r, checks as c, bench

try:
    import numpy as np
except ImportError:
    np = None


class Release(TestCase):
    def test_gate(self):
        gate, table = r.audit()
        self.assertEqual(gate, {a: a not in ('full','p8') for a in c.ARMS})
        acc = r.read('accuracy.csv')
        self.assertEqual(len(acc), 42)
        self.assertEqual(sum(int(x['comparisons']) for x in acc), 1240)
        self.assertEqual(sum(int(x['elements_checked']) for x in acc), 26_004_684_800)
        self.assertEqual(len(r.read('bands.csv')), 184)
        self.assertTrue(all(x['misses']=='0' for x in acc))
        self.assertEqual(len(r.read('segments.csv')), 576)
        self.assertEqual(len(table), 36)
        self.assertTrue(all(x['pairs']=='16' for x in table))
        self.assertTrue(all(gate[x['a']] and gate[x['b']] for x in table))
        self.assertFalse(any({x['a'], x['b']}=={'p16','p32'} for x in table))

    def test_observed(self):
        acc = r.read('accuracy.csv')
        for case, expected in [('normal',(11_512_040,5_224_009)), ('cancel',(8_951_040,4_368_384))]:
            for arm, n, e in zip(('full','p8'),(3840,2048),expected):
                rows = [x for x in acc if x['case']==case and x['arm']==arm]
                self.assertEqual(len(rows),2)
                for row in rows:
                    self.assertEqual(tuple(int(row[k]) for k in
                                           ('first','last','different_rows','different_elements')),
                                     (128,3967,n,e))

    def test_position_set(self):
        for arm in c.ARMS:
            mapped = [c.destinations(arm,i) for i in range(c.FULL)]
            n = c.HALF if arm in (c.REF,c.COPY,c.INPLACE) else c.FULL
            self.assertEqual(sorted(j for j,_ in mapped), sorted(list(range(n))*(c.FULL//n)))
            mismatch = [i for i,(j,m) in enumerate(mapped) if (i%2048)//128 != j//(m//16)]
            if arm=='full':
                expected = list(range(128,3968))
            elif arm=='p8':
                expected = [i for i in range(4096) if (i//128)%2 != i//2048]
            else:
                expected = []
            self.assertEqual(mismatch, expected)

    def test_direct(self):
        _, table = r.audit()
        a = [x for x in table if (x['a'],x['b'])==('split_ip','p16')]
        keys = ('case','clock','delta_us','saved_pct','wins')
        self.assertEqual([tuple(x[k] for k in keys) for x in a], [
            ('normal','npu_us','6.411028','0.999890','16'),
            ('normal','wall_us','9.297500','1.401334','16'),
            ('cancel','npu_us','4.791999','0.755953','13'),
            ('cancel','wall_us','5.861500','0.892854','15')])
        self.assertTrue(all(float(x[k])>0 for x in a for k in ('fwd_us','rev_us')))
        self.assertNotAlmostEqual(float(a[1]['a_us'])-float(a[1]['b_us']),float(a[1]['delta_us']))

    def test_direction(self):
        rows = []
        for i, arm in enumerate(''.join(c.BLOCKS)):
            forward = i%2==0 and arm=='A' or i%2==1 and arm=='B'
            value = (9 if forward else 3) if arm=='A' else 5
            rows.append(dict(arm=arm, clock=str(value)))
        p = r.paired('synthetic','A','B',rows,'clock')
        self.assertEqual((p['fwd_us'],p['rev_us'],p['delta_us'],p['wins']),
                         ('4.000000','-2.000000','1.000000','8'))

    def test_reject_corruption(self):
        original = r.read
        bad = [
            ('accuracy',0,'workers','7'), ('accuracy',0,'order','1'),
            ('accuracy',0,'comparisons','0'), ('accuracy',0,'elements_checked','1'),
            ('accuracy',0,'peer_diff','1'), ('accuracy',0,'source_diff','1'),
            ('accuracy',0,'oracle_diff',''), ('accuracy',7,'repeat_diff','1'),
            ('accuracy',0,'nonfinite','1'), ('accuracy',17,'first','0'),
            ('accuracy',17,'max_abs','inf'), ('accuracy',17,'ulp1','0'),
            ('accuracy',17,'predicted_rows','0'), ('accuracy',17,'misses','42'),
            ('accuracy',17,'eligible','1'), ('bands',0,'start','1'),
            ('bands',0,'different_rows','1'), ('bands',0,'different_elements','1'),
            ('segments',0,'workers','1'), ('segments',0,'rounds','11'),
            ('segments',0,'number','1'), ('segments',0,'arm','split_ip'),
            ('segments',0,'a','full'), ('segments',0,'last_diff','1'),
            ('segments',0,'npu_us','nan'), ('segments',0,'wall_us','-1'),
            ('summary',0,'delta_us','0')]
        for name, i, key, value in bad:
            def corrupt(filename):
                rows = original(filename)
                if filename==name+'.csv':
                    rows[i][key] = value
                return rows
            with self.subTest(name=name,key=key), patch.object(r,'read',corrupt), self.assertRaises(ValueError):
                r.audit()
        for short in r.SCHEMA:
            def missing(filename):
                rows = original(filename)
                return rows[:-1] if filename==short else rows
            with self.subTest(short=short), patch.object(r,'read',missing), self.assertRaises(ValueError):
                r.audit()


@skipIf(np is None, '合成输入与运算体测试需 NumPy')
class Synthetic(TestCase):
    def test_integer_and_random(self):
        size = (0,128,13)
        total = sum(c.fp32(c.values('integer',i,*size)) for i in range(8))
        np.testing.assert_array_equal(total, 8*c.oracle_base(*size)+28)
        for case in c.CASES:
            whole = c.values(case,2,*size)
            pieces = [c.values(case,2,i,64,13) for i in (0,64)]
            self.assertTrue(c.exact(c.difference(whole,np.concatenate(pieces))))
        diff = c.difference(np.zeros((64,1),np.uint16),np.full((64,1),0x8000,np.uint16))
        self.assertEqual((diff['different_elements'],diff['ulp0']),(64,64))
        self.assertFalse(c.exact(diff))

    def test_cancellation(self):
        samples = np.stack([c.fp32(c.values('cancel',i,0,64,8*336))[0] for i in range(8)])
        self.assertTrue(np.all(np.count_nonzero(samples,axis=0)==3))
        self.assertTrue(np.all((samples==1).sum(axis=0)==1))
        self.assertTrue(np.all((samples==-1).sum(axis=0)==1))
        tiny = np.repeat([2.**(-i) for i in (8,9,24,25)],336)
        np.testing.assert_array_equal(samples.sum(axis=0,dtype=np.float64),np.r_[tiny,-tiny])

    def test_path_body(self):
        # 用第二列标记传入规约的位置。该替身不模拟规约树或浮点舍入。
        class Tensor:
            def __init__(self, data):
                self.data = data
            def __getitem__(self, key):
                return Tensor(self.data[key])
            def clone(self):
                return Tensor(self.data.copy())
            def view(self, *shape):
                return Tensor(self.data.reshape(shape))
            def transpose(self, a, b):
                return Tensor(self.data.swapaxes(a,b))
            def contiguous(self):
                return Tensor(np.ascontiguousarray(self.data))
            @staticmethod
            def cat(values, dim):
                return Tensor(np.concatenate([x.data for x in values],axis=dim))

        class Dist:
            class ReduceOp:
                SUM = object()

            def all_reduce(self, x, op, group):
                assert op is self.ReduceOp.SUM and group is self
                calls.append(len(x.data))
                x.data[:,1] = np.arange(len(x.data))

        dist = Dist()
        paths = bench.Paths(Tensor,dist,dist)
        source = np.stack([np.arange(c.FULL),np.full(c.FULL,-1)],axis=1)
        with patch.object(bench,'WIDTH',2):
            for arm in c.ARMS:
                calls = []
                x = Tensor(source.copy())
                y = paths.run(arm,x)
                self.assertEqual(calls,[2048,2048] if arm in (c.REF,c.COPY,c.INPLACE) else [4096])
                self.assertEqual(x is y,arm==c.INPLACE)
                self.assertEqual(np.shares_memory(x.data,y.data),arm==c.INPLACE)
                self.assertTrue(y.data.flags.c_contiguous)
                if arm!=c.INPLACE:
                    np.testing.assert_array_equal(x.data,source)
                np.testing.assert_array_equal(y.data[:,0],source[:,0])
                np.testing.assert_array_equal(y.data[:,1],[c.destinations(arm,i)[0] for i in range(c.FULL)])


if __name__=='__main__':
    main()
