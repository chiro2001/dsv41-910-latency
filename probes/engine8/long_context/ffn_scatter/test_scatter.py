"""仅本机 CPU，八个工作线程模拟 TP8，与设备脚本共用两条前向路径。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
import numpy as np
from . import bench,checks as c,review

WIDTH=16


class Tensor(np.ndarray):
    device='cpu'

    def clone(self):
        return self.copy()

    def copy_(self,b):
        self[:]=b

    def __add__(self,r):
        return c.bf16(c.fp32(np.asarray(self))+c.fp32(np.asarray(r))).view(Tensor)

    def __imul__(self,s):
        self[:]=c.bf16(c.fp32(np.asarray(self))*s)
        return self


class Eight:
    """同步模拟器故意支持不同规约顺序，避免同逻辑自证。"""
    def __init__(self,reverse=False):
        self.reverse=reverse
        self.inputs=[None]*8
        self.sync=Barrier(8,action=self.combine,timeout=15)
        self.end=Barrier(8,timeout=15)

    def combine(self):
        kind=self.inputs[0][0]
        assert all(x[0]==kind for x in self.inputs)
        a=[np.asarray(x[1]) for x in self.inputs]
        if kind=='ag':
            self.out=np.concatenate(a)
        elif kind=='bc':
            self.out=a[0].copy()
        else:
            if kind=='rs' and self.reverse:
                a=a[::-1]
            z=c.fp32(a[0])
            for x in a[1:]:
                z=c.fp32(c.bf16(z+c.fp32(x)))
            self.out=c.bf16(z)

    def rank(self,rank):
        def call(kind,x):
            self.inputs[rank]=(kind,x)
            self.sync.wait()
            y=self.out
            self.end.wait()
            return y
        def gather(out,x,group):
            assert group is self
            for z,slice_ in zip(out,np.split(call('ag',x),8)):
                z[:]=slice_
        def reduce(x,group):
            assert group is self
            x[:]=call('ar',x)
        def scatter(y,x,op,group):
            assert op==0 and group is self
            y[:]=np.split(call('rs',x),8)[rank]
        def bc(x,src,group):
            assert src==0 and group is self
            x[:]=call('bc',x)
        return NS(all_reduce=reduce,all_gather=gather,reduce_scatter_tensor=scatter,broadcast=bc,ReduceOp=NS(SUM=0))


class Event:
    def __init__(self,enable_timing):
        assert enable_timing
    def record(self):
        pass
    def elapsed_time(self,other):
        return 0.1


def fake(rank,group,mode='plain_add'):
    t=NS(empty=lambda shape,dtype,device:np.empty(shape,dtype).view(Tensor),empty_like=np.empty_like,
         tensor_split=lambda a,n,dim:np.split(a,n,axis=dim),_foreach_add=lambda a,b:[a[0]+b[0]],
         npu=NS(synchronize=lambda:None,Event=Event))
    w=bench.Worker(t,group.rank(rank),group,rank,mode,1.5)
    w.load=lambda v:v.copy().view(Tensor)
    w.bits=lambda v:np.asarray(v)
    w.sample=lambda case,start,n:(c.values(case,rank,start,n,width=WIDTH),
        c.values(case,rank,start+rank*n//8,n//8,True,WIDTH))
    return w


def rows(reverse=False):
    group=Eight(reverse)
    def run(rank):
        worker=fake(rank,group,'foreach_add' if reverse else 'plain_add')
        records,cross=[],[]
        for case in c.CASES:
            pieces=[]
            for n,start in c.FRAMES:
                pair=worker.sample(case,start,n)
                previous=None
                for order in c.ORDERS:
                    sample=worker.capture(pair,order)
                    checks=c.compare(case,rank,start,n,sample,previous,width=WIDTH)
                    records.append(dict(n=n,start=start,case=case,order=order,checks=checks))
                    if previous is None:
                        previous={k:sample[k] for k in c.CROSS}
                pieces.append(previous)
            cross.append(dict(case=case,checks=c.cross_differences(pieces)))
        return dict(rank=rank,correctness=records,cross=cross,settings=dict(HCCL_DETERMINISTIC='true',
                    HCCL_BUFFSIZE='256'),group=list(range(8)),backend='hccl',timing_failure=None)
    with ThreadPoolExecutor(8) as pool:
        logs=list(pool.map(run,range(8)))
    gate=all(c.all_ok(w['correctness']) for w in logs)
    for row in logs:
        row['plan']=c.config('foreach_add' if reverse else 'plain_add',1.5)
        row['gate']=gate
        row['rows']=[dict(n=n,order=i,mode=mode,wall_us=20+row['rank']-2*(mode=='B'),
                          npu_us=15+row['rank']-4*(mode=='B'))
                     for n in (2048,4096) for i,mode in enumerate(''.join(c.BLOCKS))] if gate else []
    return logs


def audit(logs):
    with patch.object(review,'WIDTH',WIDTH):
        return review.audit_rows(logs,logs[0]['plan'])


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good=rows()
        cls.bad=rows(True)

    def test_rounding(self):
        v=np.array([1,1+2**-8,1+3*2**-8,-0.,-1-2**-8],dtype=np.float32)
        self.assertEqual(c.bf16(v).tolist(),[0x3f80,0x3f80,0x3f82,0x8000,0xbf80])
        z=np.zeros((64,3),np.uint16)
        b=z.copy()
        b[3]=[0x8000,0x7fc0,0x3f80]
        d=c.difference(z,b)
        self.assertEqual((d['different_elements'],d['nonfinite'],d['ulp0']),(3,1,1))
        self.assertFalse(c.exact(d))
        self.assertFalse(c.exact(c.difference(b,b)))
        with patch.object(review,'WIDTH',3):
            review.verify(d,64)

    def test_identity(self):
        for case in c.CASES:
            a=c.values(case,2,0,4096,width=64)
            self.assertTrue(np.array_equal(a,np.concatenate([c.values(case,2,i,2048,width=64) for i in (0,2048)])))
            def route(n):
                return np.concatenate([c.values(case,r,i+r*n//8,n//8,True,64)
                                       for i in range(0,4096,n) for r in range(8)])
            self.assertTrue(np.array_equal(route(2048),route(4096)))
        # 检查真实宽度，确保三元组生成跨过全部微量档和正反号。
        cancel=np.array([c.fp32(c.values('cancel',r,0,64)[0]) for r in range(8)])
        self.assertTrue((np.count_nonzero(cancel,axis=0)==3).all())
        self.assertTrue({2.**-k for k in (8,9,24,25)}<=set(np.abs(cancel).ravel()))

    def test_partitions(self):
        z=np.zeros((4096,4),np.uint16)
        a=z.copy()
        a[128:-128,1]=1
        mismatch=c.hypothesis(c.difference(z,a),True)
        self.assertEqual(mismatch['16'],0)
        self.assertTrue(all(mismatch[k]>0 for k in ('4','8','32')))
        self.assertEqual(c.hypothesis(c.difference(z,a),False)['16_mod8_vs_8'],256)

    def test_agree(self):
        result=audit(self.good)
        self.assertTrue(result['gate'])
        self.assertEqual(result['failures'],{})
        for n in (2048,4096):
            row=result['timing'][n]['npu_us']
            self.assertEqual((row['native'],row['candidate'],row['wins'],row['pairs']),(22,18,16,16))
            self.assertEqual(row['fwd_us'],row['rev_us'])

    def test_disagree(self):
        summary=audit(self.bad)
        self.assertFalse(summary['gate'])
        self.assertIsNone(summary['timing'])
        self.assertTrue(summary['failures']['ar_rs'])
        self.assertTrue(summary['failures']['slice_rs'])
        self.assertTrue(any(d['case']=='cancel' and d['rank0']['different_elements'] for d in summary['same']))
        self.assertFalse(any(d['case']=='integer' and d['rank0']['different_elements'] for d in summary['same']))
        self.assertFalse(any('integer' in k for k in summary['failures']))

    def test_stop(self):
        w=fake(0,Eight())
        w.validate=lambda:(self.bad[0]['correctness'],[])
        w.vote=lambda local:local
        w.speed=lambda n:self.fail('未通过不应计时')
        self.assertEqual(w.execute()['rows'],[])
        w.validate=lambda:(self.good[0]['correctness'],[])
        w.speed=lambda n:([1,2],None) if n==2048 else ([],{'reason':'last'})
        self.assertEqual(w.execute()['rows'],[])

    def test_timing(self):
        w=fake(0,Eight())
        w.vote=lambda ok:ok
        x,y=w.sample('normal',0,c.HALF)
        calls=[]
        def operation(mode,a,b):
            self.assertTrue(np.array_equal(a,x) and np.array_equal(b,y))
            calls.append(mode)
            a[:]=b[0]
            b[:]=0
            return x.copy()
        w.paths.run=operation
        w.capture=lambda *a:dict(native=x)
        with patch.object(bench,'compare',return_value={}):
            records,stop=w.speed(c.HALF)
        self.assertIsNone(stop)
        self.assertEqual(len(records),32)
        self.assertEqual(len(calls),36*c.ROUNDS)
        self.assertEqual(''.join(calls[::c.ROUNDS]),'ABBA'+''.join(c.BLOCKS))

    def test_reject(self):
        for good,change in (
            (False,lambda r:r.update(rows=[{}])),(False,lambda r:r.update(gate=True)),
            (True,lambda r:r['correctness'].pop()),(True,lambda r:r['rows'][1].update(mode='A')),
            (True,lambda r:r['correctness'][0]['checks']['ar_rs'].update(first=4)),
            (True,lambda r:r.update(rank=9))):
            data=deepcopy(self.good if good else self.bad)
            change(data[4])
            with self.assertRaises(ValueError):
                audit(data)

    def test_timing_failure(self):
        data=deepcopy(self.good)
        a=np.zeros((2048,WIDTH),np.uint16)
        b=a.copy()
        b[1,2]=1
        for i,w in enumerate(data):
            w['timing_failure']=dict(reason='last',n=2048,order=3,last=c.difference(a,b if i==3 else a))
            w['rows']=[]
        result=audit(data)
        self.assertTrue(result['timing_failure'])
        self.assertIsNone(result['timing'])
        data[3]['timing_failure']['last']=c.difference(a,a)
        with self.assertRaises(ValueError):
            audit(data)

    def test_vote(self):
        w=fake(0,Eight())
        w.validate=lambda:(self.good[0]['correctness'],[])
        w.vote=lambda local:False
        w.speed=lambda n:self.fail('其他路失败，本路不应继续')
        self.assertEqual(w.execute()['rows'],[])


if __name__=='__main__':
    unittest.main()
