"""用合成数据测试量化顺序和通信异常清理。"""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
import numpy as np
import row_dispatch as r
from row_simulate import quant


class Tensor:
    device = NS(type='npu')

    def __init__(self, v):
        self.v = np.asarray(v)

    @property
    def shape(self):
        return self.v.shape

    @property
    def dtype(self):
        return self.v.dtype

    def numel(self):
        return self.v.size

    def is_contiguous(self):
        return self.v.flags.c_contiguous

    def __getitem__(self, k):
        return Tensor(self.v[k])

    def __mul__(self, x):
        return Tensor(self.v * x)

    def __add__(self, x):
        return Tensor(self.v + x.v)

    def index_select(self, dim, ids):
        return Tensor(np.take(self.v, ids.v, axis=dim))

    def to(self, dtype):
        return Tensor(self.v.astype(dtype))


def exercise(variant,events,fail=False):
    t=NS(int32=np.int32,int64=np.int64,int8=np.int8,float32=np.float32,bfloat16=np.float16)
    full=np.random.default_rng(42).standard_normal((r.N,r.D)).astype(np.float16)
    idx=np.array([0,1,255,256,2047,1666,0,256],np.int32)
    m=len(idx)
    z=lambda n:Tensor(np.zeros(n,np.int32))
    packet=np.zeros((m,r.C),np.float16)
    packet[:,:2]=np.column_stack((idx%r.LOCAL,idx//r.LOCAL))

    class Incoming:
        def __getattr__(self,k):
            if 'wait' not in events:raise AssertionError('早读')
            return getattr(Tensor(packet),k)
        def __getitem__(self,k):
            if 'wait' not in events:raise AssertionError('早读')
            return Tensor(packet[k])

    def transfer(*args):
        events.append('submit')
        return args[0],Incoming(),NS(wait=lambda:events.append('wait'))

    def dynamic(x,**kwargs):
        events.append(x.shape[0])
        if fail:raise ValueError('量化失败')
        return tuple(Tensor(v) for v in quant(x.v.astype(np.float32)))

    mod=NS(async_all_to_all=transfer,DeviceOperator=NS(npu_dynamic_quant=dynamic),
           MoEAllToAllCombineMetadata=NS,MoETokenDispatchOutput=NS)
    def pre(*args):
        return Tensor(np.empty((r.S,r.C),np.float16)),z(r.S),z(r.EXPERTS),[],[],z(m),None,None
    class Dispatcher:
        ep_group=None
    d=Dispatcher()
    ctl=NS(t=t,mod=mod,variant=variant,pre=pre,post=lambda _,x,s,*a:(x,s,z(m)),marker=None,shadows={d:d})
    data=NS(hidden_states=Tensor(full[:r.LOCAL]),topk_ids=None,topk_weights=None,
            quant=NS(get_dst_type=t.int8,is_mxfp=False))
    out=r.candidate(ctl,{'prepare':(None,Tensor(full))},d,data)
    x,s=quant(full[idx].astype(np.float32))
    np.testing.assert_array_equal(out.hidden_states.v,x)
    np.testing.assert_array_equal(out.dynamic_scale.v.view(np.int32),s.view(np.int32))


class TestSchedule(unittest.TestCase):
    def test_order_and_output(self):
        with patch.object(r,'D',32):
            for variant,want in [('selected',['submit','wait',8]),('serial',['submit','wait',2048]),
                                 ('overlap',['submit',2048,'wait'])]:
                events=[]
                exercise(variant,events)
                self.assertEqual(events,want)

    def test_wait_on_error(self):
        events=[]
        with patch.object(r,'D',32),self.assertRaisesRegex(ValueError,'量化失败'):
            exercise('overlap',events,True)
        self.assertEqual(events,['submit',2048,'wait'])

    def test_same_session(self):
        from row_time import load,compare
        rows=load('quant_pairs.csv')
        native=load('native_calls.csv')
        arms=list(compare(rows,native))
        self.assertEqual([r[0]for r in arms],['baseline','full','wait','picked'])
        self.assertTrue(all(row[4]<1<row[5] for row in arms[1:]))
        with self.assertRaises(ValueError):
            list(compare(rows[:-1],native))
        with self.assertRaises(ValueError):
            list(compare([*rows[:-3],rows[-2],rows[-3],rows[-1]],native))
