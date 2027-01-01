from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from . import engine as e


class Buffer(np.ndarray):
    def is_contiguous(self):return self.flags.c_contiguous
    def stride(self):return tuple(i//self.itemsize for i in self.strides)
    def data_ptr(self):return self.ctypes.data
    @property
    def device(self):return 'sim'


def wrap(x):
    return np.asarray(x,dtype=np.float16).view(Buffer)


class Adapter(TestCase):
    def test_version(self):
        with patch.object(e,'PINS',{}):
            with self.assertRaises(RuntimeError):e.pin(None)
            with self.assertRaises(RuntimeError):e.configure({})
            with self.assertRaises(RuntimeError):e.configure(dict.fromkeys(e.METHODS,'bad'))
            e.configure(dict.fromkeys(e.METHODS,'0'*64))
            with self.assertRaises(RuntimeError):e.configure(dict.fromkeys(e.METHODS,'1'*64))

    def test_mix(self):
        shared=wrap(np.arange(128).reshape(16,8)%8)
        routed=wrap(np.arange(128).reshape(16,8)//8)
        splits=[]
        group=object()
        def reduce_scatter(dst,x,op,group):
            self.assertIs(x,shared)
            self.assertEqual(op,'sum')
            dst[:]=x[2*rank:2*rank+2]*8
        def gather(dst,x,group):
            splits.append(x.copy())
            dst[:]=shared*8+routed
            dst[2*rank:2*rank+2]=x
        dist=NS(reduce_scatter_tensor=reduce_scatter,all_gather_into_tensor=gather,ReduceOp=NS(SUM='sum'))
        torch=NS(distributed=dist,empty_like=np.empty_like,bfloat16=np.float16,
                 empty=lambda shape,dtype,device:wrap(np.empty(shape,dtype)))
        with patch.multiple(e,D=8,N=16,LOCAL=2):
            for rank in range(8):
                local=routed[2*rank:2*rank+2].copy()
                out,rs,m=e.candidate(torch,group,lambda _,a,b,**kw:a+b,None,shared,local)
                self.assertTrue(np.array_equal(out,shared*8+routed))
                self.assertFalse(np.shares_memory(out,shared))
                with self.assertRaises(RuntimeError):
                    e.candidate(torch,group,None,None,shared,shared[:2])
            self.assertTrue(np.array_equal(np.concatenate(splits),out))

    def test_timing_gate(self):
        batch=2
        rows=[dict(rank=i,case=4,mode='on',length=131072,batch=batch,generation=3,gather='tensor',
                   calls=2560,cover=[[64]*20,[64]*20],native=[0]*3,candidates=2560,proof=[2,1,131072,batch])
              for i in range(8)]
        self.assertTrue(e.validate(rows,4,'on',131072,batch))
        for k,v in [('proof',None),('rank',5),('native',[0,1,0]),('diff',{}),('candidates',2559)]:
            with self.subTest(k=k),self.assertRaises(RuntimeError):
                e.validate([dict(rows[0],**{k:v}),*rows[1:]],4,'on',131072,batch)
