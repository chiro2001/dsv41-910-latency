from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from . import pair
from .test_packed import Pointer,T
from .ring_summary import export,summarize


class Pair(TestCase):
    def test_strides(self):
        def store(p,x):p.a[p.j]=x
        tl=SimpleNamespace(program_id=lambda _:program,arange=np.arange,int32=np.int32,
            minimum=np.minimum,maximum=np.maximum,load=lambda p:np.asarray(p.a[p.j]).view(T),
            where=lambda *x:np.where(*x).view(T),store=store)
        with patch.object(pair,'tl',tl,create=True):
            for b0,b1 in ((-1,0),(9,17),(0,11),(34,-1)):
                for end in (6,7,2001,2048):
                    for step in (3,1024):
                        for offset in (0,1):
                            q=np.int32([0,97,6,97,end])
                            seq=np.int32([131078+offset,110262+end])
                            ids=np.arange(2048,dtype=np.int64)
                            positions=np.where(ids<6,131072+ids+offset,110262+ids)
                            pos=np.repeat(positions,2)
                            blocks=np.full(2*step,80,np.int32)
                            blocks[0],blocks[step]=b0,b1
                            control=np.full(11,-99,dtype=np.int32)
                            complete=np.zeros(2049,dtype=np.bool_)
                            sources=np.full(2049,-1,dtype=np.int64)
                            for program in range(16):
                                args=[q,seq,pos,blocks,control,complete,sources]
                                pair._pair_kernel(*map(Pointer,args),2,1,2,step)
                            a=6 if b0>0 else 0
                            b=end-6 if b1>0 else 0
                            expected=[131072+offset,110268,a,b,0,6,0,6,b0 if a else 0,b1 if b else 0,-99]
                            np.testing.assert_array_equal(control,expected)
                            valid=(positions%2==1)&(ids<end)&(np.where(ids<6,b0,b1)>0)
                            np.testing.assert_array_equal(complete[:2048],valid)
                            np.testing.assert_array_equal(sources[:2048],np.where(valid,positions-1,0))
                            self.assertEqual((complete[-1],sources[-1]),(False,-1))

    def test_counts(self):
        events=[dict(kind='exact',cases=64,elements=262784),
                dict(kind='timed',reps=64,times={'base':[50]*6,'one':[20]*6}),dict(kind='done')]
        data=list(export(events,2))
        self.assertEqual(summarize(data,2)[2],2.5)
        with self.assertRaises(ValueError):summarize(data)
        with self.assertRaises(ValueError):list(export(events))
