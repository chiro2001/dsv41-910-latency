import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from . import ring
from .ring_summary import export,summarize
from .test_packed import Pointer,T


class Ring(unittest.TestCase):
    def test_geometry(self):
        def store(p,x):p.a[p.j]=x
        tl=SimpleNamespace(program_id=lambda _:program,arange=np.arange,int32=np.int32,
            minimum=np.minimum,maximum=np.maximum,load=lambda p:np.asarray(p.a[p.j]).view(T),store=store,
            where=lambda *x:np.where(*x).view(T))
        with patch.object(ring,'tl',tl,create=True):
            for block in (-1,0,1,20127):
                for end in (0,1,1987,2048):
                    for offset in (0,1,129024,522240):
                        pos=np.arange(2048,dtype=np.int64).view(T)+offset
                        c=np.full(6,-99,dtype=np.int32)
                        ok=np.zeros(2049,dtype=np.bool_)
                        src=np.full(2049,-1,dtype=np.int64)
                        inputs=[np.int32([0,end]),np.int32([end+offset]),pos,np.int32([block]),c,ok,src]
                        for program in range(16):
                            ring._ring_kernel(*map(Pointer,inputs))
                        n=end if block>0 else 0
                        np.testing.assert_array_equal(c,[offset,n,0,0,block if n else 0,-99])
                        wanted=(np.arange(2048)<n)&(pos%2==1)
                        np.testing.assert_array_equal(ok[:-1],wanted)
                        np.testing.assert_array_equal(src[:-1],np.where(wanted,pos-1,0))
                        self.assertEqual((ok[-1],src[-1]),(False,-1))

    def test_pairing(self):
        rows=list(export([dict(kind='exact',cases=64,elements=262464),
                          dict(kind='timed',reps=64,times={'base':[48]*6,'one':[19]*6}),dict(kind='done')]))
        self.assertEqual(summarize(rows)[:2],(48,19))
        for key,x in [('order','BA'),('fused_us',0),('expanded_us','inf'),('calls',1),('elements',262463)]:
            with self.subTest(field=key),self.assertRaises(ValueError):
                summarize([dict(rows[0],**{key:x}),*rows[1:]])
