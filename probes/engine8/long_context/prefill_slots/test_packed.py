import unittest,sys
from unittest.mock import patch
import types
import numpy as np


class T(np.ndarray):
    def to(self,dtype):return self.astype(dtype)


class Pointer:
    def __init__(self,v,j=0):self.a,self.j=v,j
    def __add__(self,j):return Pointer(self.a,self.j+j)


class Test(unittest.TestCase):
    def test_numpy(self):
        tl=types.SimpleNamespace(constexpr=object,int32=np.int32,int64=np.int64,where=lambda *a:np.where(*a).view(T),
            load=lambda p:p.a[p.j],arange=lambda a,b:np.arange(a,b),program_id=lambda dim:i)
        def store(p,x):p.a[p.j]=x
        tl.store=store
        sdk=types.SimpleNamespace(tl=tl,triton=types.SimpleNamespace(jit=lambda fn:fn))
        with patch.dict(sys.modules,{'vllm.triton_utils':sdk}):
            from . import packed
        rng=np.random.default_rng(3535)
        x=rng.integers(-2**31,2**31,size=2048,dtype=np.int32).view(T)
        x[0:9]=[0,1,-1,-3,128,129,2**31-1,2**31-2,-2**31]
        p=np.arange(2048,dtype=np.int64).view(T)+522240
        p[19::5]+=1
        for pair in (True,False):
            for limit in (0,15,2047,2048,4096):
                for bits in (4,6,7,8):
                    for width in (128,256,512):
                        a,b=np.full(4096,90,np.int32),np.full(2048,90,np.int64)
                        for i in range(2048//width):
                            packed._pack(*map(Pointer,[x,p,np.array([limit]),a,b]),bits,pair,width)
                        ok=x>=0
                        if pair:ok&=(x%2==1)&(p%2==1)&(np.arange(2048)<limit)
                        v=np.where(ok,x//(2 if pair else 1),-1)
                        np.testing.assert_array_equal(b,v)
                        np.testing.assert_array_equal(a[::2],v//2**bits)
                        np.testing.assert_array_equal(a[1::2],np.where(ok,v%2**bits,-1))
