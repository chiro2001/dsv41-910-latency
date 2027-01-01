from types import SimpleNamespace as NS
import unittest
import numpy as np
from . import ledger

class Bits(np.ndarray):
    def clone(self):return self.copy()
    def detach(self):return self
    def numel(self):return self.size
    def cpu(self):return self
    def contiguous(self):return self
    def is_floating_point(self):return True
    def element_size(self):return self.itemsize
    def any(self,dim):return self.view(np.ndarray).any(axis=dim)

def f():
    return np.zeros((7,3),np.float16).view(Bits)

class Test(unittest.TestCase):
    def test_compare(self):
        class Tail:
            num_actual_rows=7
            skip_decoder=sequence_parallel=False
            num_padded_rows=None
            rows=NS(numel=lambda:7)
            def run_layers(self,x):return x,x.copy()
            def __call__(self,x,_,pos):return self.run_layers(x)
        r=Tail()
        torch=NS(uint8=np.uint8,isfinite=np.isfinite)
        prev=Tail.__call__
        def run(ref=None,change=False):
            book=ledger.Ledger(torch)
            restore=ledger.hook(Tail,book)
            for i in range(64):
                x=f()
                if change and i==34:x[0,1]=-0.
                self.assertIs(r(x,None,NS(shape=(2048,)))[0],x)
                x[1,0]=23
            restore()
            self.assertIs(prev,Tail.__call__)
            return book.close(ref)
        ref,data=run()
        self.assertEqual(data['counts'],[1344,1344])
        self.assertEqual(run(ref)[1]['different'],[0,0])
        diff=run(ref,True)[1]
        self.assertEqual((diff['first'],diff['different']),([35,0],[1,1]))

    def test_reject(self):
        b=ledger.Ledger(np)
        with self.assertRaises(RuntimeError):b.close(None)
        with self.assertRaises(RuntimeError):b.add([f(),None])
