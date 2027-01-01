import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from contextlib import nullcontext
from . import online, full


class Test(unittest.TestCase):
    def test_switch(self):
        control=[dict(case=1,rank=i,mode='control',length=131072,batch=2) for i in range(8)]
        self.assertTrue(online.validate(control,1,'control',131072,2))
        on=[dict(r,capture=0,plays=64,staged=64,warm=0,mode='on') for r in control]
        self.assertTrue(online.validate(on,1,'on',131072,2))
        for x in on:x.update(capture=1,plays=62,warm=2)
        with self.assertRaises(RuntimeError):online.validate(on,1,'on',131072,2)
        for x in on:x['mode']='check'
        self.assertTrue(online.validate(on,1,'check',131072,2))
        on[0]['plays']-=1
        with self.assertRaises(RuntimeError):online.validate(on,1,'check',131072,2)

    def test_no_recap(self):
        events=[]
        stream=NS(wait_stream=lambda s:events.append('wait'))
        ctx=NS(moe_layer_index=0)
        class Replay:
            skip_decoder=False
            rows=NS(numel=lambda:7)
            def run_layers(self,*a):raise AssertionError()
            def __call__(self,*a):return self.run_layers(*a)

        obj=NS(stream=stream,t=NS(npu=NS(current_stream=lambda:stream,stream=lambda s:nullcontext())),
               graph=NS(replay=lambda:events.append('replay')),inputs=NS(update=lambda *a,**k:events.append('load')),
               context=lambda:ctx,cursor=40,identity=23,outputs=(1,2,3))
        session=online.Session(obj,Replay)
        with self.assertRaises(RuntimeError):session.arm('on')
        session.checked=True
        orig=Replay.__call__
        r=Replay()
        with patch.object(full,'track',return_value=23):
            session.arm('on')
            for _ in range(64):
                self.assertEqual(r(None,None,NS(shape=(2048,))),(1,2,3))
            self.assertEqual(session.close(),dict(capture=0,plays=64,staged=64,warm=0))
        self.assertEqual(ctx.moe_layer_index,40)
        self.assertEqual(events,['load','wait','replay','wait']*64)
        self.assertIs(orig,Replay.__call__)
