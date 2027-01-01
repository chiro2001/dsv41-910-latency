import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

from . import full, stage



class Stream:
    def __init__(self):self.waits=[]
    def wait_stream(self,s):self.waits.append(s)
    def synchronize(self):pass


class Graph:
    def __init__(self):self.count=0
    def replay(self):self.count+=1


class Event:
    def record(self):pass
    def elapsed_time(self,b):return 1.0


class Tail:
    skip_decoder=False
    rows=NS(numel=lambda:7)
    def __init__(self,fn):self.run_layers=fn
    def __call__(self,*a,**kw):
        return self.run_layers(*a)


class Inputs:
    def __init__(self,model,moving):
        self.model=model
        self.slots=NS(copied=5,bytes=100)
    def update(self,ctx,args,*,fixed):
        assert fixed
        return args,'new'


class Model:
    def __init__(self,ctx):
        self.ctx=ctx
        self.calls=0
    def run(self,*args):
        self.calls+=1
        assert self.ctx.attn_metadata=='new'
        self.ctx.moe_layer_index=40
        return args


def run(n,fail=False):
    main=Stream()
    npu=NS(Stream=Stream,current_stream=lambda:main,Event=lambda enable_timing:Event(),
           NPUGraph=Graph,graph=lambda g,stream:nullcontext(),synchronize=lambda:None,
           stream=lambda s:nullcontext(),is_current_stream_capturing=lambda:False)
    ctx=NS(attn_metadata='before')
    m=Model(ctx)
    r=Tail(m.run)
    prev=Tail.__call__
    check=full.Tail(NS(npu=npu),lambda:ctx,'group')
    check.install(Tail)
    with patch.object(full,'stage',stage,create=True),patch.object(stage,'Inputs',Inputs), \
            patch.object(full,'fence',side_effect=lambda t,g,i,v:not fail),patch.object(full,'track',return_value=('ok',)):
        if fail:
            def native(*a):
                assert ctx.attn_metadata=='before'
                return a
            r.run_layers=type('Runner',(),{'invoke':native})().invoke
        for i in range(n):
            ctx.moe_layer_index=20
            r(None,None,NS(shape=(2048,)))
            assert ctx.attn_metadata=='before'
            if not fail:assert ctx.moe_layer_index==40
        status=check.close()
        assert prev==Tail.__call__
    return status,m.calls,main,check


class Test(unittest.TestCase):
    def test_full(self):
        s,c,m,t=run(64)
        self.assertEqual((c,len(m.waits),len(t.stream.waits)),(3,64,64))
        self.assertEqual((s['warm'],s['captures'],s['plays'],t.graph.count),(2,1,62,62))
        self.assertEqual(len(s['replay_us']),62)
        self.assertIsNone(s['error'])

    def test_deny(self):
        s,c,m,t=run(3,True)
        self.assertEqual((s['warm'],s['captures'],s['plays']),(0,0,0))
        self.assertEqual(s['error'],[1,'peer'])
        self.assertEqual(m.waits,[])

    def test_gloo(self):
        t=NS(distributed=NS(get_world_size=lambda g:8,ReduceOp=NS(MIN=0),
                            all_reduce=lambda *a,**kw:None),
             tensor=lambda x,**kw:NS(tolist=lambda:x),int32=1)
        with patch.object(full,'stage',stage,create=True):
            self.assertTrue(full.fence(t,None,5,True))
            self.assertFalse(full.fence(t,None,5,False))
