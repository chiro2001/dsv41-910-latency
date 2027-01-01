import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from . import stage


class Tensor:
    dtype='int32'
    device='npu'
    shape=(7,)
    def __init__(self,v=0,n=7):self.v=v;self.n=n
    def __len__(self):return self.n
    def numel(self):return self.n
    def element_size(self):return 4
    def clone(self):return Tensor(self.v,self.n)
    def copy_(self,x):self.v=x.v
    def detach(self):return self
    def data_ptr(self):return id(self)
    def stride(self):return (1,)


class Proxy:
    def __init__(self,v):self.v=v
    def __getitem__(self,k):
        if k!='a':raise ValueError('只能按层名取值')
        return self.v

class Test(unittest.TestCase):
    def test_updates(self):
        with patch.object(stage,'topology',return_value={'s':('a',),'t':('a',)}):
            s=stage.Inputs(None,stage.MOVING)
        s.index_names={"s"}
        x=Tensor()
        meta=NS(num_actual_tokens=7,num_reqs=2,global_metadata=None,max_cache_seq_len=131079,
                positions=x,cos=Proxy(Tensor(3)),sin=Proxy(Tensor(1)),ori_topk_length=Tensor(5))
        m={'s':meta,'t':meta}
        ctx=NS(is_padding=Tensor(),additional_kwargs=dict(moe_comm_type=NS(name='MC2'),num_tokens=7,
               padded_num_tokens=8,mc2_mask=Tensor(0,8)),cudagraph_runtime_mode=NS(name='NONE'),
               moe_layer_index=20,attn_metadata=m)
        args=(Tensor(1),Tensor(2),Tensor(3),Tensor(4),None)
        with s.staged(ctx,args,fixed=False) as a:
            q=ctx.attn_metadata['s']
            self.assertIs(q,ctx.attn_metadata['t'])
            self.assertIsNot(q,meta)
            self.assertEqual(q.max_cache_seq_len,131079)
            self.assertIs(q.positions,x)
            self.assertIsNot(a[0],args[0])
        self.assertIs(ctx.attn_metadata,m)
        meta.cos={'a':Tensor(14)}
        meta.ori_topk_length=Tensor(16)
        args=(Tensor(9),*args[1:])
        with s.staged(ctx,args,fixed=True) as b:
            self.assertIs(b[0],a[0])
            self.assertEqual(a[0].v,9)
            self.assertEqual(q.cos['a'].v,14)
            self.assertEqual(q.ori_topk_length.v,16)
            self.assertEqual(ctx.attn_metadata['s'].max_cache_seq_len,stage.CAP)
        self.assertEqual(meta.max_cache_seq_len,131079)
        meta.positions=Tensor()
        with self.assertRaisesRegex(RuntimeError,'固定地址'):
            s.update(ctx,args,fixed=True)
    def test_alias(self):
        s=stage.Slots()
        a=Tensor()
        s.bind(('a',),a,True)
        s.bind(('b',),a,True)
        s.finish()
        s.before()
        s.bind(('a',),a,True)
        with self.assertRaisesRegex(RuntimeError,'别名'):
            s.bind(('b',),Tensor(),True)
