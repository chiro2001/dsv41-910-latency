"""无设备模拟。覆盖有效/物理行、切点、元数据、事件预算和主流事件。"""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import replay_probe as probe


class Backend:
    tick = 0
    stream = 'main'
    captures = False
    @classmethod
    def Event(cls,enable_timing):
        class Marker:
            def record(self):
                cls.tick += 1
                self.time = cls.tick
            def elapsed_time(self,other):
                return (other.time-self.time)*.001
        return Marker()
    @classmethod
    def is_current_stream_capturing(cls):
        return cls.captures
    @classmethod
    def current_stream(cls):
        return cls.stream
    @classmethod
    def synchronize(cls):
        pass


def tensor(n):
    return NS(shape=(n,32),numel=lambda:n)


class State:
    def _build_replay_plan(self,inputs):
        return inputs.plan


class Dispatch:
    def token_dispatch(self,token_dispatch_input):
        return NS(hidden_states=tensor(token_dispatch_input.hidden_states.shape[0]*2))
    def token_combine(self,hidden_states,combine_metadata):
        return tensor(hidden_states.shape[0]//2)


class Gmm:
    def apply(self,x):
        return x


class Dsa:
    def _prepare_inputs_and_caches(self,attn,hidden_states,metadata,metadata_by_prefix):
        pass
    def _select_sparse_indices(self):
        pass
    def _forward_attention(self):
        pass
    def _update_caches(self,attn,hidden_states,metadata):
        pass


class Layer:
    def __init__(self,i):
        self.layer_idx = i
        self.self_attn = NS(v41_impl=NS(swa_prefix='swa'))
        self.impl = Dsa()
        self.impl.role = NS(compress_ratio=2,is_kv_source=i in (2,8,14,20),is_index_source=i in (2,8,14))
    def forward(self,positions,meta):
        x = tensor(meta.swa.num_actual_tokens)
        self.impl._prepare_inputs_and_caches(None,x,meta,None)
        self.impl._select_sparse_indices()
        self.impl._forward_attention()
        self._forward_ffn(x)
        return positions
    def _forward_ffn(self,x):
        d = Dispatch()
        out = d.token_dispatch(NS(hidden_states=x))
        d.token_combine(Gmm().apply(out.hidden_states),None)


class Tail:
    row_buffers = [1,2]
    window = 128
    write_batch_kv = True
    def __call__(self,positions,layers,meta):
        if self.skip_decoder or self.rows is not None:
            layers[20].impl._update_caches(None,positions,meta)
        if not self.skip_decoder:
            for layer in layers[20:]:
                layer.forward(self.rows or positions,meta)
        return positions


def metadata(rows,flags,rebased=False):
    p,d,pn,dn = probe._distribution(rows,flags)
    return NS(swa=NS(num_prefill_tokens=p,num_decode_tokens=d,num_prefills=pn,num_decodes=dn,
                     num_actual_tokens=p+d,replay_block_table=True if rebased else None))


def frame(layers,rows,flags,kept,path):
    n = sum(rows)
    width = sum(kept)
    if path=='compact':
        width = (width+7)//8*8
    offsets = [0]
    for x in rows:
        offsets.append(offsets[-1]+x)
    b = NS(query_start_loc_np=offsets,is_prefilling_np=flags,num_reqs=len(rows),is_dummy=False)
    plan = NS(kept_lens=kept,num_tokens=width,decoder_replay_floor=True,skip_all_local=path=='skip')
    got = State()._build_replay_plan(NS(batch=b,plan=plan))
    assert got is plan
    tail = Tail()
    tail.skip_decoder = path=='skip'
    tail.rows = tensor(width) if path=='compact' else None
    pos = tensor(n)
    md = metadata(rows,flags)
    for layer in layers[:20]:
        assert layer.forward(pos,md) is pos
    assert tail(pos,layers,metadata(kept,flags,True)) is pos


def install(worker,expected):
    context = NS(attn_metadata=None,additional_kwargs=dict(moe_comm_type=NS(name='ALLTOALL'),
                 moe_comm_method=Dispatch(),num_tokens=2048,padded_num_tokens=2048,mc2_mask=tensor(48)))
    trace = probe.Trace(Backend,lambda:context,worker.rank,expected)
    trace.install(Layer,Tail,State,Dsa,[(Dispatch,'a2a')],Gmm)
    return trace


def simulate(batch,n=None):
    worker = NS(rank=0)
    expected = batch*4
    n = n or expected
    layers = [Layer(i) for i in range(40)]
    old = (Layer.forward,State._build_replay_plan,Tail.__call__)
    with patch.object(probe,'_install',side_effect=install):
        probe.arm(worker,2,'check',8192,batch)
        for k in range(n):
            mixed = min(batch-1,k//4)
            flags = [0]*mixed+[1]
            rows = [6]*mixed+[2048-mixed*6]
            skip = k<3
            kept = [6]*mixed+[128 if k==3 or k==n-1 else 1]
            frame(layers,rows,flags,kept,'skip' if skip else 'compact')
        frame(layers,[6],[0],[6],'full')
        result = probe.seal(worker,2)
    assert old==(Layer.forward,State._build_replay_plan,Tail.__call__)
    return result


class TestProbe(unittest.TestCase):
    def test_batches(self):
        for b in (1,2,4,8):
            r = simulate(b)
            reports = [dict(r,rank=i,frames=[] if i else r['frames']) for i in range(8)]
            self.assertTrue(probe.validate(reports,2,'check',8192,b))
            self.assertEqual(r['n'],4*b)
            self.assertEqual(r['frames'][0]['actual'],[2048]*20+[0]*20)
            self.assertEqual(r['frames'][0]['cache_rows'],2048)
            self.assertEqual(r['frames'][3]['actual'][20:], [128]*20)
            if b>1:
                row = r['frames'][4]
                self.assertEqual(row['widths'][20:],[8]*20)
                self.assertEqual(row['actual'][20:],[7]*20)
                self.assertEqual(row['plan']['kept'],[6,1])
                self.assertEqual(row['late'],[1,6,1,1])
                self.assertEqual(row['dist'],[2042,6,1,1])
                self.assertEqual(row['rebase'],20)
                self.assertEqual(row['comm'][1],['ALLTOALL','Dispatch',2048,2048,48])
                self.assertTrue(any([20,'a2a_dispatch',7,14] in p['routes'] for p in r['points']))
                self.assertTrue(any('late' in p['us'] and 'cache' in p['us'] for p in r['points']))
            reports[4]['signature'] = 'bad'
            with self.assertRaises(RuntimeError):
                probe.validate(reports,2,'check',8192,b)

    def test_budget(self):
        r = simulate(8,2111)
        self.assertLessEqual(r['events'],probe.MAX_EVENTS)
        self.assertLessEqual(r['details'],probe.DETAIL)
        self.assertLessEqual(len(r['points']),probe.COARSE)
        self.assertEqual(r['n'],2111)
        self.assertFalse(r['notes'])

    def test_windows(self):
        trace = install(NS(rank=1),10)
        try:
            layers = [Layer(i) for i in range(40)]
            frame(layers,[6,13],[0,1],[6,13],'full')
            f = trace.frames[0]
            self.assertEqual(f['actual'],[19]*40)
            self.assertEqual(f['cache_rows'],0)
            self.assertEqual(f['path'],'full')
            self.assertEqual(trace.finish()['frames'],[])
        finally:
            trace.restore()
