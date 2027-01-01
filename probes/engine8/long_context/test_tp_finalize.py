"""用缩小的无符号 16 位矩阵模拟八路拼接。输入含带符号零和 NaN 的 BF16 位型。"""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
import numpy as np
import tp_finalize as p


class Buffer:
    device = NS(type='npu')
    dtype = 'bf16'

    def __init__(self, v):
        self.v = v

    def __getitem__(self, key):
        return Buffer(self.v[tuple(slice(i, i+1) for i in key)])

    def cpu(self):
        return self

    def tolist(self):
        return self.v.tolist()

    def view(self, kind):
        return self.v.view(kind)

    def copy_(self, x):
        self.v[...] = x

    @property
    def shape(self):
        return self.v.shape

    def is_contiguous(self):
        return self.v.flags.c_contiguous


class Dist:
    def __init__(self, tp):
        self.tp = tp
        self.flip = False
        self.votes = self.gathers = 0

    def get_rank(self, group):
        return self.tp.rank_in_group

    def get_world_size(self, group):
        return 8

    def all_gather(self, peers, msg, group):
        if group is not self.tp.cpu_group:
            raise ValueError('CPU 组错误')
        self.votes += 1
        for v in peers:
            v.copy_(msg)

    def all_gather_into_tensor(self, out, x, group):
        if group is not self.tp.device_group:
            raise ValueError('设备组错误')
        self.gathers += 1
        out.v[...] = np.concatenate([x.v + r for r in range(8)])
        if self.flip:
            out.v[0, 0] ^= 0x8000


def simulate():
    tp = NS(rank_in_group=0, world_size=8, device_group=object(), cpu_group=object())
    dist = Dist(tp)
    state = NS(capture=False, native=None)
    def empty(size, dtype, device):
        return Buffer(np.empty(size, np.uint16 if dtype == 'bf16' else dtype))
    t = NS(distributed=dist, npu=NS(synchronize=lambda: None, is_current_stream_capturing=lambda: state.capture),
           int64=np.int64, int32=np.int32, int16=np.int16, bfloat16='bf16', empty=empty,
           full=lambda size, fill, dtype, device: Buffer(np.full(size, fill, dtype)),
           tensor=lambda v, dtype, device: np.array(v, dtype), inference_mode=lambda mode: nullcontext())
    swa = NS(num_actual_tokens=p.N, num_input_tokens=p.N, num_prefill_tokens=p.N, max_query_len=p.N,
             num_reqs=1, num_actual_reqs=1, num_prefills=1, num_decodes=0, num_decode_tokens=0, causal=True,
             global_metadata=None, dcp_read_layout=None)
    ctx = NS(cudagraph_runtime_mode='none', additional_kwargs={}, attn_metadata={'swa': swa})
    class PF:
        tp_size, tp_rank, lora_context, replace_allreduce = 8, 0, None, False
        num_tokens = p.N
        moe_config = NS(tp_group=tp)
        def finalize(self, x, reduce_results, padded_hidden_states_shape=None):
            dst = empty((p.N, p.D), t.bfloat16, x.device)
            for rank, view in enumerate(np.split(dst.v, 8)):
                view[:] = x.v + rank
            state.native = dst
            return dst
    class Layer:
        layer_idx, use_sequence_parallel = 0, False
        self_attn = NS(v41_impl=NS(swa_prefix='swa'))
        def _forward_ffn(self, x):
            return self.pf.finalize(state.local, False, self.padded)
    layer = Layer()
    layer.pf, layer.padded = PF(), (p.N, p.D)
    state.local = Buffer(np.array([[0,0x8000,0x7fc1,0xff90],[1,2,3,4]],np.uint16))
    ctl = p.Controller(t, tp, 0, Layer, PF, lambda: ctx, 'none')
    state.ctl, state.layer, state.ctx, state.swa, state.dist = ctl, layer, ctx, swa, dist
    state.call = lambda: layer._forward_ffn(empty((p.N,p.D),t.bfloat16,'npu'))
    return state


class TestTP(unittest.TestCase):
    def setUp(self):
        size = patch.multiple(p, N=16, D=4)
        size.start()
        self.addCleanup(size.stop)
        self.s = simulate()

    def runmode(self, case, mode, n=32):
        s = self.s
        p.arm(NS(_tp_finalize_ctl=s.ctl),case,mode,n,1)
        before = s.dist.votes
        for i in range(n//p.N*p.LAYERS):
            s.layer.layer_idx = i % p.LAYERS
            out = s.call()
            self.assertEqual(out is s.native, mode != 'on')
            if mode == 'on':
                np.testing.assert_array_equal(out.v, s.native.v)
        self.assertEqual(s.dist.votes-before, n//p.N*p.LAYERS if mode == 'check' else 0)
        report = p.seal(NS(_tp_finalize_ctl=s.ctl),case)
        return [dict(report,rank=r) for r in range(8)]

    def test_modes(self):
        s = self.s
        for i, mode in enumerate(('control','check','on','control','on'),1):
            self.assertTrue(p.validate(self.runmode(i, mode), i, mode, 32, 1))
        self.assertEqual(s.dist.gathers, 120)

    def test_bit_diff(self):
        self.s.dist.flip = True
        reports = self.runmode(1, 'check')
        self.assertEqual(reports[0]['diff'], [2]*20)
        with self.assertRaises(RuntimeError):
            p.validate(reports, 1, 'check', 32)
        with self.assertRaises(RuntimeError):
            self.runmode(2, 'on')

    def test_skip_graph_decode_subclass(self):
        s = self.s
        s.ctl.arm((1, 'check', 32, 1))
        s.capture = True
        s.call()
        s.capture = False
        s.ctx.cudagraph_runtime_mode = 'full'
        s.call()
        s.ctx.cudagraph_runtime_mode = 'none'
        s.ctx.additional_kwargs['is_draft_model'] = True
        s.call()
        s.ctx.additional_kwargs.clear()
        s.swa.num_decodes = 1
        s.call()
        s.swa.num_decodes = 0
        s.layer.layer_idx = 20
        s.call()
        s.layer.layer_idx = 0
        class MC2(type(s.layer.pf)):
            pass
        s.layer.pf = MC2()
        s.call()
        r = s.ctl.seal(1)
        self.assertEqual((r['frames'], r['calls'], r['missing'], s.dist.gathers), (1,0,40,0))
        with self.assertRaises(RuntimeError):
            p.validate([dict(r,rank=i) for i in range(8)], 1, 'check', 32)

    def test_bad_plan(self):
        s = self.s
        s.layer.padded = (15,4)
        r = self.runmode(1, 'check')
        self.assertEqual(r[0]['fallback'], {'shape':40})
        self.assertEqual(s.dist.gathers, 0)
        with self.assertRaises(RuntimeError):
            p.validate(r, 1, 'check', 32)

    def test_on_drift(self):
        self.runmode(1, 'check')
        s = self.s
        s.layer.pf.replace_allreduce = True
        with self.assertRaises(RuntimeError):
            self.runmode(2, 'on')

    def test_reports(self):
        r = self.runmode(1, 'check')
        for corrupt in (dict(rank=1),dict(generation=0),dict(native=0),dict(gathers=0),
                        dict(layers=[0]*20),dict(calls=1),dict(fallback={'shape':1}),dict(missing=1)):
            with self.assertRaises(RuntimeError):
                p.validate([dict(r[0],**corrupt)]+r[1:], 1, 'check', 32)

    def test_vote(self):
        m = [1, 2, 1, 32, 1, 5, 4, 0]
        self.assertEqual(p.consensus([m]*7+[m[:-1]+[3]]), 'shape')
        with self.assertRaises(RuntimeError):
            p.consensus([m]*7+[m[:-2]+[5,0]])

    def test_recheck_length(self):
        self.runmode(1, 'check')
        with self.assertRaises(RuntimeError):
            self.runmode(2, 'on', n=16)
