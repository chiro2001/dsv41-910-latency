"""Local graph for the fixed-shape DeepSeek target attention metadata."""
import torch

from prepare910 import eligible


def binding(b, tables, slots):
    return tuple((x.data_ptr(), x.shape, x.stride(), x.dtype)
                 for x in (b.positions, b.seq_lens, b.query_start_loc, slots, *tables))


def outputs(out):
    # Collect the device views the target graph will actually read. Several
    # DSA layers publish the same views, so deduplicate by address and size.
    items = {}
    def add(name, x):
        if isinstance(x, torch.Tensor) and x.device.type == 'npu' and x.numel():
            items.setdefault((x.data_ptr(), x.numel(), x.dtype), (name, x))
        elif type(x).__name__ == 'RopeDataProxy':
            add('rope', x._data)
        elif isinstance(x, dict):
            for y in x.values():
                add(name, y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                add(name, y)
    for v in out.values():
        for attr in ('seq_lens','cache_seq_lens','cmp_residual','slot_mapping','flat_slot_mapping',
                     'smla_metadata','qli_metadata','c2_ring_metadata','c2_complete_mask',
                     'c2_source_positions','c2_source_cos','c2_source_sin','cos','sin'):
            # The compressor has a read-only PAD vector. It has no slot write.
            # Compare it too, but never poison it as a kernel output.
            label = 'state_pad' if attr == 'slot_mapping' and getattr(v,'is_compressor_state',False) else attr
            add(label, getattr(v,attr,None))
    return items


class Graph:
    def __init__(self, r, check, fused=False):
        self.fused = fused
        from vllm.config import CUDAGraphMode
        self.full = CUDAGraphMode.FULL
        self.m = m = r.model_state
        if (any(getattr(m, k, None) is not None for k in
                ('device_metadata','decoder_replay_state','pcp_manager','decoder_replay',
                 '_offload_req_ids')) or getattr(getattr(m,'kvpp_runtime',None),'scheduler',None) is not None or not check):
            raise RuntimeError('Expected local synchronous DSA preparation and initial audit')
        self.native = m.prepare_attn
        self.check = check
        self.graph = None
        self.stats = dict(eligible=0, joined=0, checked=0, slots=0, plans=0, fallback=0, rebuilt=0)

    def report(self):
        result = self.stats.copy()
        self.stats = dict.fromkeys(result, 0)
        return result

    def prepare(self, b, mode, *args, **kw):
        capture = kw.get('for_capture', args[4] if len(args)>4 else False)
        if not eligible(b, mode, self.full, capture):
            return self.native(b,mode,*args,**kw)
        if (torch.npu.is_current_stream_capturing() or len(args)!=4 or set(kw)-{'for_capture'}
                or self.m.kvpp_is_dummy_run or self.m.pcp_context is not None):
            raise RuntimeError('Unexpected T6 metadata binding')
        self.stats['eligible'] += 1
        tables, slots, groups, cache = args
        key = binding(b, tables, slots)
        if self.check:
            out = self.native(b,mode,*args,**kw)
            refs = outputs(out)
            expected = {p: x.clone() for p, (_,x) in refs.items()}
        if self.graph is None:
            if not self.check:
                raise RuntimeError('No T6 graph audit')
            from collections import Counter
            print('T6_GRAPH_OUTPUTS', Counter(k for k,x in refs.values()),flush=True)
            self.key = key
            self.hold = (b, args)
            if self.fused:
                from prepare_fused910 import Fused
                self.graph = Fused(b, tables, slots, lambda: self.native(b, mode, *args, **kw))
                self.out = self.graph.out
            else:
                self.graph = torch.npu.NPUGraph()
                self.stream = torch.npu.Stream()
                torch.npu.current_stream().synchronize()
                with torch.npu.graph(self.graph, stream=self.stream):
                    self.out = self.native(b,mode,*args,**kw)
            self.views = outputs(self.out)
            self.count = sum(k=='flat_slot_mapping' for k,x in self.views.values())
            self.plans = sum(k in ('smla_metadata','qli_metadata') for k,x in self.views.values())
            print('T6_GRAPH_BINDING',len(refs),len(self.views),self.count,self.plans,flush=True)
            counts = Counter(k for k,x in self.views.values())
            if ((self.count, self.plans) != (13, 5) or counts['slot_mapping'] != 13
                    or counts['state_pad'] != 1 or counts['c2_ring_metadata'] != 1):
                raise RuntimeError('Unexpected number of T6 metadata outputs')
            self.stats['rebuilt'] += 1
        if key != self.key:
            raise RuntimeError(('T6 metadata graph inputs moved',
                                [i for i,(a,c) in enumerate(zip(key,self.key)) if a!=c]))
        if self.check:
            if refs.keys()!=self.views.keys():
                raise RuntimeError(('T6 metadata outputs moved', [refs[i][0] for i in refs.keys()-self.views.keys()]))
        def poison():
            for name,x in self.views.values():
                if name != 'state_pad':
                    if x.dtype == torch.bool:
                        x.logical_not_()
                    else:
                        x.fill_(-777)
        if getattr(self, 'packet_active', False) and self.front.active is b:
            if self.check:
                self.packet.verify(b, tables, slots, poison)
            else:
                self.packet.consume(b)
        else:
            if self.check:
                poison()
            self.graph.replay()
        if self.check:
            for p, (name,x) in self.views.items():
                if not torch.equal(x, expected[p]):
                    raise RuntimeError(('T6 graph mismatch',name,x.shape,int((x!=expected[p]).sum())))
            self.stats['checked'] += 1
        self.m._cg_mode = mode
        self.m.block_tables, self.m.slot_mappings = tables, slots
        self.m.kv_cache_config = cache
        self.m.attn_metadata = self.out
        self.stats['joined'] += 1
        self.stats['slots'] += self.count
        self.stats['plans'] += self.plans
        return self.out
