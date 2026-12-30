"""Low-overhead execute_model cadence. Device events are opt-in diagnostics only."""
import collections
import json
import math
import statistics
from threading import get_ident
from time import perf_counter_ns, thread_time_ns


def engram_buffer_info(buf):
    """Observe existing CPU allocations at install. Never touch the rows or export pointers."""
    if buf is None:
        return None
    # Some 0.35 storage backends use lazy views. Avoid materializing them.
    state = getattr(buf, '__dict__', {})
    tensor = state.get('tensor')
    registered = state.get('_registered')
    info = dict(backend=type(buf).__name__,
                registered=registered if isinstance(registered, bool) else None,
                device_table=state['ptrs'] is not None if 'ptrs' in state else None,
                pinned=None)
    if tensor is not None and tensor.device.type == 'cpu':
        info.update(shape=list(tensor.shape), dtype=str(tensor.dtype),
                    nbytes=tensor.numel()*tensor.element_size())
        # A driver mapping and the torch allocator's view are distinct observations.
        try:
            info['pinned'] = bool(tensor.is_pinned())
        except (RuntimeError, NotImplementedError, TypeError, AttributeError):
            pass
    return info


def inspect_weights(model):
    if model is None: return {}
    out = dict(model=type(model).__name__, weights={}, modules={})
    for name, p in model.named_parameters():
        key = name.split('.')[-1]
        if key in ('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale','w13_weight_scale_second',
                   'w13_scale_bias','w13_weight_offset','w2_scale_bias','w13_weight_bias','w2_weight_bias') or (
                    key == 'weight' and any(i in name for i in (
                    'qkv','wq','wo_','embed_tokens','lm_head','indexer','embed_table','shared_experts','engram','attn.','self_attn'))):
            tag = key if key!='weight' else '.'.join(name.split('.')[-2:])
            if tag not in out['weights']:
                out['weights'][tag] = (name, list(p.shape), str(p.dtype))
    for name, m in model.named_modules():
        state = getattr(m, '__dict__', {})
        if '_codes_uva' in state or '_scales_uva' in state:
            out.setdefault('engram_buffers', []).append(dict(
                module=name, codes=engram_buffer_info(state.get('_codes_uva')),
                scales=engram_buffer_info(state.get('_scales_uva'))))
        q = getattr(m,'quant_method',None)
        if q is not None:
            out['modules'].setdefault(type(q).__name__+' '+type(getattr(q,'quant_method',None)).__name__,
                                      [name,type(m).__name__])
    return out


def select_ep_allgather(fc, cfg, world):
    """Use only the local-expert dispatch policy. Keep all eight real TP/EP peers."""
    from dataclasses import replace
    p = cfg.parallel_config
    if not (world == p.tensor_parallel_size == 8 and p.enable_expert_parallel
            and not p.enable_eplb and p.data_parallel_size == p.pipeline_parallel_size == 1
            and cfg.load_config.load_format == 'dummy'):
        raise RuntimeError('Expected eight actual dummy EP ranks')
    previous = fc.get_current_hardware_profile()
    selected = replace(previous, moe_comm_policy=fc.MoECommPolicy.ALLGATHER)
    fc.get_current_hardware_profile = lambda: selected
    return getattr(previous.moe_comm_policy, 'name', str(previous.moe_comm_policy))


def install(worker, diagnostics=True):
    import torch
    import sys
    import os
    if "teacher" in sys.modules:
        sys.modules["teacher"].instrument(worker)
    r = worker.model_runner
    s = r.speculator
    r._lx_rows = []
    r._lx_diag = diagnostics
    r._lx_checks = {}
    r._lx_events = []
    r._lx_cpu = []
    meta = dict(runner=type(r).__name__, target=inspect_weights(r.model), draft=inspect_weights(getattr(s,'model',None)),
                speculator=type(s).__name__, sampler=type(getattr(r,'rejection_sampler',None)).__name__,
                memory=int(torch.npu.memory_allocated()),rank=int(getattr(worker,'rank',0)))
    if os.getenv('LX_ENGRAM_NODES'):
        meta['engram_placement']=sys.modules['placement910'].allocation_stats
    meta['hccl_env']={k:os.getenv(k) for k in ('HCCL_OP_EXPANSION_MODE','HCCL_DETERMINISTIC','HCCL_BUFFSIZE')}
    if os.getenv('LX_A3_EP_ALLGATHER')=='1':
        from vllm_ascend import ascend_forward_context as fc
        if fc.get_current_hardware_profile().moe_comm_policy != fc.MoECommPolicy.ALLGATHER:
            raise RuntimeError('A3 MoE policy changed during setup')
        meta['moe_policy']='ALLGATHER'
    cache=getattr(s,'draft_logits',None)
    if cache is not None:
        value=getattr(cache,'values',None)
        if isinstance(value,torch.Tensor):
            meta['draft_cache']=[list(value.shape),str(value.dtype)]
    if os.getenv('LX_HIDDEN_SUM'):
        meta['hidden_sum']=sys.modules['reduce910'].coverage()
    if 'ep8910' in sys.modules:
        meta['stream_ep']=sys.modules['ep8910'].coverage()
    if 'nz8910' in sys.modules:
        meta['nz8']=sys.modules['nz8910'].coverage()
        draft_stats=sys.modules['nz8910'].coverage(128)
        if draft_stats['validated']:meta['nz5']=draft_stats
    if 'w2pad910' in sys.modules:
        meta['w2_pad']=sys.modules['w2pad910'].coverage()
    meta['chip']=str(torch.npu.get_device_name())
    meta['rank']=int(getattr(worker,'rank',0))
    def mark(tag):
        if not r._lx_diag: return
        e = torch.npu.Event(enable_timing=True)
        e.record()
        r._lx_events.append((len(r._lx_rows)-1,tag,e,perf_counter_ns()))
        if r._lx_diag == 'events':
            r._lx_cpu.append((get_ident(), thread_time_ns()))
            if tag == 'target_graph_in':
                state = getattr(r, 'model_state', None)
                pending = getattr(state, 'has_pending_engram', None)
                if isinstance(pending, bool):
                    row = r._lx_rows[-1]
                    row['engram_pending'] = pending
                    row['engram_graph_inputs'] = getattr(state, '_engram_graph_inputs', None) is not None
    def check(tag,x):
        if r._lx_diag is True and isinstance(x,torch.Tensor) and tag not in r._lx_checks and len(r._lx_rows)>3:
            r._lx_checks[tag] = x.detach().clone()
    prev = r.execute_model
    def execute_model(scheduler_output,*args,**kw):
        t = perf_counter_ns()
        row = dict(ns=t,t=int(scheduler_output.total_num_scheduled_tokens),
                   k=sum(len(v) for v in scheduler_output.scheduled_spec_decode_tokens.values()),
                   new=len(scheduler_output.scheduled_new_reqs))
        r._lx_rows.append(row)
        mark('execute')
        return prev(scheduler_output,*args,**kw)
    r.execute_model = execute_model
    def wrap(obj,attr,tag):
        if obj is None or not hasattr(obj,attr): return
        orig = getattr(obj,attr)
        def wrapped(*a,**k):
            if tag.endswith('_graph') and r._lx_rows:
                d = a[0] if a else k.get('desc')
                r._lx_rows[-1][tag] = int(getattr(d,'num_tokens',-1))
            mark(tag+'_in')
            if tag=='sample': check('hidden',a[0] if a else k.get('hidden_states'))
            y = orig(*a,**k)
            if tag in ('logits','draft','draft_logits'): check(tag,y)
            mark(tag+'_out')
            return y
        setattr(obj,attr,wrapped)
    wrap(getattr(r,'cudagraph_manager',None),'run_fullgraph','target_graph')
    wrap(r,'sample','sample')
    wrap(getattr(r,'model_state',None),'compute_sample_logits','logits')
    wrap(s,'propose','draft')
    wrap(getattr(s,'query_cudagraph_manager',None),'run_fullgraph','draft_graph')
    wrap(getattr(s,'model',None),'compute_logits','draft_logits')
    return meta


def memory_snapshot(npu):
    """Sample after the request sync. Allocator peaks span the worker lifetime."""
    data={}
    for key,attr in (('allocated','memory_allocated'),('reserved','memory_reserved'),
                     ('peak_reserved','max_memory_reserved')):
        fn=getattr(npu,attr,None)
        if fn is not None:
            try:
                data[key]=int(fn())
            except (RuntimeError,NotImplementedError):
                pass
    info=getattr(npu,'mem_get_info',None)
    if info is not None:
        try:
            free,total=map(int,info())
            if 0<=free<=total and total>0:
                data.update(free=free,total=total)
        except (RuntimeError,NotImplementedError):
            pass
    return data


def fetch(worker, next_diag=False):
    import torch
    r = worker.model_runner
    torch.npu.synchronize()
    r._lx_diag = next_diag
    events = []
    if r._lx_events:
        start = r._lx_events[0][2]
        for i,tag,e,t in r._lx_events:
            events.append([i,tag,float(start.elapsed_time(e)),t])
    checks = {}
    for k,v in r._lx_checks.items():
        t=v.detach().float().cpu()
        finite=torch.isfinite(t)
        nz=t[finite]
        checks[k]=dict(shape=list(t.shape),finite=int(finite.sum()),total=t.numel(),nan=int(t.isnan().sum()),
                      std=float(nz.std()) if nz.numel()>1 else None,
                      mean=float(nz.mean()) if nz.numel() else None,
                      sample=t.flatten()[:6].tolist())
    out = dict(rows=r._lx_rows,events=events,checks=checks,peak=int(torch.npu.max_memory_allocated()))
    if getattr(r, '_lx_t6_batch', None) is not None:
        out['prepare_t6'] = r._lx_t6_batch.report()
    cpu = getattr(r, '_lx_cpu', ())
    if cpu and len(cpu) == len(events) and len({tid for tid,_ in cpu}) == 1:
        # A worker changing threads invalidates thread CPU deltas.
        out['event_cpu_ns'] = [t - cpu[0][1] for _,t in cpu]
    import sys
    import os
    if os.environ.get('DSV41_REAL_BENCH'):
        out['rank']=int(worker.rank)
        out['memory']=memory_snapshot(torch.npu)
        out['hooks']={k:sorted(getattr(sys.modules.get(k),'_lx_seen',())) for k in
                      ('kv910','slot910','qkv910')}
        out['hooks']['qb_rope']=sorted(getattr(sys.modules.get('qkv910'),'_qb_seen',()))
        out['hooks']['qb_capture']=sorted(getattr(sys.modules.get('qkv910'),'_qb_captured',()))
        for side in ('a','b'):
            out['hooks']['wo_'+side]=sorted(getattr(sys.modules.get('wo910'),'_seen_'+side,()))
            out['hooks']['wo_'+side+'_capture']=sorted(getattr(sys.modules.get('wo910'),'_captured_'+side,()))
        if 'ep8910' in sys.modules:
            out['hooks']['stream_ep']=sys.modules['ep8910'].coverage()
        if 'nz8910' in sys.modules:
            out['hooks']['nz8']=sys.modules['nz8910'].coverage()
            draft_stats=sys.modules['nz8910'].coverage(128)
            if draft_stats['validated']:out['hooks']['nz5']=draft_stats
        if 'wo910' in sys.modules:
            out['hooks']['wo8_layers']=sys.modules['wo910'].coverage()
        if 'share8' in sys.modules:
            out['hooks']['share8']=sys.modules['share8'].coverage()
        if 'engram_tp8' in sys.modules:
            out['hooks']['engram_tp8']=sys.modules['engram_tp8'].coverage()
        if 'boundary910' in sys.modules:
            out['hooks']['boundary910']=sys.modules['boundary910'].coverage()
        if 'paged910' in sys.modules:
            out['hooks']['paged910']=sys.modules['paged910'].coverage()
        if 'tail910' in sys.modules:
            out['hooks']['tail910']=sys.modules['tail910'].coverage()
        if 'c2meta910' in sys.modules:
            ep=os.getenv('LX_STREAM_EP')=='1'
            experts=sys.modules['ep8910' if ep else 'nz8910']
            out['hooks']['reuse']=dict(bias_steps=sys.modules['bias910'].captured_steps(),
                                      c2_rope=sys.modules['c2meta910'].coverage())
            if not ep:
                out['hooks']['reuse']['w1_mode']=experts._resident_mode
            if experts._core_plan is not None:
                out['hooks']['expert_grid'] = experts._core_plan.copy()
        if os.getenv('LX_AUX')=='1':
            out['hooks']['aux']=dict(
                lookups=sorted(sys.modules['meta910']._lookups),
                ngram=bool(sys.modules['engram910']._seen),
                scan_installed=sorted(sys.modules['scan910']._installed),
                graph_limits=sorted(getattr(r.cudagraph_manager,'_lx_length_graphs',{})))
        out['hooks']['mhc']=sorted(t for t,ok in getattr(sys.modules.get('mhc.adapter'),'_SEEN',()) if ok)
    if 'routeaudit' in sys.modules:
        out['routing']=sys.modules['routeaudit'].report(r)
    if 'routeprobe' in sys.modules:
        out['routing']=sys.modules['routeprobe'].report(r)
    r._lx_rows=[]
    r._lx_events=[]
    r._lx_cpu=[]
    r._lx_checks={}
    return out


def stat(xs):
    if not xs:return {}
    xs=sorted(xs)
    return dict(n=len(xs),mean=statistics.mean(xs),med=statistics.median(xs),p95=xs[math.ceil(.95*len(xs))-1],
                p99=xs[math.ceil(.99*len(xs))-1],lo=xs[0],hi=xs[-1])


def summary(data, spec=True, trim=3):
    rows=data['rows']
    shape=collections.Counter((r['t'],r['k'],r.get('target_graph'),r.get('draft_graph')) for r in rows)
    good=lambda r:r['t']==(6 if spec else 1) and r['k']==(5 if spec else 0) and not r['new']
    indices=[i for i in range(len(rows)-1) if good(rows[i]) and good(rows[i+1])]
    if trim and len(indices)>2*trim:indices=indices[trim:-trim]
    spans=[(rows[i+1]['ns']-rows[i]['ns'])/1e6 for i in indices]
    out=dict(shape={str(k):v for k,v in shape.items()},step_ms=stat(spans),peak_gib=data['peak']/2**30)
    if spans:out['normalized_tps']=(4661 if spec else 1000)/statistics.mean(spans)
    if data['checks']:out['checks']=data['checks']
    if 'routing' in data:
        out['expert_footprint']={key:stat([s['unique'] for s in layers if 'unique' in s])
                                 for key,layers in data['routing'].items()}
    if data['events']:
        dt=collections.defaultdict(dict)
        for i,tag,ms,ns in data['events']:
            dt[i][tag]=ms
        breakdown=collections.defaultdict(list)
        for i in indices:
            d=dt[i]
            if 'execute' not in d or 'execute' not in dt[i+1]:continue
            breakdown['cadence'].append(dt[i+1]['execute']-d['execute'])
            for x in ('target_graph','sample','logits','draft','draft_graph','draft_logits'):
                if x+'_in' in d and x+'_out' in d:breakdown[x].append(d[x+'_out']-d[x+'_in'])
        out['event_medians_ms']={k:statistics.median(v) for k,v in breakdown.items()}
    return out


class TimingExtension:
    def init_worker_extension(self):
        import importlib,os
        if os.getenv('LX_A3_EP_ALLGATHER')=='1':
            from vllm.config import get_current_vllm_config
            from vllm_ascend import ascend_forward_context as fc
            import torch.distributed as dist
            if (os.getenv('LX_STREAM_EP')!='1' or os.getenv('LX_EP_OVERLAP')!='1'
                    or os.getenv('LX_SHARD8') or os.getenv('LX_HIDDEN_SUM')):
                raise RuntimeError('Expected unmodified eight-rank EP communication')
            old=select_ep_allgather(fc,get_current_vllm_config(),dist.get_world_size())
            print('LX_A3_EP_POLICY',dist.get_rank(),old,'-> ALLGATHER',flush=True)
        if os.getenv('LX_TP8_W2_PAD')=='1':
            importlib.import_module('w2pad910').install()
            print('LX worker applied TP8 ModelSlim W2 padding 288 -> 320',flush=True)
        if os.getenv('LX_STREAM_EP')=='1':
            if os.getenv('LX_NZ8')=='1' or os.getenv('LX_TP8_W2_PAD')=='1':
                raise RuntimeError('EP8 and TP8 experts cannot share the same worker')
            importlib.import_module('ep8910').install()
            print('LX worker applied streaming EP8 AllGather W4A8 experts',flush=True)
        if os.getenv('LX_NZ8')=='1':
            draft=os.getenv('LX_NZ5')=='1'
            importlib.import_module('nz8910').install(draft=draft)
            print('LX worker applied TP8 W4A8 T6 NZ experts, draft T5', draft, flush=True)
        for mod in os.getenv('LX_PATCH','').split(','):
            if mod.strip():
                importlib.import_module(mod.strip()).install()
                print('LX worker applied',mod,flush=True)
        if os.getenv('DSV41_EP_BITMAP'):
            importlib.import_module('bitmap910').install()
            if os.getenv('DSV41_FAST8'):
                importlib.import_module('fast8').install()

    def lx_prepare_t6(self, mode):
        import prepare910
        return prepare910.switch(self, mode)

    def lx_launch_probe(self):
        """Run only after the measured requests inside each existing engine worker."""
        import torch
        from quick910 import launch_samples
        rank=int(self.rank)
        stream=torch.npu.Stream()
        torch.npu.synchronize()
        with torch.inference_mode(), torch.npu.stream(stream):
            samples=launch_samples(torch,stream,rank)
        return dict(rank=rank,world=8,samples=samples)

    def lx_route_begin(self):
        import routes910
        return routes910.begin(self)

    def lx_route_finish(self):
        import routes910
        return routes910.finish(self)

    def lx_install(self, diagnostics=True):
        return install(self,diagnostics)

    def lx_fetch(self, next_diag=False):
        return fetch(self, next_diag)

    def lx_rank0_profile(self,path,all_ranks=False):
        if int(self.rank)==0 or all_ranks:
            if path and all_ranks:
                from pathlib import Path
                path=str(Path(path)/f'rank{int(self.rank)}')
            if path:
                import torch
                import torch_npu.profiler as prof
                torch.npu.synchronize()
                self._lx_rank_prof=prof.profile(activities=[prof.ProfilerActivity.NPU],
                    on_trace_ready=prof.tensorboard_trace_handler(path,analyse_flag=False),
                    experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level0))
                self._lx_rank_prof.start()
            elif getattr(self,'_lx_rank_prof',None) is not None:
                import torch
                torch.npu.synchronize()
                self._lx_rank_prof.stop()
                self._lx_rank_prof=None
        return int(self.rank)

    def lx_profile(self,path):
        import torch
        import torch_npu.profiler as prof
        torch.npu.synchronize()
        if path:
            p = prof.profile(activities=[prof.ProfilerActivity.NPU],
                             on_trace_ready=prof.tensorboard_trace_handler(path),
                             experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level0))
            self._lx_prof=p
            p.start()
        else:
            self._lx_prof.stop()
            self._lx_prof=None
        return True
