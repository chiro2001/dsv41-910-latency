"""Experimental one-rank DSpark draft sampler for the B3 dummy benchmark.

The first 16 programs compute masses. Five additional programs draw the
stateless uniforms for the five positions. Each subsequent sample still
depends on the preceding sampled token via the original Markov-bias path.
The fine rescan reads the rounded logits already written by prepare.
"""
import inspect
import linecache
import os
import textwrap
from types import SimpleNamespace as NS

import torch
import base_shard910

_state = {}


def specialize(fn,prep):
    src=textwrap.dedent(inspect.getsource(fn.fn))
    old='lxr_bias_categorical_prepare_mass' if prep else 'lxr_bias_categorical_sample_1k'
    assert fn.fn.__name__==old and src.count('def '+old+'(')==1
    assert src.startswith('@triton.jit(')
    # No arithmetic in the worker partition is required for the fixed grid.
    start=src.index('    worker_id = tl.program_id(0).to(tl.int64)')
    header=src[:start].replace('def '+old+'(', 'def ds5_'+old+'(')
    for name in ('num_tokens','vocab_size','num_blocks'):
        assert header.count('        "'+name+'",\n')==header.count('    '+name+',\n')==1
        header=header.replace('        "'+name+'",\n','').replace('    '+name+',\n','    '+name+': tl.constexpr,\n')
    if prep:
        assert '    for task_idx in tl.range(task_start, task_start + task_count):' in src
        assert '        token_idx = task_idx // num_blocks_i64' in src
        assert '        block_idx = task_idx - token_idx * num_blocks_i64' in src
        prologue=('    token_idx = tl.full((), 0, tl.int64)\n'
                  '    block_idx = tl.program_id(0).to(tl.int64)\n'
                  '    lanes = tl.arange(0, COARSE_BLOCK_SIZE)\n'
                  '    fine_block_ids = tl.arange(0, NUM_FINE_BLOCKS)\n')
    else:
        assert '    for token_idx in tl.range(token_start, token_start + token_count):' in src
        prologue='    token_idx = tl.full((), 0, tl.int64)\n'
    body=src[src.index('        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)'):]
    assert 'for ' not in body.replace('for the','the') or all('for ' not in line or line.lstrip().startswith('#') for line in body.splitlines())
    body=textwrap.indent(textwrap.dedent(body),'    ')
    new=header+prologue+body
    filename='<ds5-'+old+'>'
    linecache.cache[filename]=(len(new),None,new.splitlines(True),filename)
    env=dict(fn.fn.__globals__)
    exec(compile(new,filename,'exec'),env)
    return env['ds5_'+old]


def _compile(fn,src,name):
    old=fn.fn.__name__
    assert src.count('def '+old+'(')==1
    src=src.replace('def '+old+'(', 'def '+name+'(')
    namefile='<'+name+'>'
    linecache.cache[namefile]=(len(src),None,src.splitlines(True),namefile)
    env=dict(fn.fn.__globals__)
    exec(compile(src,namefile,'exec'),env)
    return env[name]


def derive(prepare,sample):
    p,s=(textwrap.dedent(inspect.getsource(fn.fn)) for fn in (prepare,sample))
    assert 'def ds5_lxr_bias_categorical_prepare_mass(' in p
    assert 'def ds5_lxr_bias_categorical_sample_1k(' in s
    assert p.count('logits_cache_ptr + req_state_idx * logits_cache_stride_0 + col * logits_cache_stride_1 + offsets')==1
    assert p.index('logits = (logits + adjustment)') < p.index('if logits_cache_ptr is not None:') < p.index('logits = logits / temp')
    assert p.count('    block_idx = tl.program_id(0).to(tl.int64)')==1
    begin=s.index('    seed = tl.load(seeds_ptr + req_state_idx,')
    end=s.index('    threshold = uniform * total_mass')
    random=s[begin:end]
    assert random.count('spec_step_seed(seed, step)')==random.count('tl.rand(tl.randint(seed, position), tl.arange(0, 1))')==1
    assert 'position = tl.load(pos_ptr + token_idx).to(tl.int32) - 1' in random
    assert 'DRAFT_NOISE_SALT: tl.constexpr = 1 << 30' in random
    rng_before=s[s.index('    req_state_idx = tl.load('):s.index('    block_ids = tl.arange(')]
    assert '    is_random = temp != 0.0' in rng_before
    anchor='    num_tokens: tl.constexpr,'
    assert p.count(anchor)==s.count(anchor)==1
    p=p.replace(anchor,'    seeds_ptr,\n    draft_step_ptr,\n    pos_ptr,\n    uniforms,\n'+anchor)
    top,rest=p.split('    token_idx = tl.full((), 0, tl.int64)\n')
    assert '    block_idx = tl.program_id(0).to(tl.int64)\n' in rest
    # Program IDs 16..20 evaluate five original stateless draws. Their input
    # vectors are the same slices the per-step sample launch would consume.
    core=('    task = tl.program_id(0).to(tl.int64)\n'
          '    if task >= 16:\n'
          '        token_idx = task - 16\n'
          '        IS_DRAFTING: tl.constexpr = True\n')
    random=random.replace('step = tl.load(draft_step_ptr + token_idx) if PER_TOKEN_COL else tl.load(draft_step_ptr)',
                          'step = tl.load(draft_step_ptr + token_idx)')
    assert 'PER_TOKEN_COL' not in random
    p=top+core+textwrap.indent(rng_before+random,'    ')+'        tl.store(uniforms + token_idx, uniform)\n    else:\n'+textwrap.indent(
        '    token_idx = tl.full((), 0, tl.int64)\n'+rest,'    ')
    s=s[:begin]+'    uniform = tl.load(uniforms)\n'+s[end:]
    s=s.replace(anchor,'    uniforms,\n'+anchor)
    assert s.count('    adjustment = tl.load(bias_ptr + token_ids')==1
    old=s.index('    adjustment = tl.load(bias_ptr + token_ids')
    new=s.index('    if APPLY_TEMPERATURE:\n        safe_temp =',old)
    assert 'logits = (logits + adjustment).to(logits_ptr.dtype.element_ty).to(tl.float32)' in s[old:new]
    s=s[:old]+s[new:]
    return (_compile(prepare,p,'ds5_prepare_and_draw'),_compile(sample,s,'ds5_sample_cached'))


def reference_draw(sample):
    # Isolate the original one-position RNG from the fixed-grid sampler to
    # compare the five FP32 variates themselves as well as the sampled tokens.
    src=textwrap.dedent(inspect.getsource(sample.fn))
    before=src[src.index('    req_state_idx = tl.load('):src.index('    block_ids = tl.arange(')]
    draw=src[src.index('    seed = tl.load('):src.index('    threshold = uniform * total_mass')]
    assert draw.count('spec_step_seed(seed, step)')==1
    src=('@triton.jit\ndef '+sample.fn.__name__+'(expanded_idx_mapping_ptr, temp_ptr, seeds_ptr, draft_step_ptr, pos_ptr, out):\n'
         '    token_idx = tl.full((), 0, tl.int64)\n'
         '    IS_DRAFTING: tl.constexpr = True\n'
         '    PER_TOKEN_COL: tl.constexpr = False\n'+before+draw+'    tl.store(out, uniform)\n')
    return _compile(sample,src,'ds5_one_draw_check')


class Bind:
    def __init__(self,sp,regular,derived):
        self.sp=sp
        self.cache=sp.draft_logits.values
        self.regular=regular
        self.derived=derived
        self.u=torch.zeros((5,),dtype=torch.float32,device=self.cache.device)
        self.calls=[0,0]
        self.ready=False

    def initialize(self):
        sp=self.sp
        assert not self.ready and sp.num_speculative_steps==sp.num_query_per_req==5
        assert sp.max_num_reqs==1 and sp.draft_logits.row_mapping is None
        assert self.cache.shape==(1,5,129280) and self.cache.is_contiguous()
        assert self.cache.dtype in (torch.bfloat16,torch.float32)
        for vec,typ in ((sp.sample_idx_mapping,torch.int64),(sp.sample_pos,torch.int64),(sp._step_cols,torch.int32)):
            assert vec.shape==(5,) and vec.dtype==typ and vec.is_contiguous()
        assert sp.temperature.shape==sp.seeds.shape==(1,)
        assert sp.draft_tokens.shape==(1,5) and sp.draft_tokens.dtype==torch.int64
        assert sp.draft_tokens.is_contiguous()
        self.ready=True

    def run(self,kind,args,kw):
        j=self.calls[kind]
        assert self.ready and 0<=j<5 and self.calls[0]==self.calls[1]+kind
        sp=self.sp
        assert args[-3:]==(1,129280,16)
        assert kw['APPLY_TEMPERATURE'] and not kw['PER_TOKEN_COL']
        args=list(args)
        if kind==0:
            assert args[9].data_ptr()==self.cache.data_ptr() and args[10:12]==[646400,129280]
            assert args[12].data_ptr()==sp._step_cols[j].data_ptr()
            assert args[13].dtype==args[14].dtype==torch.bfloat16
            assert args[16].data_ptr()==sp.sample_idx_mapping[j].data_ptr()
            assert args[17].data_ptr()==sp.temperature.data_ptr()
            if j==0:
                args[-3:-3]=[sp.seeds,sp._step_cols,sp.sample_pos,self.u]
                result=self.derived[0][(21,)](*args,**kw)
            else:
                result=self.regular[0][(16,)](*args,**kw)
        else:
            assert kw['IS_DRAFTING'] and kw['PADDED_NUM_BLOCKS']==16
            assert args[10].dtype==args[11].dtype==torch.bfloat16
            assert args[13].data_ptr()==sp.sample_idx_mapping[j].data_ptr()
            assert args[14].data_ptr()==sp.seeds.data_ptr()
            assert args[15].data_ptr()==sp._step_cols[j].data_ptr()
            assert args[16].data_ptr()==sp.sample_pos[j].data_ptr()
            assert args[17].data_ptr()==sp.temperature.data_ptr()
            args[10]=self.cache[:,j]
            args[12]=args[10].stride(0)
            args[-3:-3]=[self.u[j:j+1]]
            result=self.derived[1][(1,)](*args,**kw)
        self.calls[kind]+=1
        return result


class Gate:
    def __init__(self,bind,kind):
        self.bind=bind
        self.kind=kind

    def __getitem__(self,grid):
        assert grid==((16,) if self.kind==0 else (1,))
        def run(*args,**kw):return self.bind.run(self.kind,args,kw)
        return run


def sequence(original,regular,derived,x,bias,temp,seeds,pos,mapping,dtype):
    dev=x.device
    steps=torch.arange(5,device=dev,dtype=torch.int32)
    single=reference_draw(regular[1])
    def one(use):
        cache=torch.full((1,5,129280),42.,device=dev,dtype=dtype)
        sp=NS(num_speculative_steps=5,num_query_per_req=5,max_num_reqs=1,draft_logits=NS(values=cache,row_mapping=None),
              temperature=temp,seeds=seeds,sample_pos=pos,sample_idx_mapping=mapping,_step_cols=steps,
              draft_tokens=torch.zeros((1,5),device=dev,dtype=torch.int64))
        b=Bind(sp,regular,derived)
        b.initialize()
        pair=(Gate(b,0),Gate(b,1)) if use else original
        outputs=[]
        for j in range(5):
            am=torch.zeros((1,16),device=dev,dtype=torch.int64)
            mx=torch.zeros_like(am,dtype=torch.float32)
            mass=torch.zeros_like(mx)
            fine=torch.zeros((1,16,8),device=dev,dtype=torch.float32)
            out=torch.full((1,),-1,device=dev,dtype=torch.int64)
            pre=am,16,mx,16,mass,16,fine,128,8
            options=dict(COARSE_BLOCK_SIZE=8192,FINE_BLOCK_SIZE=1024,NUM_FINE_BLOCKS=8,
                         APPLY_TEMPERATURE=True,PER_TOKEN_COL=False)
            idx=mapping[j:j+1]
            if not use:single[(1,)](idx,temp,seeds,steps[j],pos[j:j+1],b.u[j:j+1])
            pair[0][(16,)](*pre,cache,cache.stride(0),cache.stride(1),steps[j],x[:,j],bias[:,j],x.stride(0),
                            idx,temp,1,129280,16,**options)
            pair[1][(1,)](out,*pre,x[:,j],bias[:,j],x.stride(0),idx,seeds,steps[j],pos[j:j+1],temp,1,129280,16,
                           PADDED_NUM_BLOCKS=16,IS_DRAFTING=True,**options)
            outputs.extend((out,am,mx,mass,fine))
        if use:assert b.calls==[5,5]
        return outputs+[cache,b.u]
    return one(False),one(True)


def probe(original,regular,derived,device,dtype,count):
    gen=torch.Generator(device='cpu').manual_seed(53477)
    def rand(scale):
        return (torch.randn((1,5,129280),generator=gen,device='cpu')*scale).to(device,torch.bfloat16)
    checked=0
    for i in range(count):
        x=rand([1.,.125,.0001,3.0][i%4])
        bias=rand([.125,1.,.0025,.2][i%4])
        if i==2:x[:,:,8192:]=float('-inf')
        if i==3:x.zero_();bias.zero_()
        if i==4:x[:,:,0:-100]=float('-inf')
        if i==6:x[:,:,0:-1]=float('-inf')
        t=torch.tensor([[0.,.75,1.,1.125][i%4]],device=device,dtype=torch.float32)
        seeds=torch.tensor([77+i+(2**45 if i%3 else 0)],device=device,dtype=torch.int64)
        k=i*321+128
        pos=torch.tensor([k-1,k,k+1,k+4,k+9],device=device,dtype=torch.int64)
        im=torch.tensor([0,0,-1 if i==5 else 0,0,0],device=device,dtype=torch.int64)
        a,b=sequence(original,regular,derived,x,bias,t,seeds,pos,im,dtype)
        for j,(u,v) in enumerate(zip(a,b,strict=True)):
            u=u.cpu().contiguous()
            v=v.cpu().contiguous()
            assert u.dtype==v.dtype and u.shape==v.shape and torch.equal(u.view(torch.uint8),v.view(torch.uint8)),(i,j)
            checked+=1
    return checked


class Capture:
    """Use the specialization only during capture of the exact five-step chain."""
    def __init__(self, old, binding, kind):
        self.old = old
        self.binding = binding
        self.kind = kind

    def __getitem__(self, grid):
        if not torch.npu.is_current_stream_capturing():
            return self.old[grid]
        return Gate(self.binding, self.kind)[grid]


def coverage():
    bound = _state['binding']
    assert bound.ready and bound.calls == [5, 5]
    assert _state['fields'] == 6 * 27
    return dict(fields=_state['fields'], prepare=bound.calls[0], sample=bound.calls[1])


def install_sample():
    from board import classify
    from vllm.config import get_current_vllm_config
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator as Spec
    cfg = get_current_vllm_config()
    if not __debug__ or os.getenv('LX_SHARD8') != '1' or os.getenv('LX_SHARD_PREPARE') != '1':
        raise RuntimeError('Use the one-rank dummy preparation probe with assertions')
    assert cfg.load_config.load_format == 'dummy' and cfg.scheduler_config.max_num_seqs == 1
    assert torch.distributed.get_world_size() == 1 and cfg.parallel_config.tensor_parallel_size == 8
    assert classify(torch.npu.get_device_name(torch.npu.current_device())) == 'a2'
    mods = os.environ['LX_PATCH'].split(',')
    assert mods.index('scan910') < mods.index('bias910')
    run = inspect.getclosurevars(Spec._sample_logits).nonlocals['run']
    cells = dict(zip(run.__code__.co_freevars, run.__closure__, strict=True))
    keys = ('prepare','sample')
    original = tuple(cells[k].cell_contents for k in keys)
    regular = tuple(specialize(fn, j==0) for j, fn in enumerate(original))
    derived = derive(*regular)
    load = NPUModelRunner.load_model

    @torch.inference_mode()
    def ready(self, *args, **kwargs):
        result = load(self, *args, **kwargs)
        sp = self.speculator
        capture = sp.capture

        @torch.inference_mode()
        def before(*a, **kw):
            assert not _state and not torch.npu.is_current_stream_capturing()
            bound = Bind(sp, regular, derived)
            bound.initialize()
            assert sp._step_cols.cpu().tolist() == list(range(5))
            fields = probe(original, regular, derived, bound.cache.device, bound.cache.dtype, 6)
            assert fields == 162
            print('DRAFT_SAMPLE_CHECK', fields, str(bound.cache.dtype), flush=True)
            _state.update(binding=bound, fields=fields)
            for j, k in enumerate(keys):
                assert cells[k].cell_contents is original[j]
                cells[k].cell_contents = Capture(original[j], bound, j)
            try:
                result = capture(*a, **kw)
                print('DRAFT_SAMPLE_CAPTURE', coverage(), flush=True)
                return result
            finally:
                for j, k in enumerate(keys):
                    cells[k].cell_contents = original[j]
        sp.capture = before
        return result

    NPUModelRunner.load_model = ready


# Mounted as shard910.py exclusively by the one-rank sampler option.
# Reuse the identical TP/EP group setup and the original timing extension.
install = base_shard910.install


class ShardTiming(base_shard910.ShardTiming):
    def init_worker_extension(self):
        if os.getenv('DSV41_DRAFT_SAMPLE') != '1':
            raise RuntimeError('Sampler overlay missing its matching launcher')
        base_shard910.ShardTiming.init_worker_extension(self)
        install_sample()

    def lx_shard(self):
        rec = base_shard910.ShardTiming.lx_shard(self)
        rec['draft_sample'] = coverage()
        return rec
