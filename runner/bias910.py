"""Merge DSpark's per-step Markov-bias sum into both categorical kernels.

Limit the specialization to one row with the original full-vocabulary path.
Keep stock sampling, RNG, cache positions and logits rounding. Only construct
new callables locally. Target sampling still uses its original functions.
"""
import importlib
import inspect
import linecache
import os
import textwrap
import torch
import triton

_steps=set()

def captured_steps():
    return sorted(_steps)

def edit(src,anchor,repl):
    if src.count(anchor)!=1:
        raise RuntimeError('Unexpected v0.35 categorical sampler: '+anchor[:55])
    return src.replace(anchor,repl)

def biased(fn,prep):
    source=textwrap.dedent(inspect.getsource(fn.fn))
    if not source.startswith('@triton.jit'):
        raise RuntimeError('Expected a Triton categorical kernel')
    suffix='prepare' if prep else 'sample'
    new='lxr_bias_'+('categorical_prepare_mass' if prep else 'categorical_sample_1k')
    source=edit(source,'def '+fn.fn.__name__+'(', 'def '+new+'(')
    source=edit(source,'    logits_ptr,\n    logits_stride,','    logits_ptr,\n    bias_ptr,\n    logits_stride,')
    if prep:
        anchor='        if logits_cache_ptr is not None:'
        addr='offsets'
        mask='mask'
    else:
        source=edit(source,'position = tl.load(pos_ptr + token_idx).to(tl.int32)',
                    'position = tl.load(pos_ptr + token_idx).to(tl.int32) - 1')
        anchor='        if APPLY_TEMPERATURE:\n            safe_temp ='
        addr='token_ids'
        mask='active_token_mask'
    inject=('        adjustment = tl.load(bias_ptr + '+addr+', mask='+mask+', other=0.).to(tl.float32)\n'
            '        logits = (logits + adjustment).to(logits_ptr.dtype.element_ty).to(tl.float32)\n')
    source=edit(source,anchor,inject+anchor)
    filename='<lx-ascend-bias-'+suffix+'>'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    env=dict(fn.fn.__globals__)
    exec(compile(source,filename,'exec'),env)
    return env[new]

def compile_sampler():
    mod=importlib.import_module('vllm_ascend.ops.triton.sample.categorical_sample')
    if (mod._COARSE_BLOCK_SIZE,mod._FINE_BLOCK_SIZE,mod._NUM_FINE_BLOCKS)!=(8192,1024,8):
        raise RuntimeError('Unexpected v0.35 categorical sampler block sizes')
    if mod._categorical_sample_kernel.fn.__name__!='lxr_categorical_sample_kernel_1k':
        raise RuntimeError('Install scan910 before bias910')
    prepare=biased(mod._categorical_prepare_mass_kernel,True)
    sample=biased(mod._categorical_sample_kernel,False)

    def run(logits,bias,idx,temperature,seeds,pos,cache,col):
        # BS1. All rows have the same 129280-logit vocabulary including the tail.
        n,v=logits.shape
        blocks=triton.cdiv(v,8192)
        d=logits.device
        argmax=torch.empty((n,blocks),dtype=torch.int64,device=d)
        mx=torch.empty((n,blocks),dtype=torch.float32,device=d)
        mass=torch.empty_like(mx)
        fine=torch.empty((n,blocks,8),dtype=torch.float32,device=d)
        out=torch.empty(n,dtype=torch.int64,device=d)
        meta=(argmax,blocks,mx,blocks,mass,blocks,fine,blocks*8,8)
        col_is_vec=col.ndim>0
        prepare[(min(blocks,mod._get_vectorcore_num()),)](
            *meta,cache,cache.stride(0),cache.stride(1),col,logits,bias,logits.stride(0),
            idx,temperature,n,v,blocks,COARSE_BLOCK_SIZE=8192,FINE_BLOCK_SIZE=1024,
            NUM_FINE_BLOCKS=8,APPLY_TEMPERATURE=True,PER_TOKEN_COL=col_is_vec)
        sample[(1,)](out,*meta,logits,bias,logits.stride(0),idx,seeds,col,pos,temperature,n,v,blocks,
            COARSE_BLOCK_SIZE=8192,FINE_BLOCK_SIZE=1024,NUM_FINE_BLOCKS=8,
            PADDED_NUM_BLOCKS=triton.next_power_of_2(blocks),APPLY_TEMPERATURE=True,
            IS_DRAFTING=True,PER_TOKEN_COL=col_is_vec)
        return out
    return run

def install():
    if os.getenv('LX_SHARD8')!='1' and (os.getenv('DSV41_REAL_BENCH')!='1' or os.getenv('LX_REUSE')!='1'):
        raise RuntimeError('Enable draft bias only in the dummy runner or the reuse benchmark')
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator as Spec
    old=Spec._sample_logits
    run=compile_sampler()
    def sample_logits(self,logits,idx_map,sample_pos,step,bias=None):
        eligible=(bias is not None and logits.shape==(1,129280) and bias.shape==logits.shape
                  and logits.dtype in (torch.float32,torch.bfloat16) and bias.dtype==logits.dtype
                  and self._fuse_markov_bias and self.draft_logits is not None
                  and self.draft_logits.row_mapping is None and self.draft_watermarker is None
                  and self.acceptance_estimator is None and not self.use_fp64_gumbel
                  and self._d2t_scatter_index is None and self.num_speculative_steps==5
                  and idx_map.numel()==sample_pos.numel()==1 and self._step_cols[step].numel()==1
                  and logits.stride(1)==bias.stride(1)==1 and self.draft_logits.values.ndim==3
                  and self.draft_logits.values.shape[-1]>=logits.shape[-1]
                  and self.draft_logits.values.stride(-1)==1)
        if not eligible:return old(self,logits,idx_map,sample_pos,step,bias)
        if torch.npu.is_current_stream_capturing():
            _steps.add(step)
        return run(logits,bias,idx_map,self.temperature,self.seeds,sample_pos,
                   self.draft_logits.values,self._step_cols[step])
    Spec._sample_logits=sample_logits
