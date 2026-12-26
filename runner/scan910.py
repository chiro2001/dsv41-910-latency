"""Use a vector scan for the 1024-way inverse-CDF comparison on A3.

Keep the stock random generator, coarse and fine mass, residuals, distributions
and fallback. A result close to a prefix boundary uses the stock scan again.
Patching only the worker's own imported Triton kernels leaves vLLM unchanged.
"""
import importlib
import inspect
import linecache
import os
import textwrap
import triton
import triton.language as tl

_installed=set()


@triton.jit
def _prefix_1k_guarded(mass,threshold):
    # All masses are nonnegative and have no cancellation. A serial 1024
    # prefix incurs gamma(1023) < 6.11e-5 relative FP32 error. The vector
    # tree has 10 dependent levels. Use an extra margin for the comparison.
    j=tl.arange(0,1024)
    approx=mass
    for level in tl.static_range(10):
        offset=1<<level
        other=tl.gather(approx,tl.maximum(j-offset,0),0)
        approx=approx+tl.where(j>=offset,other,0.)
    gap=tl.min(tl.abs(approx-threshold),axis=0)
    if gap<=tl.abs(threshold)*0.000075+2.0e-34:
        prefix=tl.cumsum(mass,axis=0)
    else:
        prefix=approx
    return prefix


def rewrite(module,name,threshold,tag):
    old=getattr(module,name)
    source=textwrap.dedent(inspect.getsource(old.fn))
    needle='token_prefix = tl.cumsum(token_mass, axis=0)'
    if source.count(needle)!=1 or not source.startswith('@triton.jit'):
        raise RuntimeError('CANN categorical kernel no longer matches expected interface')
    target_name='lxr_'+name.lstrip('_')+'_1k'
    source=source.replace('def '+name+'(', 'def '+target_name+'(')
    source=source.replace(needle,'token_prefix = _prefix_1k_guarded(token_mass, '+threshold+')')
    filename=f'<lxr-ascend-{target_name}-{tag}>'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    context=dict(vars(module),_prefix_1k_guarded=_prefix_1k_guarded)
    exec(compile(source,filename,'exec'),context)
    setattr(module,name,context[target_name])
    return old


def install():
    stage=os.getenv('LX_SCAN','both')
    assert stage in ('draft','target','both')
    if stage!='target':
        draft=importlib.import_module('vllm_ascend.ops.triton.sample.categorical_sample')
        assert draft._FINE_BLOCK_SIZE==1024 and draft._COARSE_BLOCK_SIZE==8192
        rewrite(draft,'_categorical_sample_kernel','token_threshold','draft')
        _installed.add('draft')
    if stage!='draft':
        target=importlib.import_module('vllm_ascend.ops.triton.spec_decode.resample')
        assert target._RESAMPLE_BLOCK_SIZE==1024
        rewrite(target,'_categorical_finalize_kernel','remaining_threshold','target')
        _installed.add('target')
    print('LX_SCAN fp32 1k prefixes',stage,flush=True)
