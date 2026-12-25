"""Untimed validation. Record actual device router IDs on every graph replay."""
import torch
import triton
import triton.language as tl

CAP=256
_all=[]


@triton.jit
def _write(counter,buf,ids,n:tl.constexpr,capacity:tl.constexpr):
    row=tl.load(counter)
    j=tl.arange(0,64)
    value=tl.load(ids+j,j<n,other=0)
    tl.store(buf+(row%capacity)*n+j,value,j<n)
    tl.store(counter,row+1)


def install():
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts as Layer
    prev=Layer._select_experts
    def record(self,*a,**kw):
        p,ids=prev(self,*a,**kw)
        if ids.shape in ((6,6),(5,3)):
            if not hasattr(self,'_lx_ids'):
                self._lx_ids=(torch.zeros(1,dtype=torch.int32,device=ids.device),
                              torch.empty(CAP,ids.numel(),dtype=torch.int32,device=ids.device))
                _all.append((self,ids.shape))
            _write[(1,)](*self._lx_ids,ids.contiguous(),ids.numel(),CAP)
        return p,ids
    Layer._select_experts=record
    print('LX_ROUTE device ID audit enabled, exclude timings',flush=True)


@torch.inference_mode()
def report(r):
    import numpy as np
    result={'target':[],'draft':[]}
    for m,shape in _all:
        step,ids=m._lx_ids
        n=int(step[0])
        take=min(n,CAP)
        step.zero_()
        if not take:continue
        arr=ids[:take].cpu().numpy()
        e=int(m.moe_config.num_experts)
        assert arr.min()>=0 and arr.max()<e
        unique=1+(np.diff(np.sort(arr,axis=1),axis=1)!=0).sum(axis=1)
        count=np.bincount(arr.reshape(-1),minlength=e)
        rank0=(arr<e//2).sum(axis=1)
        skew=np.maximum(rank0,arr.shape[1]-rank0)-arr.shape[1]/2
        result['target' if shape[0]==6 else 'draft'].append(dict(
            e=e,total_steps=n,recorded=take,unique=float(unique.mean()),min_unique=int(unique.min()),
            max_unique=int(unique.max()),std=float(unique.std()),rank0_mean=float(rank0.mean()),
            pair_skew_mean=float(skew.mean()),pair_skew_p95=float(np.percentile(skew,95)),
            active_over_window=int((count>0).sum()),hist=count.tolist()))
    return result
