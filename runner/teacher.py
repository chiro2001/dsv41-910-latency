"""Validation only. Feed a fixed BS1 verification block after normal prefill.

All target positions and the prompt are the same across variants. Export the
first target graph's layer residuals and logits, independent of free running
sampled token differences. Timings from this run are invalid for performance.
"""
import os
import torch
from pathlib import Path
from functools import wraps
from collections import defaultdict

buffers={}
draft_buffers={}


def _copy(storage,key,t):
    if key not in storage or storage[key].shape!=t.shape:
        storage[key]=torch.empty_like(t,memory_format=torch.contiguous_format)
    storage[key].copy_(t)


def install():
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer
    orig=Layer.forward
    @wraps(orig)
    def audited(self,positions,hidden_states,pre_mix,*args,**kw):
        y=orig(self,positions,hidden_states,pre_mix,*args,**kw)
        if y[0].shape[0] in (5,6):
            stage=buffers if y[0].shape[0]==6 else draft_buffers
            _copy(stage,'r%02d'%self.layer_idx,y[0])
            _copy(stage,'mix%02d'%self.layer_idx,y[1])
        return y
    Layer.forward=audited
    print('LX_TEACHER diagnostics only; fixed verification token IDs',flush=True)


def instrument(worker):
    import numpy as np
    r=worker.model_runner
    root=Path(os.environ['LX_TEACHER_DIR'])
    root.mkdir(exist_ok=True,parents=True)
    orig_prep=r.prepare_inputs
    orig_logits=r.model_state.compute_sample_logits
    orig_propose=r.speculator.propose
    info={}
    counts=defaultdict(int)
    rank=int(worker.rank)
    def prepare(*a,**kw):
        batch=orig_prep(*a,**kw)
        if batch.num_draft_tokens==0:info.clear()
        if batch.num_draft_tokens==5 and not info:
            ids=batch.input_ids[:6]
            ids.copy_((100+((batch.positions[:6]*129+7)%60000)).to(ids.dtype))
            info['ids']=ids.clone()
            info['pos']=batch.positions[:6].clone()
        return batch
    def logits(x):
        output=orig_logits(x)
        if x.shape[0]==6 and 'ids' in info and 'logits' not in info:
            info['hidden']=x.clone()
            info['logits']=output.clone()
            if not rank:
                info.update({k:v.clone() for k,v in buffers.items()})
        return output
    def propose(*args,**kwargs):
        # Only the validation proposal sees the forced anchor. Inputs to
        # verification of the following steps do not enter comparison.
        capture=('logits' in info and 'draft_ids' not in info)
        if capture:
            if 'last_sampled' in kwargs:kwargs['last_sampled']=torch.full_like(kwargs['last_sampled'],4711)
            elif len(args)>=8:
                parts=list(args); parts[7]=torch.full_like(parts[7],4711);args=tuple(parts)
        out=orig_propose(*args,**kwargs)
        if capture:
            info['draft_ids']=r.speculator.input_buffers.input_ids[:5].clone()
            info['draft_pos']=r.speculator.input_buffers.positions[:5].clone()
            info['draft_out']=out.clone()
            if not rank:
                info.update({'d_'+k:v.clone() for k,v in draft_buffers.items()})
                path_id=int(info['pos'][0])
                counts[path_id]+=1
                path=root/('t%d_%d.npz'%(path_id,counts[path_id]))
                np.savez(path,**{k:v.float().cpu().numpy() for k,v in info.items()})
                print('LX_TEACHER saved',str(path),'target',len(buffers),'draft',len(draft_buffers),flush=True)
        return out
    r.prepare_inputs=prepare
    r.model_state.compute_sample_logits=logits
    r.speculator.propose=propose
