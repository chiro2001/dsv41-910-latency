"""Retain captured Top-K index buffers. Copy only in dedicated untimed requests."""
from functools import wraps
import hashlib
import sys

import torch

_saved = {}


def install():
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts as Layer
    original = Layer._select_experts

    @wraps(original)
    def select(self,*args,**kwargs):
        w, ids = original(self,*args,**kwargs)
        if ids.shape in ((6,6),(5,3)) and torch.npu.is_current_stream_capturing():
            t,k = ids.shape
            if self.moe_config.num_experts != (384 if t==6 else 128):
                raise RuntimeError('Unexpected expert count')
            limit = getattr(sys.modules.get('dynamic910'),'_record_limit',0)
            _saved.setdefault((t,limit),{})[id(self)]=ids
        return w,ids

    Layer._select_experts=select


def begin(worker):
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts as Layer
    r=worker.model_runner
    if hasattr(r,'_route_batch'):
        raise RuntimeError('Route recorder already running')
    buffers={}
    for t,model in ((6,r.model),(5,r.speculator.model)):
        layers=[m for m in model.modules() if isinstance(m,Layer)]
        if len(layers)!=(40 if t==6 else 3):
            raise RuntimeError('Wrong layer count')
        for number,limit in _saved:
            if t==number:
                buffers[t,limit]=[ _saved[t,limit][id(layer)] for layer in layers ]
    ptrs=[x.data_ptr() for group in buffers.values() for x in group]
    if len(set(ptrs))!=len(ptrs) or not {(6,0),(5,0)}<=set(buffers):
        raise RuntimeError(('Missing independent routing buffers',len(ptrs),len(set(ptrs)),list(buffers)))
    batch={5:{},6:{}}
    def tapped(original,t):
        def replay(*args,**kwargs):
            result=original(*args,**kwargs)
            meta=r._lx_rows[-1]
            if (meta['t'],meta['k'],meta['new'])==(6,5,0):
                addr=t,meta.get('graph_limit',0) if t==6 else 0
                batch[t][len(r._lx_rows)-1]=torch.stack(buffers[addr])
            return result
        return replay
    undo=[]
    for t,g in ((6,r.cudagraph_manager),(5,r.speculator.query_cudagraph_manager)):
        undo.append((g,g.run_fullgraph))
        g.run_fullgraph=tapped(g.run_fullgraph,t)
    r._route_batch=batch,undo
    return int(worker.rank)


def finish(worker):
    r=worker.model_runner
    batch,undo=r._route_batch
    del r._route_batch
    for g,orig in undo:g.run_fullgraph=orig
    keys=sorted(set(batch[6]) & set(batch[5]))
    if len(keys)<10 or any(i+1!=j for i,j in zip(keys,keys[1:])):
        raise RuntimeError(('Missing consecutive pairs',len(keys)))
    rows={}
    result=dict(rank=int(worker.rank),steps=len(keys),first_step=keys[0])
    for t,name,num in ((6,'target',384),(5,'draft',128)):
        table=torch.stack([batch[t][j] for j in keys]).cpu().long()
        sorted_ids=table.sort(-1).values
        if (table.min()<0 or table.max()>=num or (sorted_ids.diff(dim=-1)==0).any() or
                not (table[1:]!=table[:-1]).any()):
            raise RuntimeError(('Invalid route replay',name))
        rows[name]=table.flatten(2).tolist()
        result[name+'_sha256']=hashlib.sha256(table.numpy().tobytes()).hexdigest()
    # Raw expert indices stay in the worker. Only return per-layer aliases on rank zero.
    if worker.rank==0:
        from route_data import aliases
        result['ids']={tag:aliases(values,tag) for tag,values in rows.items()}
    return result
