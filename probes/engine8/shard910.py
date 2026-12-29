"""Dummy-only TP8+EP8 model shards on one, two or four real vLLM workers."""
import os
from collections import Counter
from dataclasses import replace
from trace910 import TimingExtension

import torch
import torch.distributed as dist

_calls = Counter()
_reducer = None


def adapt_group(g, physical, name):
    assert g.world_size == physical and g.rank_in_group == dist.get_rank()
    pg = g.device_group
    assert dist.get_world_size(pg) == physical
    rank = g.rank_in_group
    def count(method, x, dim=-1):
        if torch.npu.is_current_stream_capturing():
            _calls[str((name, method, tuple(x.shape),dim))] += 1
    def all_reduce(x):
        count('sum', x)
        if physical == 1:
            return x
        y = x.clone()
        dist.all_reduce(y,group=pg)
        return y
    def all_gather(x, dim=-1):
        count('gather', x, dim)
        shards = [x]
        if physical > 1:
            shards = [torch.empty_like(x) for _ in range(physical)]
            dist.all_gather(shards, x.contiguous(), group=pg)
        return torch.cat(shards * (8//physical), dim=dim)
    def scatter(x, dim=-1):
        count('scatter', x, dim)
        assert x.size(dim) % 8 == 0
        return all_reduce(x).chunk(8,dim)[rank].contiguous()
    def gather(x,dst=0,dim=-1):
        y = all_gather(x,dim)
        return y if rank == dst else None
    g.world_size = 8
    g.all_reduce = g._all_reduce_out_place = all_reduce
    g.all_gather = g._all_gather_out_place = all_gather
    g.reduce_scatter = g._reduce_scatter_out_place = scatter
    g.gather = gather


def group_evidence(g, physical):
    """Record actual process-group membership independently of the logical width."""
    pg=g.device_group
    size,rank=dist.get_world_size(pg),dist.get_rank(pg)
    if (size!=physical or rank!=dist.get_rank() or rank!=g.rank_in_group
            or g.world_size!=8 or not 0<=rank<size):
        raise RuntimeError('Unexpected partial TP8 communicator or rank order')
    backend=str(dist.get_backend(pg))
    if physical>1 and 'hccl' not in backend.lower():
        # On multi-backend groups get_backend may be "undefined".
        backend=str(dist.get_backend_config(pg))
        if 'hccl' not in backend.lower():
            raise RuntimeError('Partial EP8 requires an HCCL device process group')
    return dict(physical=size,logical=g.world_size,rank=rank,backend=backend)


def install():
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group, get_ep_group
    from vllm_ascend import ascend_forward_context as fc
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41MoE
    cfg=get_current_vllm_config()
    if cfg.load_config.load_format != 'dummy' or os.getenv('LX_SHARD8') != '1':
        raise ValueError('Only synthetic 8-way shard tests are supported')
    physical=dist.get_world_size()
    p=cfg.parallel_config
    assert physical in (1,2,4) and p.tensor_parallel_size==physical
    assert p.enable_expert_parallel == (os.getenv('LX_SHARD_LAYOUT','ep')=='ep')
    assert not p.enable_eplb and p.data_parallel_size==p.pipeline_parallel_size==1
    if physical==4 or os.getenv('LX_SHARD_PREPARE'):
        if (os.getenv('LX_SHARD_PREPARE')!=str(physical) or not p.enable_expert_parallel
                or os.getenv('LX_SHARD_SUM')):
            raise RuntimeError('Partial EP8 preparation requires matching ranks and native HCCL')
    if os.getenv('LX_ENGRAM_NODES'):
        # placement910.install guards the real eight-process runtime. Use the
        # same allocator hook without inventing peers in this dummy process.
        import placement910
        from vllm_ascend.models.deepseek_v41.engram.embedding import AscendParallelEngramEmbedding
        if not 0<=dist.get_rank()<physical:
            raise RuntimeError('Invalid partial EP8 placement rank')
        plan=placement910.engram_plan(os.environ['LX_ENGRAM_NODES'])
        placement910.allocation_stats=placement910.instrument_allocations(
            AscendParallelEngramEmbedding, plan, dist.get_rank)
    for name,group in [('tp',get_tp_group()),('ep',get_ep_group())]:
        adapt_group(group,physical,name)
    if physical > 1:
        # Ascend's EP AllGather finalizer issues its in-place sum directly
        # through torch.distributed, bypassing GroupCoordinator.all_reduce.
        actual_sum=dist.all_reduce
        if os.getenv('LX_SHARD_SUM'):
            from reduce910 import HiddenSum
            global _reducer
            _reducer=HiddenSum(get_tp_group().device_group,physical,os.environ['LX_SHARD_SUM'])
            actual_sum=_reducer
        def counted(tensor,*args,**kwargs):
            if torch.npu.is_current_stream_capturing() and kwargs.get('group') is get_tp_group().device_group:
                _calls[str(('hccl','sum',tuple(tensor.shape),-1))]+=1
            return actual_sum(tensor,*args,**kwargs)
        dist.all_reduce=counted
    p.tensor_parallel_size=8
    # Bind the MoE selection policy only. Preserve the device runtime and kernels.
    policy=replace(fc.get_current_hardware_profile(),moe_comm_policy=fc.MoECommPolicy.ALLGATHER)
    fc.get_current_hardware_profile=lambda:policy
    init=DeepseekV41MoE.__init__
    def configure(self,*a,**kw):
        init(self,*a,**kw)
        # This module also reads the physical process group size for its
        # expert-loading metadata. The process group itself stays physical.
        self.ep_size=8
        self.n_local_physical_experts=self.n_physical_experts//8
        self.physical_expert_start=self.ep_rank*self.n_local_physical_experts
        self.physical_expert_end=self.physical_expert_start+self.n_local_physical_experts
    DeepseekV41MoE.__init__=configure
    print('SHARD8 worker',dist.get_rank(),physical,'AllGather',flush=True)

def expert_weights(model, layers, experts, rank):
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    weights=[]
    pointers=set()
    for m in model.modules():
        if not isinstance(m,AscendRoutedExperts):
            continue
        sizes=m.moe_config
        ep=os.getenv('LX_SHARD_LAYOUT','ep')=='ep'
        if ep:
            assert sizes.ep_rank==rank and sizes.ep_size==8 and sizes.tp_size==1
        else:
            assert sizes.tp_rank==rank and sizes.tp_size==8 and sizes.ep_size==1
        e=experts//8 if ep else experts
        assert sizes.num_local_experts==e and sizes.num_experts==experts
        if ep:
            owner=m.ascend_expert_map.cpu()
            expected=torch.full((experts,),-1,dtype=owner.dtype)
            expected[e*rank:e*(rank+1)]=torch.arange(e,dtype=owner.dtype)
            assert torch.equal(owner,expected)
        else:
            assert m.ascend_expert_map is None
        w1,w2=m.w13_weight,m.w2_weight
        width=2304 if ep else 288
        k=width if ep or os.getenv('LX_TP8_W2_PAD')!='1' else 320
        assert w1.shape==(e,5120,width//4) and w2.shape==(e,k,640)
        assert w1.dtype==w2.dtype==torch.int32
        pointers.update((w1.data_ptr(),w2.data_ptr()))
        weights.append([list(w1.shape),list(w2.shape)])
    assert len(weights)==layers and len(pointers)==layers*2, (len(weights),len(pointers),layers)
    return dict(layers=layers,local=e,w1=weights[0][0],w2=weights[0][1],
                buffers=len(pointers),owner=rank)


class ShardTiming(TimingExtension):
    def lx_profile0(self, path):
        return TimingExtension.lx_rank0_profile(self, path)

    def lx_shard(self):
        r=self.model_runner
        extra={}
        if os.getenv('LX_SHARD_PREPARE'):
            from vllm.distributed import get_tp_group, get_ep_group
            n=int(os.environ['LX_SHARD_PREPARE'])
            extra['groups']=dict(tp=group_evidence(get_tp_group(),n),
                                 ep=group_evidence(get_ep_group(),n))
            if n>1 and not all(_calls[str(('hccl','sum',(t,5120),-1))] for t in (5,6)):
                raise RuntimeError('Missing captured HCCL sums for T5 or T6')
        if _reducer is not None:
            extra['reduction']=_reducer.coverage()
        import sys
        if 'bias910' in sys.modules:
            import bias910
            extra['bias_steps']=bias910.captured_steps()
        return dict(rank=self.rank,events=dict(_calls),**extra,
                    target=expert_weights(r.model,40,384,self.rank),
                    draft=expert_weights(r.speculator.model,3,128,self.rank))
