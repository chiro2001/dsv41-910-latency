"""Optional capture-only, synchronous hidden-state reductions for the T6/T5 probe."""
from collections import Counter

import torch
import torch.distributed as dist


class HiddenSum:
    def __init__(self,group,world,method):
        if (world not in (2,8) or dist.get_world_size(group)!=world
                or method not in ('gather','fp32')):
            raise ValueError('Expected a two- or eight-rank hidden-state sum')
        self.group=group
        self.world=world
        self.method=method
        self.original=dist.all_reduce
        self.counts=Counter()
        if method=='gather':
            from ranksum910 import combine
            self.combine=combine
            self.gather=dist.all_gather_single if hasattr(dist,'all_gather_single') else dist.all_gather_into_tensor
            # Compile both shapes outside graph capture. Check the same rank
            # order as the independent communication probe without doing I/O.
            for t in (5,6):
                g=torch.Generator().manual_seed(2471+t)
                parts=torch.randn((world,t,5120),generator=g).bfloat16()
                ref=parts[0].float()
                for v in parts[1:]:
                    ref.add_(v)
                out=torch.empty((t,5120),device='npu',dtype=torch.bfloat16)
                self.combine(parts.to('npu'),out,world)
                if not torch.equal(out.cpu(),ref.bfloat16()):
                    raise ValueError('Fixed-order FP32 sum preflight failed')

    def __call__(self,tensor,op=dist.ReduceOp.SUM,group=None,async_op=False,**kw):
        if (group is not self.group or tuple(tensor.shape) not in ((5,5120),(6,5120))
                or not torch.npu.is_current_stream_capturing()):
            return self.original(tensor,op=op,group=group,async_op=async_op,**kw)
        if (op!=dist.ReduceOp.SUM or async_op or kw or not tensor.is_contiguous()
                or tensor.dtype!=torch.bfloat16 or tensor.device.type!='npu'):
            raise ValueError(f'Unsupported captured reduction {op} {async_op} {tuple(kw)} {tensor.dtype} {tensor.stride()}')
        self.reduce_in_place(tensor)
        self.counts[tensor.size(0)]+=1

    def reduce_in_place(self,tensor):
        n=tensor.size(0)
        if self.method=='fp32':
            buf=tensor.float()
            self.original(buf,group=self.group)
            tensor.copy_(buf)
        else:
            buf=tensor.new_empty((self.world*n,5120))
            self.gather(buf,tensor,group=self.group)
            self.combine(buf,tensor,self.world)

    def coverage(self):
        return dict(method=self.method,world=self.world,t5=self.counts[5],t6=self.counts[6])


_state=None


def install():
    """Patch only the TP process group in a dedicated eight-rank benchmark worker."""
    from functools import wraps
    import os
    from vllm.distributed import get_tp_group
    global _state
    if (_state is not None or os.getenv('DSV41_REAL_BENCH')!='1' or dist.get_world_size()!=8
            or get_tp_group().world_size!=8 or os.getenv('LX_SHARD8')=='1'):
        raise RuntimeError('Hidden sums require an isolated eight-rank benchmark process')
    group=get_tp_group().device_group
    _state=HiddenSum(group,8,os.environ['LX_HIDDEN_SUM'])

    @wraps(_state.original)
    def captured(tensor,*args,**kwargs):
        return _state(tensor,*args,**kwargs)
    dist.all_reduce=captured


def coverage():
    return _state.coverage() if _state is not None else None


def preflight(world,method):
    """Exercise actual capture on both widths with a fresh input on every replay."""
    group=dist.group.WORLD
    rank=dist.get_rank()
    stream=torch.npu.Stream()
    reducer=HiddenSum(group,world,method)
    with torch.inference_mode(),torch.npu.stream(stream):
        for t in (5,6):
            x=torch.empty((t,5120),dtype=torch.bfloat16,device='npu')
            for _ in range(3):
                x.fill_(rank+1)
                reducer.reduce_in_place(x)
            if not (x.cpu()==world*(world+1)//2).all():
                raise RuntimeError('Eager hidden sum mismatch')
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                reducer(x,group=group)
            for j in range(6):
                gen=torch.Generator().manual_seed(2311+31*t+(j%3))
                values=torch.randint(-15,16,(world,t,5120),generator=gen).bfloat16()
                if method=='gather' and j%3:
                    values=torch.randn(values.shape,generator=gen).bfloat16()
                # FP32 AllReduce uses the exact-integer oracle. Its floating
                # order and stability are measured by the separate graph probe.
                reference=values[0].float()
                for part in values[1:]:
                    reference.add_(part)
                x.copy_(values[rank])
                graph.replay()
                if not torch.equal(x.cpu(),reference.bfloat16()):
                    raise RuntimeError(f'Captured hidden sum mismatch T={t} repeat={j}')
        if reducer.counts!={5:1,6:1}:
            raise RuntimeError('Did not capture both hidden sums')
