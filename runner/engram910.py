"""BS1 2/3/4-gram Engram lookup indices. Use 36 independent AIV blocks at T6."""
import torch
import triton
import triton.language as tl
import os


@triton.jit
def _bs1_ngram(tokens,positions,lookback,dead,past_dead,mapping,factors,primes,offsets,output,
               PAD:tl.constexpr, VOC:tl.constexpr):
    # [T,2,3,8], one 8-head group per invocation. All products are
    # non-negative int64 by construction of upstream EngramLayout.
    idx=tl.program_id(0)
    layer=idx//3%2
    num=idx%3+2
    t=idx//6
    pos=tl.load(positions+t)
    blocked=pos<0
    value=tl.full((),0,tl.int64)
    for shift in tl.static_range(4):
        j=t-shift
        cur=tl.maximum(j,0)
        prev=tl.maximum(-1-j,0)
        raw=tl.where(j>=0,tl.load(tokens+cur),tl.load(lookback+prev))
        inactive=tl.where(j>=0,tl.load(dead+cur),tl.load(past_dead+prev))
        known=(raw>=0)&(raw<VOC)
        safe=tl.where(known,raw,0)
        source=tl.load(mapping+safe)
        source=tl.where(known,source,PAD)
        blocked=blocked|(pos<shift)|(known & (inactive!=0))|(source==-1)
        x=tl.where(blocked,PAD,source).to(tl.int64)
        f=tl.load(factors+layer*4+shift)
        value=value ^ tl.where(shift<num,x*f,0)
    col=tl.arange(0,8)
    key=(idx%6)*8+col
    h=tl.load(primes+key)
    out=value%h+tl.load(offsets+key)
    tl.store(output+idx*8+col,out)


def install():
    from vllm_ascend.models.deepseek_v41.engram.hash_state import AscendNgramHashState as Hash
    original=Hash.forward
    compare=os.getenv('LX_ENGRAM_CHECK','0')=='1'
    seen=set()
    def forward(self,input_ids,positions,query_start_loc,dead_mask,lookback_token_ids,lookback_dead_mask,
                slot_mapping=None,block_table=None,**kw):
        def ref():
            return original(self,input_ids,positions,query_start_loc,dead_mask,lookback_token_ids,lookback_dead_mask,
                            slot_mapping,block_table,**kw)
        if (self.use_slot_cache or input_ids.numel()!=6 or query_start_loc.numel()!=2 or
            self.multipliers.shape!=(2,4) or self.primes.shape!=(2,3,8) or dead_mask is None or
            lookback_dead_mask is None or lookback_token_ids.shape[-1]!=3 or kw or
            not all(t.is_contiguous() for t in (input_ids,positions,dead_mask,lookback_token_ids,
                 lookback_dead_mask,self.token_map,self.multipliers,self.primes,self.offsets))):
            return ref()
        out=torch.empty((6,2,24),device=input_ids.device,dtype=torch.int32)
        _bs1_ngram[(36,)](input_ids,positions,lookback_token_ids,dead_mask,lookback_dead_mask,
                          self.token_map,self.multipliers,self.primes,self.offsets,out,
                          self.pad_id,self.token_map.numel())
        active=torch.npu.is_current_stream_capturing()
        if active not in seen:
            seen.add(active)
            print('LX_ENGRAM bs1 hash',active,flush=True)
        if compare and not active:
            base=ref()
            if not torch.equal(base.cpu(),out.cpu()):
                raise AssertionError((base[0].cpu(),out[0].cpu()))
            print('LX_ENGRAM match',flush=True)
        return out
    Hash.forward=forward
