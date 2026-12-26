"""Small-M A3 MoE. Weights use ModelSlim INT4 NZ routed, INT8 NZ shared layout."""
import os
import glob
from functools import lru_cache
import torch
import torch_npu as n

BF = torch.bfloat16


def load_custom():
    if not hasattr(torch.ops._C_ascend, 'grouped_matmul_swiglu_quant_v2'):
        base = os.environ.get('VLLM_ASCEND_DIR','/vllm-workspace/vllm-ascend/vllm_ascend')
        torch.ops.load_library(glob.glob(os.path.join(base, 'vllm_ascend_C.*so'))[0])


def _w4(e, k, out, device, gen, pack=None):
    # [E,K,N/8] INT32 NZ, scale stored as float32 bits in low 32 bits of INT64.
    s = (torch.rand(e, out, generator=gen, device=device) * .4 + .8) / (4.61 * k**.5)
    packed = torch.empty((e, k, out//2), device=device, dtype=torch.int8)
    b = torch.empty_like(s)
    for start in range(0,e,4):
        sl = slice(start,start+4)
        w = torch.randint(-8,8,(min(e-start,4), k, out), generator=gen, device=device, dtype=torch.int8)
        b[sl] = 8.0 * w.float().sum(1) * s[sl]
        pi = n.npu_convert_weight_to_int4pack(w.view(-1,out).int()) if pack is None else pack(w)
        packed[sl].copy_(pi.view(torch.int8).view(-1,k,out//2))
    w = n.npu_format_cast(packed,29).view(torch.int32).contiguous()
    return w, s.contiguous().view(torch.int32).long().unsqueeze(1), b


def _w8(k, out, device, gen):
    w = torch.randint(-127,128,(k,out),generator=gen,device=device,dtype=torch.int8)
    s = (torch.rand(out,generator=gen,device=device)*.4+.8)/(73.6*k**.5)
    return n.npu_format_cast(w,29), s.bfloat16()


def transposed_int4_nz(w):
    """Build the distinct physical layout expected by the A3 auto-tiled W4A8 GMM.

    Standard NZ stores [E,K,N/2] int8. The tuned kernel reads [E,N,K/2] NZ
    while ACL still expects the original [E,K,N/8] logical int32 shape.
    Neither the channel scales nor the per-channel correction bias change.
    """
    e,k,n8 = w.shape
    raw = n.npu_format_cast(w.view(torch.int8),2)
    dst = torch.empty((e,n8*8,k//2),device=w.device,dtype=torch.int8)
    for start in range(0,e,4):
        sl = slice(start,start+4)
        # Work in FP16 for these exact small integer operations. INT8 shifts
        # on this runtime can fall back to a much slower conversion path.
        # Construct two signed bytes for each 2x2 tile of int4 values.
        # Within each new byte, the first K entry is unsigned in [0,15]
        # and the other is signed in [-8,7], so int8 conversion never clips.
        f=raw[sl].view(-1,k//2,2,n8*4).half()
        a,b=f.unbind(2)
        ahi=(a*.0625).floor()
        bhi=(b*.0625).floor()
        alo=a-ahi*16.
        blo=b-((b+8.)*.0625).floor()*16.
        low=alo+blo*16.
        high=ahi-(ahi*.0625).floor()*16.+bhi*16.
        packed=torch.stack((low,high),dim=-1).flatten(-2).to(torch.int8)
        dst[sl].copy_(packed.transpose(-1,-2))
    return n.npu_format_cast(dst,29).view(torch.int32).contiguous().view_as(w)


def prepare_tuned(w13,w2,mode="both"):
    assert mode in ("up","down","both")
    return (transposed_int4_nz(w13[0]) if mode != "down" else None,
            transposed_int4_nz(w2[0]) if mode != "up" else None)


def _tuned(x,scale,grp,weights,transposed):
    _,sc,b=weights
    return n.npu_grouped_matmul(
        [x],[transposed],scale=[sc],bias=[b],per_token_scale=[scale],
        split_item=2,group_type=0,group_list=grp,group_list_type=1,
        output_dtype=BF,tuning_config=[6,1])[0]


def _gmm(x, scale, grp, weights):
    w, sc, b = weights
    return n.npu_grouped_matmul(
        [x], [w], scale=[sc], bias=[b], per_token_scale=[scale], split_item=2,
        group_type=0, group_list=grp, group_list_type=1, output_dtype=BF,
    )[0]


def _clip_act(x):
    a,b = x.chunk(2,-1)
    a.clamp_(max=10.)
    b.clamp_(min=-10.,max=10.)
    return n.npu_dynamic_quant(n.npu_swiglu(x))


@lru_cache(None)
def _shared_stream(device):
    return torch.npu.Stream(device=device)


class FastMoE:
    """Capture-safe, inference only. Set torch.npu.set_device(...) before construction."""
    def __init__(self, experts=8, topk=6, hidden=5120, intermediate=2304, device='npu:0',
                 seed=123, gate_seed=None, fused=False, fused_shared=False,
                 overlap=False, fused_combine=False, tuned=False):
        assert experts >= topk > 0 and hidden%64==intermediate%64==0
        self.e, self.k = experts, topk
        self.h, self.i = hidden, intermediate
        self.fused = fused
        self.fused_shared = fused_shared
        self.fused_combine = fused_combine
        self.stream = _shared_stream(device) if overlap else None
        if fused or fused_shared or tuned:
            load_custom()
        torch.npu.config.allow_internal_format = True
        gen = torch.Generator(device=device).manual_seed(seed)
        # Identical gate on TP ranks even when expert seeds differ.
        ggate = torch.Generator(device="cpu").manual_seed(seed if gate_seed is None else gate_seed)
        self.gate = (torch.randn(hidden,experts,generator=ggate) / hidden**.5).bfloat16().T.contiguous().to(device).T
        self.bias = (torch.randn(experts,generator=ggate)*.03).to(device)
        self.w13 = _w4(experts,hidden,intermediate*2,device,gen)
        self.w2 = _w4(experts,intermediate,hidden,device,gen)
        self.s13 = _w8(hidden,intermediate*2,device,gen)
        self.s2 = _w8(intermediate,hidden,device,gen)
        self.s13_fp = self.s13[1].float()
        self.tuned_weights = None
        if tuned:
            assert (experts in (8,16,32) and hidden == 5120 and intermediate in (1152,2304))
            self.tuned_weights = prepare_tuned(self.w13,self.w2,mode="both" if tuned is True else tuned)

    def route(self, x):
        logits = torch.mm(x, self.gate, out_dtype=torch.float32)
        probs, ids, _ = n.npu_moe_gating_top_k(
            logits, k=self.k, bias=self.bias, group_select_mode=1, renorm=0,
            norm_type=2, out_flag=False, routed_scaling_factor=1.5)
        return probs, ids

    def dispatch(self, q, scale, ids):
        return n.npu_moe_init_routing_v2(
            q, ids, scale=scale, active_num=ids.numel(), expert_num=self.e,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0,self.e], quant_mode=-1)

    def shared(self, q, scale):
        if self.fused_shared:
            u = n.npu_quant_matmul(q,*self.s13,output_dtype=torch.int32)
            a,ts = torch.ops._C_ascend.npu_dequant_swiglu_quant(
                x=u,weight_scale=self.s13_fp,activation_scale=scale,
                activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=10.)
        else:
            u = n.npu_quant_matmul(q,*self.s13,pertoken_scale=scale,output_dtype=BF)
            a,ts = _clip_act(u)
        return n.npu_quant_matmul(a,*self.s2,pertoken_scale=ts,output_dtype=BF)

    def up(self,q,scale,grp):
        if self.tuned_weights is not None and self.tuned_weights[0] is not None:
            u = _tuned(q,scale,grp,self.w13,self.tuned_weights[0])
            # The BF16 input branch of DequantSwigluQuantV2 skips the clamp on
            # this A3 release, so run ClippedSwiglu before dynamic quantization.
            return n.npu_dynamic_quant(n.npu_clipped_swiglu(
                u,interleaved=False,alpha=1.,limit=10.,bias=0.))
        if self.fused:
            w,s,b=self.w13
            return torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
                x=q, weight=[w], weight_scale=[s.squeeze(1)], x_scale=scale,
                group_list=grp, weight_assist_matrix=[b], dequant_mode=0,
                group_list_type=1, swiglu_limit=10.)
        return _clip_act(_gmm(q,scale,grp,self.w13))

    def __call__(self, x):
        if self.stream is not None:
            here = torch.npu.current_stream()
            self.stream.wait_stream(here)
            with torch.npu.stream(self.stream):
                shared = self.shared(*n.npu_dynamic_quant(x))
        p,ids = self.route(x)
        if self.stream is None:
            q,scale = n.npu_dynamic_quant(x)
            v,idx,grp,xs = self.dispatch(q,scale,ids)
        else:
            v,idx,grp,xs = n.npu_moe_init_routing_v2(
                x, ids, active_num=ids.numel(), expert_num=self.e,
                expert_tokens_num_type=1, expert_tokens_num_flag=True,
                active_expert_range=[0,self.e], quant_mode=1)
        a,ts = self.up(v,xs,grp)
        if self.tuned_weights is not None and self.tuned_weights[1] is not None:
            y = _tuned(a,ts,grp,self.w2,self.tuned_weights[1])
        else:
            y = _gmm(a,ts,grp,self.w2)
        if self.stream is None:
            shared = self.shared(q,scale)
        else:
            here.wait_stream(self.stream)
        if self.fused_combine:
            return n.npu_moe_finalize_routing(
                y, shared, None, None, p.bfloat16(), idx, ids,
                drop_pad_mode=2, k=self.k)
        routed = n.npu_moe_token_unpermute(y,idx,probs=p.bfloat16())
        return routed + shared
