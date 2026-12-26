"""Exercise real 0.35 ModelSlim preparation and GMM2 with the W2 pad installed."""
import json
import os
from types import SimpleNamespace as NS

import torch
import torch_npu as n
from runner import w2pad910
from nzcheck import load_custom,scenario,routing,act,padded_down,padded_up
from moe.fast_moe import _gmm


@torch.inference_mode()
def check(t,e,k,stream):
    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod as Method

    seed=9951+t
    up,down,x,ids,p=scenario(t,e,k,seed)
    expected=padded_down(down)
    full=padded_up(up)
    # Reverse the per-channel view to construct a synthetic ModelSlim shard.
    def checkpoint(w):
        return n.npu_format_cast(w.view(torch.int8),2).transpose(1,2).contiguous()
    def scales(sc):return sc.int().view(torch.float32).view(e,-1,1)
    layer=NS(w13_weight=checkpoint(up[0]),w2_weight=checkpoint(down[0]),
             w13_weight_scale=scales(up[1]),w2_weight_scale=scales(down[1]),
             w13_scale_bias=up[2].unsqueeze(-1),w2_scale_bias=down[2].unsqueeze(-1))
    method=Method.__new__(Method)
    method.use_expert_weight_list=False
    method.process_weights_after_loading_modelslim(layer)
    assert layer._lx_w2_pad
    for key,ref in (('w13',up),('w2',expected)):
        v=key+'_weight'
        nd=getattr(layer,v)
        assert torch.equal(nd,n.npu_format_cast(ref[0].view(torch.int8),2))
        assert torch.equal(getattr(layer,v+'_scale').reshape(-1),ref[1].reshape(-1))
        assert torch.equal(getattr(layer,key+'_scale_bias'),ref[2])
        setattr(layer,v,method._pack_to_int32(n.npu_format_cast(nd,29)))
    seen=0
    for count in (t,128):
        hidden=torch.randn(count,5120,device='npu').bfloat16()
        labels=torch.rand(count,e,device='npu').topk(k,1).indices.int().contiguous()
        q,idx,groups,sx=routing(hidden,labels,e)
        def run():
            mid,sm=act(up,q,sx,groups)
            ctx=NS(layer=layer,group_list=groups,group_list_type=1)
            return method.apply_gmm2(ctx,mid,sm)
        run()
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):out=run()
        for i in range(12):
            hidden.normal_()
            a,_,_,s=routing(hidden,labels,e)
            q.copy_(a)
            sx.copy_(s)
            graph.replay()
            mid,sm=act(full,q,sx,groups)
            ref=_gmm(mid,sm,groups,expected)
            stream.synchronize()
            assert torch.isfinite(ref).all()
            assert torch.equal(ref.cpu(),out.cpu()),(t,count,i,int((out!=ref).sum()))
            seen+=ref.numel()
    print(json.dumps(dict(t=t,e=e,k=k,seed=seed,replays=12,checked=seen,
                          counts=w2pad910.coverage(),errors=0)),flush=True)


if __name__=='__main__':
    assert __debug__ and os.environ.get('TASK_QUEUE_ENABLE')=='1'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    w2pad910.install()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for params in ((6,384,6),(5,128,3)):check(*params,stream)
