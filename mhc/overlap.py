"""Smoke-test side-stream overlap with BF16/INT8 projections in ACLGraph."""
import argparse
import torch
import torch_npu
import mhc910 as m
from bench import inputs,capture,compare,perf

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',type=int,required=True)
    ap.add_argument('--tokens',type=int,default=6)
    ap.add_argument('--width',type=int,default=1792)
    ap.add_argument('--bf16',action='store_true')
    args=ap.parse_args()
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    torch.npu.set_device(args.device)
    m.initialize()
    t=args.tokens
    a=tuple(z.npu() for z in inputs(t,32))
    native=m.Overlap(native=True)
    split=m.Overlap(native=False)
    w=torch.randn(args.width,5120,dtype=torch.bfloat16,device='cpu').npu()
    if args.bf16:
        proj=lambda y:torch.mm(y,w.t())
    else:
        w,s=torch_npu.npu_dynamic_quant(w)
        def proj(y):
            x,ps=torch_npu.npu_dynamic_quant(y)
            return torch_npu.npu_quant_matmul(x,w.t(),s,pertoken_scale=ps,output_dtype=torch.bfloat16)
    def chain(op,stream):
        r,y,p,c,b=op(*a)
        z=proj(y)
        if stream is not None: stream.finish()
        return r,y,p,c,b,z
    for label,op,stream in [('native',m.native_mhc,None),('fused',m.fused_mhc,None),
                             ('overlap-native',native.step,native),('overlap-mixes',split.step,split)]:
        fn=lambda:chain(op,stream)
        graph,out=capture(fn,1)
        for seed in [100,101]:
            for dst,src in zip(a,inputs(t,seed)): dst.copy_(src)
            graph.replay()
            torch.npu.synchronize()
            ref=chain(m.native_mhc,None)
            compare(label,out[:5],ref[:5])
            assert torch.equal(out[5],proj(out[1]))
        perf(label,fn,64,7,12)
    perf("projection",lambda:proj(a[0]),64,7,12)

if __name__=='__main__':
    main()
