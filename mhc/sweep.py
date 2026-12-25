import torch
import torch_npu
import mhc910 as m
from bench import inputs,capture,compare,perf
@torch.inference_mode()
def main():
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    torch.npu.set_device(0)
    m.initialize()
    for t in [6,5]:
        print('T',t)
        a=tuple(z.npu() for z in inputs(t,100+t))
        ref=m.native_mhc(*a)
        compare('fused/native',m.fused_mhc(*a),ref)
        for iters in (1,3,5,10,20,40):
            perf('fused'+str(iters),lambda:m.fused_mhc(*a,iterations=iters),100,4,12)
        for k,fn in [('post',lambda:m._post(a[0],a[1],a[3],a[4])),
                     ('postcollapse',lambda:m.tail(*a[:5])),
                     ('postnorm',lambda:m.tail(*a[:5],a[-1])),
                     ('native',lambda:m.native_mhc(*a)),
                     ('split',lambda:m.split_mhc(*a)),
                     ('mix1',lambda:torch.ops.lxr_mhc910.mixes(*a,m.NORM_EPS,m.HC_EPS,1,False)),
                     ('mix20',lambda:torch.ops.lxr_mhc910.mixes(*a,m.NORM_EPS,m.HC_EPS,20,False))]:
            perf(k,fn,128,4,12)
if __name__=='__main__': main()
