import torch
import torch_npu
import mhc910 as m
import bench
from bench import inputs,compare
import time
@torch.inference_mode()
def main():
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    torch.npu.set_device(0)
    m.initialize()
    cpu=inputs(6,106)
    a=tuple(t.npu() for t in cpu)
    n=m.native_mhc(*a)
    w=cpu[5]
    for label,z in [('RTZ',w),('RNE',((w.view(torch.int32)+4095+((w.view(torch.int32)>>13)&1)) & -8192).view(torch.float32)),('RUP',((w.view(torch.int32)+4096) & -8192).view(torch.float32)),('BF16',w.bfloat16().float()),('float',w)]:
        ref=m._cpu_pre(n[0].cpu(),z,*cpu[6:8],cpu[2],m.NORM_EPS,m.HC_EPS,m.ITERS,hf32=label=='RTZ')
        compare(label,n[2:],ref[1:],names=('post','comb','pre'),strict=False)
    for k in [1,10,50,100]:
        for label,fn in [('norm',lambda:m._norm(a[0],a[-1],m.NORM_EPS)),('native',lambda:m.native_mhc(*a)),('fused',lambda:m.fused_mhc(*a))]:
            g,out=bench.capture(fn,k)
            for j in range(2):
                ev1,ev2=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                torch.npu.synchronize()
                t=time.perf_counter()
                ev1.record()
                for _ in range(30): g.replay()
                ev2.record()
                torch.npu.synchronize()
                t=(time.perf_counter()-t)*1e6/(k*30)
                print(k,label,j,'wall',round(t,3),'event',round(ev1.elapsed_time(ev2)*1e3/(30*k),3))
if __name__=='__main__': main()
