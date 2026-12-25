from fast_moe import *
import time,sys
torch.npu.set_device(1)
torch.manual_seed(12)
D='npu:1'
args=list(map(int,sys.argv[1:])) or [8,6,2304,6]
e,k,i,t=args
x=torch.randn(t,5120,device=D,dtype=BF)
start=time.time()
m=FastMoE(e,k,intermediate=i,device=D)
torch.npu.synchronize()
print('init',time.time()-start,torch.npu.memory_allocated()/1e6,n.get_npu_format(m.w13[0]),n.get_npu_format(m.s13[0]))
y=m(x)
print('base',y.shape,y.float().norm().item(),y[0,:8])
load_custom()
m.fused=True
yf=m(x)
print('fused routed',yf.shape,yf.float().norm().item(),yf[0,:8],torch.nn.functional.cosine_similarity(y.float(),yf.float()))
m.fused_shared=True
ys=m(x)
print('fused both',ys.shape,ys.float().norm().item(),ys[0,:8],torch.nn.functional.cosine_similarity(y.float(),ys.float()))
