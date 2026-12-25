import torch,torch_npu as n
torch.npu.set_device(0)
torch.manual_seed(1123)
for t in (6,5):
    z=torch.randn((64,t,5120)).bfloat16()
    q,sc=map(lambda x:torch.stack(x).cpu(),zip(*(n.npu_dynamic_quant(v) for v in z.npu())))
    x=z.float()
    pk=x.abs().amax(-1)
    print("scale",[(k,int((sc!=v).sum())) for k,v in [('div',pk/127.),('mul',pk*(1./127)),('inv',1./(127./pk))]])
    for k,v in [('inv',x*(1./sc[...,None])),('div',x/sc[...,None]),('mul',x*(127./pk[...,None])),('pre',x*127/pk[...,None])]:
        print(k,[(u,int((q!=p.round()).sum())) for u,p in [('fp32',v),('fp16',v.half()),('bf16',v.bfloat16())]])
    idx=(q!=(x*(1./sc[...,None])).round()).nonzero()[:6]
    for a,b,c in idx:print('tie',float(x[a,b,c]),float(pk[a,b]),float(x[a,b,c]/sc[a,b]),int(q[a,b,c]))
