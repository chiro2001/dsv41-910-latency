import torch,torch_npu as n
torch.npu.set_device(0)
torch.npu.config.allow_internal_format=True
torch.manual_seed(71)
w=n.npu_format_cast(torch.randint(-127,128,(5120,1792),dtype=torch.int8,device='npu'),29)
for t in (6,5):
    out=[]
    for j in range(160):
        q,sx=n.npu_dynamic_quant(torch.randn(t,5120,device='npu',dtype=torch.bfloat16))
        ws=(torch.rand(1792,device='npu')*.0002+.0001).bfloat16()
        m=n.npu_quant_matmul(q,w,ws,output_dtype=torch.int32)
        ab=n.npu_quant_matmul(q,w,ws,pertoken_scale=sx,output_dtype=torch.bfloat16)
        out.append((m,sx,ws,ab))
    a,s,b,y=[torch.stack(x).cpu() for x in zip(*out)]
    a=a.float()
    b=b.float()[:,None]
    s=s[:,:,None]
    print('t',t,'n',a.numel(),'scale_first,weight_first,token_first',[int((v.bfloat16()!=y).sum()) for v in [a*(s*b),a*b*s,a*s*b]])
