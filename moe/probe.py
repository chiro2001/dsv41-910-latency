import torch,torch_npu as n,os,glob
torch.ops.load_library(glob.glob(os.environ['VLLM_ASCEND_DIR']+'/vllm_ascend_C.*so')[0])
torch.npu.set_device(1)
D='npu:1'
torch.npu.config.allow_internal_format=True
torch.manual_seed(12)
for E in [8,16,32,64]:
 x=torch.randn(6,E,device=D)
 b=torch.randn(E,device=D)*.1
 s=torch.nn.functional.softplus(x).sqrt()
 ids=(s+b).topk(6).indices
 p=s.gather(1,ids)
 p=p/p.sum(1,keepdim=True)*1.5
 for op in [n.npu_moe_gating_top_k,torch.ops._C_ascend.moe_gating_top_k_hash]:
  try:
   ps,ii,_=op(x,k=6,bias=b,group_select_mode=1,renorm=0,norm_type=2,out_flag=False,routed_scaling_factor=1.5)
   print(E,op,ps.dtype,ii.dtype,ii.shape,(ii==ids).int().sum().item(),(ps-p).abs().max().item())
  except Exception as ex: print(str(ex)[:1300])
x=torch.randn(6,5120,device=D,dtype=torch.bfloat16)
u,s=n.npu_dynamic_quant(x)
print('x',u.shape,s.shape)
q,idx,grp,scale=n.npu_moe_init_routing_v2(x,ids.int(),active_num=36,expert_num=E,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,E],quant_mode=1)
print("route",q.shape,idx.shape,grp.shape,grp.dtype,scale.shape,idx,ids,grp)
print('equal',(q==u.index_select(0,idx//6)).all().item(),(scale-s.index_select(0,idx//6)).abs().max().item())
u2,idx2,grp2,scale2=n.npu_moe_init_routing_v2(u,ids.int(),scale=s,active_num=36,expert_num=E,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,E],quant_mode=-1)
print('reindex',u2.shape,(q==u2).all().item(),(scale2-scale).abs().max().item())
print("qmm",torch.ops.npu.npu_quant_matmul._schemas)
print('int4')
a=torch.randint(-8,8,(3,5120,256),dtype=torch.int8,device=D)
r=n.npu_convert_weight_to_int4pack(a.to(torch.int32))
print(r.shape,r.dtype,r.flatten()[:3],a.flatten()[:24])
