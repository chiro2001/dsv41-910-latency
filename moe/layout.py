from fast_moe import *
from fast_moe import _gmm
from check import dequant4,unpack
from bench import timing
import sys
torch.set_grad_enabled(False)
torch.npu.set_device(1)
torch.manual_seed(123)
D='npu:1'
i=int(sys.argv[1])
m=FastMoE(8,6,intermediate=i,device=D,fused=True,fused_shared=True)
def run():
    for wt in [m.w2,m.w13]:
        w,sc,b=wt
        E,K,L=w.shape;N=8*L
        g=torch.tensor([5,6,4,5,4,5,2,5],device=D,dtype=torch.int64)
        x=torch.randint(-127,128,(36,K),device=D,dtype=torch.int8)
        ts=torch.rand(36,device=D)*.03
        def fn(weight,c):
            return n.npu_grouped_matmul([x.clone()],[weight],scale=[sc],bias=[b],per_token_scale=[ts],split_item=2,group_type=0,group_list=g,group_list_type=1,output_dtype=BF,tuning_config=c)[0]
        y=fn(w,[]).float()
        raw,_,_=dequant4(wt)
        t=unpack(raw).to(D)
        def nz(z):
            pi=n.npu_convert_weight_to_int4pack(z.contiguous().view(-1,z.shape[-1]).int())
            return n.npu_format_cast(pi.view(torch.int8).view(E,z.shape[1],-1).clone(),29).view(torch.int32).contiguous()
        def compare(name,ww):
            z=fn(ww,[6,1]).float()
            print(K,N,name,n.get_npu_format(ww),ww.shape,((z-y).norm()/y.norm()).item(),torch.nn.functional.cosine_similarity(y.flatten(),z.flatten(),dim=0).item())
        compare('base',w)
        wt2=nz(t.transpose(1,2))
        print('shape',wt2.shape,n.get_npu_format(wt2))
        compare('transpose_view',wt2.view_as(w))
        compare('swapped_int4',nz(t.view(E,K//64,64,N//64,64).transpose(2,4).reshape(E,K,N)))
        compare('transpose_NZ', nz(t.transpose(1,2).reshape(E,N//64,64,K//64,64).permute(0,3,1,2,4).reshape(E,K//64,N//64,64,64).permute(0,1,3,2,4).reshape(E,K,N)))
        for cname,c in [('base',[]),('tuned',[6,1])]:
            r=timing(lambda:fn(w,c),warm=4,n_sample=7,reps=3,unroll=24)
            print(K,N,cname,r['median_us'])
run()
