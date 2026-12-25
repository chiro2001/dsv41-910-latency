from fast_moe import *
from fast_moe import _gmm
from bench import timing
from check import dequant4,unpack
import sys
D='npu:1'
torch.npu.set_device(1)
torch.manual_seed(123)
torch.set_grad_enabled(False)
i=int(sys.argv[1])
m=FastMoE(8,6,intermediate=i,device=D,fused=True,fused_shared=True)
def compare(wt,x,g,c0,c1):
    w,sc,b=wt
    t=torch.ones(x.shape[0],device=D)*.033
    def fn(c,z):
        return n.npu_grouped_matmul([z],[w], scale=[sc],bias=[b],per_token_scale=[t],split_item=2,group_type=0,group_list=g,group_list_type=1,output_dtype=BF,tuning_config=c)[0]
    org=x.clone()
    base=fn(c0,org).float()
    obs=x.clone()
    y=fn(c1,obs).float()
    diff=(base-y).norm(dim=1).cpu()
    norm=base.norm(dim=1).cpu()
    cs=torch.nn.functional.cosine_similarity(base,y).cpu()
    err=diff/norm
    print(c0,c1,round((x!=org).float().mean().item(),4),round((x!=obs).float().mean().item(),4),[round(a,3) for a in err.tolist()[:12]],'cs', [round(a,3) for a in cs.tolist()[:8]],'norm rel',round((y.norm()/base.norm()).item(),3))
    return base,y
for wt,width in [(m.w2,i),(m.w13,5120)]:
    for dist in [[1]*8,[5,6,4,5,4,5,2,5],[2]*8,[8]*8]:
        g=torch.tensor(dist,device=D,dtype=torch.int64)
        print('width',width,'groups',dist)
        x=torch.randint(-127,128,(sum(dist),width),device=D,dtype=torch.int8)
        for c1 in [[6,0],[6,1]]:
            compare(wt,x,g,[],c1)
        for sh in [1,16,-16]:
            compare(wt,torch.full_like(x,sh),g,[],[6,1])
