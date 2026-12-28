"""Replay only routed W4A8 projections and the 88 small reductions in issue order."""
from collections import Counter
from pathlib import Path

from weights import require


def groups(ids,cap,even,layer,world):
    """Keep only the participating owners. Rebalancing preserves each expert's multiplicity."""
    require(all(0<=int(i)<8*cap for i in ids),'Route outside the expert table')
    count=Counter(int(i) for i in ids if int(i)<cap*world)
    out=[[0]*cap for _ in range(world)]
    if even:
        for i,(_,n) in enumerate(sorted(count.items(), key=lambda p:(-p[1],p[0]))):
            out[(layer+i)%world][i//world]=n
    else:
        for e,n in count.items():out[e//cap][e%cap]=n
    require(sorted(n for row in out for n in row if n)==sorted(count.values()),
            'Lost expert work while assigning owners')
    return out


def measure(bench,rank,mode):
    import torch
    import numpy as np
    import torch_npu
    import torch.distributed as dist
    R=dist.get_world_size()
    method={'inherit':'native','aiv-gather':'gather','aiv-fp32':'fp32'}[mode]
    reduce=dist.all_reduce
    if method!='native':
        from reduce910 import HiddenSum
        reduce=HiddenSum(dist.group.WORLD,R,method).reduce_in_place
    path=Path(__file__).resolve().parents[2]/'probes/w4a8/routes.npz'
    with np.load(path,allow_pickle=False) as masks:
        main,draft=masks['target128'][0],masks['draft128'][0]
    require(main.shape==(40,36) and draft.shape==(3,15),'Expected one complete T6/T5 route')
    routes=list(main)+list(draft)
    device='npu'
    def mat(cap,k,n):
        w=torch.full((cap,k,n//2),0x11,dtype=torch.int8,device=device)
        w=torch_npu.npu_format_cast(w,29).view(torch.int32).contiguous()
        scale=torch.full((cap,1,n),0x3f800000,dtype=torch.int64,device=device)
        bias=torch.full((cap,n),float(8*k),dtype=torch.float32,device=device)
        return w,scale,bias
    # Two 48-expert banks and one 16-expert bank. All INT4 nibbles are one.
    banks=[(mat(48,5120,4608),mat(48,2304,5120)) for _ in range(2)]
    banks.append((mat(16,5120,4608),mat(16,2304,5120)))
    xv=torch.ones((43,36,5120),dtype=torch.int8,device=device)
    yv=torch.ones((43,36,2304),dtype=torch.int8,device=device)
    sx=torch.ones(36,dtype=torch.float32,device=device)
    buf=torch.empty((81*6+7*5,5120),dtype=torch.bfloat16,device=device)
    tiles=buf[:486].split(6)+buf[486:].split(5)
    def kernel(x,w,ids,sz):
        return torch_npu.npu_grouped_matmul([x],[w[0]],scale=[w[1]],bias=[w[2]],per_token_scale=[sx[:sz]],
            split_item=2,group_type=0,group_list=ids,group_list_type=1,output_dtype=torch.bfloat16)[0]
    def reset():
        xv.fill_(1);yv.fill_(1);buf.fill_(1)
    def run_measure(key,even,comm,compute):
        seq=[]
        for i,labels in enumerate(routes):
            g=groups(labels,48 if i<40 else 16,even,i,R)
            group=g[rank]
            seq.append((sum(group),torch.tensor(group,dtype=torch.int64,device=device)))
        # Main: 1 + 2*40 reductions. Draft: 1 + 2*3. Only one row needs to
        # carry a dependency across boundaries. Predicates link tensors of
        # different widths without simulating activation, gating or attention.
        outputs=[]
        def run():
            outputs.clear()
            if comm:reduce(tiles[0])
            for i,(n,ids) in enumerate(seq):
                j=1+i*2+(i>=40)
                if i==40:
                    tiles[81][0].copy_(tiles[80][0].ne(0))
                    if comm:reduce(tiles[81])
                tiles[j][0].copy_(tiles[j-1][0].ne(0))
                if comm:reduce(tiles[j])
                if compute and n:
                    w=banks[i%2 if i<40 else 2]
                    xv[i,0].copy_(tiles[j][0].ne(0))
                    a=kernel(xv[i,:n],w[0],ids,n)
                    yv[i,:n].copy_(a[:,:2304].ne(0))
                    b=kernel(yv[i,:n],w[1],ids,n)
                    outputs.append((a,b,n))
                    tiles[j+1][0].copy_(b[0].ne(0))
                else:tiles[j+1][0].copy_(tiles[j][0].ne(0))
                if comm:reduce(tiles[j+1])
        def check():
            ref=R if comm else 1
            require((buf.cpu()==ref).all().item(),'Incorrect chain reductions')
            require(len(outputs)==(sum(n>0 for n,_ in seq) if compute else 0),'Missing local projections')
            for a,b,n in outputs:
                require(a.shape==(n,4608) and b.shape==(n,5120) and
                        (a.cpu()==5120).all().item() and (b.cpu()==2304).all().item(),
                        'Incorrect W4A8 projection in chain')
        bench(key,run,check,reset=reset)
    run_measure('reduce_link',False,True,False)
    run_measure('route',False,False,True)
    run_measure('route_reduce',False,True,True)
    run_measure('even_reduce',True,True,True)
    run_measure('even',True,False,True)
    run_measure('even_reduce2',True,True,True)
    run_measure('route_reduce2',False,True,True)
