"""Independent CPU reference for real packed weights plus graph replay checks on replacement inputs."""
import os,sys,json,time
import torch
import torch.nn.functional as F
from fast_moe import FastMoE,n,BF

def dequant4(group):
    w,s,b=group
    raw=n.npu_format_cast(w.view(torch.int8),2).cpu()
    sc=s.cpu().int().view(torch.float32).squeeze(1)
    return raw,sc,b.cpu()

def unpack(raw):
    return torch.stack(((raw<<4)>>4,raw>>4),-1).flatten(-2)

def dequant8(group):
    w,s=group
    return n.npu_format_cast(w,2).cpu(),s.cpu().float()

def cpu_dynamic(x):
    scale=x.abs().amax(1,keepdim=True)/127.
    return (x/scale.clamp_min(1e-20)).round().clamp(-127,127),scale

def cpu_mlp(x,w13,w2,expert=None):
    def mm(x,w):
        q,ts=cpu_dynamic(x)
        if expert is None:
            raw,sc=w
        else:
            packed,scale,bias=w
            raw=unpack(packed[expert])
            sc=scale[expert]
            expected=8.0*raw.sum(0,dtype=torch.float32)*sc
            torch.testing.assert_close(expected,bias[expert],rtol=1e-5,atol=1e-5)
        return (q@raw.float())*ts*sc
    gate,up=mm(x,w13).chunk(2,dim=-1)
    a=F.silu(gate.clamp(max=10.0))*up.clamp(min=-10.0,max=10.0)
    return mm(a,w2)

def cpu_reference(x,m):
    x=x.cpu().float()
    logits=x @ m.gate.cpu().float()
    scores=F.softplus(logits).sqrt()
    ids=torch.topk(scores+m.bias.cpu(),m.k,dim=1).indices
    p=scores.gather(1,ids)
    p=1.5*p/p.sum(1,keepdim=True)
    shared=cpu_mlp(x,dequant8(m.s13),dequant8(m.s2))
    expert=torch.zeros((*ids.shape,x.shape[1]))
    w13=dequant4(m.w13)
    w2=dequant4(m.w2)
    for e in ids.unique().tolist():
        t,k=torch.where(ids==e)
        expert[t,k]=cpu_mlp(x[t],w13,w2,e)
    return ids,p,shared,(expert*p.unsqueeze(-1)).sum(1)

def compare(z,ref):
    z=z.float().cpu()
    err=(z-ref).float()
    return dict(cosine=F.cosine_similarity(z.double().flatten(),ref.double().flatten(),dim=0).item(),
                relative_l2=(err.norm()/ref.norm()).item(),
                max_abs=err.abs().max().item(),
                max_rel_row=(err.norm(dim=1)/ref.norm(dim=1)).max().item(),
                finite=bool(z.isfinite().all()))

def graph_test(x,m):
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        static=x.clone()
        for _ in range(4):m(static)
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            out=m(static)
        results=[]
        for j in range(4):
            cur=x if j==0 else torch.randn_like(x)*(1+j*.7)
            eager=m(cur)
            static.copy_(cur)
            g.replay()
            res=compare(out,eager.cpu().float())
            res['distinct_experts']=int(m.route(cur)[1].cpu().unique().numel())
            res['input_index']=j
            results.append(res)
        stream.synchronize()
    torch.npu.current_stream().wait_stream(stream)
    return results

@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    torch.npu.set_device(1)
    torch.manual_seed(123)
    d='npu:1'
    cases=sys.argv[1:] or ['6:8:6:2304','5:8:3:1152']
    for case in cases:
        t,e,k,i=map(int,case.split(':'))
        x=torch.randn(t,5120,dtype=BF,device=d)
        m=FastMoE(e,k,intermediate=i,device=d,fused=True,fused_shared=True,overlap=True,fused_combine=True,tuned=os.getenv("LX_MOE_TUNED")=="1")
        ids,p,shared,routed=cpu_reference(x,m)
        pp,ii=m.route(x)
        pp,ii=pp.cpu(),ii.cpu()
        y=m(x)
        sh=m.shared(*n.npu_dynamic_quant(x))
        data={'case':case,'tuned':m.tuned_weights is not None,'ids_match':bool(torch.equal(ids,ii)),'max_prob_err':(p-pp).abs().max().item(),
              'shared':compare(sh,shared),'routed_by_subtraction':compare(y.float()-sh.float(),routed),
              'total':compare(y,shared+routed),'graph':graph_test(x,m)}
        print(json.dumps(data),flush=True)
        assert data['ids_match'] and data['max_prob_err']<1e-5
        assert data['total']['cosine']>.999 and data['routed_by_subtraction']['cosine']>.999
        assert all(r['max_abs']==0 for r in data['graph'])
if __name__=='__main__':main()
