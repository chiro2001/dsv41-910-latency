"""Reproducible E/T sweep. Capture repeated copies of one full layer without reusing modified activations."""
import argparse
import json
import time
import torch
import torch.nn.functional as F
from fast_moe import FastMoE,_shared_stream,BF,n,prepare_tuned
from bench import timing


def compare(obs,ref):
    u,v=obs.cpu().double().flatten(),ref.cpu().double().flatten()
    return dict(cosine=F.cosine_similarity(u,v,dim=0).item(),relative_l2=((u-v).norm()/v.norm()).item(),
                max_abs=(u-v).abs().max().item())


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--experts',nargs='+',type=int,default=[8,16,32])
    ap.add_argument('--cases',nargs='+',default=['6:6:2304','5:3:2304','6:6:1152','5:3:1152'])
    ap.add_argument('--n',type=int,default=21)
    ap.add_argument('--reps',type=int,default=4)
    ap.add_argument('--unroll',type=int,default=16)
    ap.add_argument('--device',type=int,default=1)
    ap.add_argument('--modes',nargs='+',default=['plain','fused','overlap'])
    ap.add_argument('--seed',type=int,default=123)
    ap.add_argument('--output',default='measure.jsonl')
    args=ap.parse_args()
    d='npu:'+str(args.device)
    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    stream=_shared_stream(d)
    with open(args.output,'w') as fp:
        for e in args.experts:
            for case in args.cases:
                t,k,i=map(int,case.split(':'))
                m=FastMoE(e,k,intermediate=i,device=d,seed=args.seed,fused=True,fused_shared=True)
                x=torch.randn(t,5120,dtype=BF,device=d)
                p,ids=m.route(x)
                counts=torch.bincount(ids.cpu().flatten().long(),minlength=e)
                active=int((counts>0).sum())
                info=dict(T=t,topk=k,E=e,I=i,seed=args.seed,n=args.n,reps=args.reps,unroll=args.unroll,
                    counts=counts.tolist(),ids=ids.tolist(),active=active,
                    nominal_weight_bytes=3*5120*i*(active/2+1),
                    device=args.device,peak_allocated=torch.npu.max_memory_allocated())
                m.fused=m.fused_shared=False
                ref=m(x)
                wt=prepare_tuned(m.w13,m.w2) if 'tuned' in args.modes else None
                for mode in args.modes:
                    m.tuned_weights=wt if mode=='tuned' else None
                    m.fused=m.fused_shared=mode!='plain'
                    m.stream=stream if mode in ('overlap','tuned') else None
                    m.fused_combine=mode in ('overlap','tuned')
                    y=m(x)
                    check=compare(y,ref)
                    assert check['cosine']>.999
                    result=timing(lambda:m(x),warm=5,n_sample=args.n,reps=args.reps,unroll=args.unroll)
                    print(json.dumps(dict(info,mode=mode,**check,**result)),file=fp,flush=True)
                    print(f'E={e:<3} T={t} k={k} I={i} active={active:<3} {mode:>10} median={result["median_us"]:7.2f} p90={result["p90_us"]:7.2f} cos={check["cosine"]:.6f}')
                del m

if __name__=='__main__':main()
