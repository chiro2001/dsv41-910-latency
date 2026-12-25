import argparse,json,statistics,time
from fast_moe import *
from fast_moe import _gmm

def timing(fn,warm=10,n_sample=21,reps=15,unroll=4):
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(warm): out=fn()
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            for _ in range(unroll): y=fn()
        for _ in range(warm): g.replay()
        stream.synchronize()
        timers=[(torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)) for _ in range(n_sample)]
        for a,b in timers:
            a.record()
            for _ in range(reps): g.replay()
            b.record()
        stream.synchronize()
        times=[round(a.elapsed_time(b)*1e3/reps/unroll,3) for a,b in timers]
        result={'median_us':statistics.median(times),'p90_us':sorted(times)[int(.9*n_sample)],'min_us':min(times),'all_us':times}
    torch.npu.current_stream().wait_stream(stream)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',type=int,default=1)
    ap.add_argument('--experts',type=int,nargs='+',default=[8,16,32])
    ap.add_argument('--cases',nargs='+',default=['6:6:2304','5:3:2304','6:6:1152','5:3:1152'])
    ap.add_argument('--n',type=int,default=21)
    ap.add_argument('--reps',type=int,default=15)
    ap.add_argument('--unroll',type=int,default=4)
    ap.add_argument('--split',action='store_true')
    ap.add_argument('--modes',nargs='+',default=['00','10','11'])
    ap.add_argument('--seed',type=int,default=123)
    ap.add_argument('--json',default='bench.jsonl')
    args=ap.parse_args()
    d='npu:'+str(args.device)
    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    with torch.inference_mode(),open(args.json,'w') as fp:
        for e in args.experts:
            for case in args.cases:
                t,k,i=map(int,case.split(':'))
                x=torch.randn(t,5120,dtype=BF,device=d)
                m=FastMoE(e,k,intermediate=i,device=d,seed=args.seed)
                info={'T':t,'topk':k,'I':i,'E':e,'seed':args.seed,'n':args.n,'reps':args.reps,'unroll':args.unroll}
                p,ids=m.route(x)
                q,scale=n.npu_dynamic_quant(x)
                v,idx,grp,xs=m.dispatch(q,scale,ids)
                info.update(expert_counts=grp.tolist(),tokens=ids.tolist())
                print({k:v for k,v in info.items() if k!='tokens'})
                def run(name,fn):
                    result=timing(fn,n_sample=args.n,reps=args.reps,unroll=args.unroll)
                    print(f"{name:>18s}   {result['median_us']:>9.3f} us   p90 {result['p90_us']:>9.3f}")
                    print(json.dumps(dict(info,name=name,**result)),file=fp,flush=True)
                y=m(x).float()
                for mode in args.modes:
                    m.fused,m.fused_shared=bool(int(mode[0])),bool(int(mode[1]))
                    if any((m.fused,m.fused_shared)):load_custom()
                    out=m(x).float()
                    info['cosine_vs_base']=torch.nn.functional.cosine_similarity(out.flatten(),y.flatten(),dim=0).item()
                    info['rel_l2_vs_base']=((out-y).norm()/y.norm()).item()
                    run('full'+mode,lambda:m(x))
                    if args.split:
                        run('up'+mode,lambda:m.up(v.clone(),xs,grp))
                        run('shared'+mode,lambda:m.shared(q,scale))
                if args.split:
                    a,ts=m.up(v,xs,grp)
                    down=_gmm(a.clone(),ts,grp,m.w2)
                    run('route',lambda:m.route(x))
                    run('dynamic_quant',lambda:n.npu_dynamic_quant(x))
                    run('dispatch',lambda:m.dispatch(q,scale,ids))
                    run('down',lambda:_gmm(a.clone(),ts,grp,m.w2))
                    run('unpermute',lambda:n.npu_moe_token_unpermute(down,idx,probs=p.bfloat16()))
                del m
if __name__=='__main__': main()
