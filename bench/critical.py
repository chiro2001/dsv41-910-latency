"""Disjoint wall segments for the finalA worker, from one layer-0 SMLA to the next."""
from collections import defaultdict
from pathlib import Path
import argparse, json, statistics
from kerneltime import cycles


def timeline(dt,rows):
    def ids(k):
        return [i for i,(_,n,_) in enumerate(rows) if n==k]
    def start(i):
        return rows[i][0]-rows[0][0]
    def end(i):
        return start(i)+rows[i][2]
    att=ids('SparseFlashMlaVllm')
    queries=ids('balanced_qmm')
    heads=ids('HcPre')
    tails=ids('HcPost')
    assert len(att)==len(queries)==43 and len(heads)==len(tails)==4
    assert heads[-1]<queries[-1]
    f=defaultdict(float)
    def put(stage,t0,t1):
        assert t1>=t0,(stage,t0,t1)
        f[stage]+=t1-t0
    # The target L0 HC and Wq are at the end of a cycle with SMLA as anchor.
    put('hc',start(heads[-1]),start(queries[-1]-1))
    put('qkv_index',start(queries[-1]-1),dt)
    for i in range(40):
        lo,hi=att[i:i+2]
        if i:
            q=queries[i-1]
            assert att[i-1]<q<lo and rows[q-1][1]=='DynamicQuantV2'
            put('qkv_index',start(q-1),start(lo))
        r=[x for x in ids('hcom_allReduce') if lo<x<hi]
        a,b=r[:2]
        h=next(x for x in ids('lxr_mhc910_fast') if a<x<b)
        up,down=[j for j in range(h,b) if 'lx_stream_gemm' in rows[j][1]]
        assert rows[lo+1][1]=='InplacePartialRotaryMul'
        put('smla',start(lo),start(lo+1))
        put('output',start(lo+1),start(a))
        put('collectives',start(a),end(a))
        put('hc',end(a),start(h+1))
        put('route_and_pack',start(h+1),start(up))
        put('gmm',start(up),end(up))
        put('gmm',start(down),end(down))
        put('merge_combine',end(up),start(down))
        put('merge_combine',end(down),start(b))
        put('collectives',start(b),end(b))
        if i==39:
            stage=ids('prepare_dflash_inputs')[0]
            put('verify_lmhead',end(b),start(stage))
            put('draft_and_handoff',start(stage),start(heads[-1]))
        elif i in (0,13):
            j=0 if i==0 else 1
            z=tails[j]
            put('hc',end(b),end(z))
            put('engram',end(z),start(heads[j]))
            put('hc',start(heads[j]),start(queries[i]-1))
        else:
            put('hc',end(b),start(queries[i]-1))
    assert abs(sum(f.values())-dt)<.001
    return dict(**f,total=dt)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('-o',type=Path)
    a=p.parse_args()
    times=[timeline(*cycle) for cycle in cycles(a.csv,'SparseFlashMlaVllm')]
    avg={k:statistics.mean(d[k] for d in times)/1000 for k in times[0]}
    print(len(times),'profiled cycles')
    for k,x in avg.items():print(f'{k:22} {x:6.3f} ms {x/avg["total"]:6.2%}')
    if a.o:a.o.write_text(json.dumps({'mean_ms':avg,'cycles_us':times},indent=2)+'\n')
