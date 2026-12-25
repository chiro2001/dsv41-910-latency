"""Time only complete replays, with non-overlapping stage boundaries."""
import csv,sys,statistics as st
from collections import Counter
from pathlib import Path
def report(name):
    rows=[(r['Name'],float(r['Start Time(us)']),float(r['Duration(us)'])) for r in csv.DictReader(open(name))]
    meta=[i for i,(k,t,l) in enumerate(rows) if k=='SparseFlashMlaMetadataVllm']
    if meta:
        assert len(meta)%4==0 and len(meta)>=12
        anchors=[i-2 for i in meta[::4]]
    else:
        anchors=[i-7 for i,(k,*_) in enumerate(rows) if k=='lx_roll'][::2]
        assert anchors[0]==0 and len(anchors)==7
    chunks=[]
    for i,j in zip(anchors,anchors[1:]):
        data=rows[i:j]
        layers=[k for k,(op,*_) in enumerate(data) if op in ('lx_roll','lx_join')]
        assert len(layers)==43
        counts=Counter()
        counts['prep']=data[layers[0]][1]-data[0][1]
        for a,b in zip(layers,layers[1:]+[len(data)]):
            def find(substr,start=a):return next(u for u in range(start,b) if substr in data[u][0])
            att=find('SparseFlashMlaVllm')
            rot=find('InplacePartialRotaryMul',att)
            hc=find('lxr_mhc910_fast' if meta else 'lxr_ffn_gate')
            pre=find('aclnnMoeGating',hc)
            moe=find('lx_split_dispatch',pre) if not meta else pre+1
            last=data[b][1] if b<len(data) else rows[j][1]
            if meta:
                gate=find('aclnnMm_',hc)
                end=max(t+d for k,t,d in data[a:b] if 'lx_sparse_merge' in k or 'QuantMatmulWeightNz' in k)
                points=[data[u][1] for u in [a,att,rot,hc,gate,moe]]+[end,last]
                labels=['front','smla','wo','mhc','route','experts','other']
            else:
                end=data[find('lx_combine',moe)+1][1] if any(k.startswith('lx_combine6') for k,*_ in data[moe:b]) else last
                points=[data[u][1] for u in [a,att,rot,hc,moe]]+[end,last]
                labels=['front_join','smla','wo','gate_mhc_topk','experts','other']
            for key,t,d in zip(labels,points,points[1:]):
                counts[key]+=d-t
        counts['total']=rows[j][1]-rows[i][1]
        assert abs(sum(counts.values())-2*counts['total'])<.001
        counts['tasks']=len(data)
        counts['wo_a_raw']=sum(l for k,_,l in data if 'TransposeBatchMatMul' in k or 'lx_wo8' in k)
        counts['moe_up_raw']=sum(l for k,_,l in data if 'lx_stream_gemmILj5120' in k)
        counts['moe_down_raw']=sum(l for k,_,l in data if 'lx_stream_gemmIL' in k and 'ILj5120' not in k)
        chunks.append(counts)
    print(name,len(chunks),'cycles, us', {k:round(st.mean(c[k] for c in chunks),2) for k in chunks[0]})
if __name__=='__main__':
    for name in sys.argv[1:]:report(name)
