"""Cost of TP8 local compute only. Count overlapping shared stream once."""
import json,csv
from collections import Counter
from pathlib import Path
from statistics import mean,median
import numpy as np
d=Path(__file__).resolve().parent
runs=list(map(json.loads,open(d/'rank_probe.jsonl')))
assert len(runs)==6
data={}
for r in runs:
    x=r['ms']
    assert len(x)==96 and r['avg']==mean(x)
    data[r['policy'],r['mode']]=np.array(x)
    print(r['policy'],r['mode'],'mean,median,p95',*[round(z,4) for z in (mean(x),median(x),sorted(x)[91])])
for m in ('direct@320x512','jpace@320x512'):
    for a,b in (('dynamic4','trace4'),('trace4','trace40')):
        delta=data[b,m]-data[a,m]
        print(a,'to',b,m,'ms',round(delta.mean(),4),'paired SE',round(delta.std(ddof=1)/len(delta)**.5,4))
f=np.load(d/'routes.npz')
for tag in ('target128','draft128'):
    a=f[tag][:96]
    counts=1+(np.diff(np.sort(a,axis=-1),axis=-1)!=0).sum(-1)
    print(tag,'distinct',round(counts.mean(),4),'W4 GB',round(counts.sum(1).mean()*5120*320*1.5/1e9,4))
rows=[(r['Name'],float(r['Start Time(us)']),float(r['Duration(us)'])) for r in csv.DictReader(open(d/'rankkernels.csv'))]
layers=[i for i,(k,t,dt) in enumerate(rows) if k=='lx_roll']
assert len(layers)==43*7
anchors=[i-layers[0] for i in layers[::43]]
cycles=[]
for h,(x,y) in enumerate(zip(anchors,anchors[1:])):
    cc=Counter()
    cc['prep']=rows[layers[h*43]][1]-rows[x][1]
    for j in range(43):
        i=layers[h*43+j]
        end=layers[h*43+j+1] if j<42 else y
        def find(q,start=i):
            return next(k for k in range(start,end) if q in rows[k][0])
        att=find('SparseFlashMlaVllm')
        wo=find('InplacePartialRotaryMul',att)
        hc=find('lxr_ffn_gate',wo)
        disp=find('lx_split_dispatch',hc)
        up=find('lx_stream_gemmILj5120',disp)
        act=find('lx_sparse_merge',up)
        down=find('lx_stream_gemmILj320',act)
        restore=find('lx_sparse_merge',down)
        stop=find('aclnnAdd_Add',restore)+1 if j==39 else end
        ts=[rows[k][1] for k in [i,att,wo,hc,disp,up,act,down,restore,stop,end]]
        for label,start,finish in zip('front smla wo mhc_topk dispatch up act down restore draftprep'.split(),ts,ts[1:]):
            cc[label]+=finish-start
        for k,label in ((up,'up_raw'),(act,'act_raw'),(down,'down_raw')):
            cc[label]+=rows[k][2]
    cc['total']=rows[y][1]-rows[x][1]
    assert abs(sum(v for k,v in cc.items() if k!='total' and not k.endswith('_raw'))-cc['total'])<.01
    cycles.append(cc)
print('us per replay',len(cycles),'complete cycles')
print({k:round(mean(r[k] for r in cycles),3) for k in cycles[0]})
