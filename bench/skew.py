"""Pair per-layer target routing, local GMM and TP all-reduce event times.

Pair ranks by successive Q and FFN collectives, never by host wall offsets.
"""
from pathlib import Path
from statistics import median,mean
from collections import Counter
import argparse
import math
from kerneltime import cycles


def rows(path):
    for cycle,(_,events) in enumerate(cycles(path,'SparseFlashMlaVllm')):
        start=[i for i,x in enumerate(events) if x[1]=='SparseFlashMlaVllm']
        assert len(start)==43
        for layer,i in enumerate(start[:40]):
            j=start[layer+1]
            ev=events[i:j]
            mm=next(t for t,k,d in ev if k=='Mm')
            (a,ao),(b,bo)=[(t,d) for t,k,d in ev if k=='hcom_allReduce'][:2]
            (u,du),(v,dv)=[(t,d) for t,k,d in ev if k in ('lx_sparse_gemm','lx_stream_gemm','GroupedMatmulSwigluQuantWeightNzV2','GroupedMatmulWeightNz')][:2]
            dd=[(t,d) for t,k,d in ev if k in ('QuantMatmulWeightNz','balanced_qmm') and mm<=t<b]
            if len(dd)!=2:continue
            (s,us),(q,dq)=dd
            yield (cycle,layer),dict(ar_att=ao,head=u-mm,up=du,down=dv,tail=b-(v+dv),ffn=b-mm,
                              ar=bo,shared_gate=us,shared_down=dq,start_d=q-u,skip=(b-mm+bo))


def show(path,paired=True,details=False):
    p=Path(path)
    ranks=[dict(rows(p))]
    if paired:ranks.append(dict(rows(p.with_name(p.name.replace('.kernels.','.rank1.')))))
    for i,r in enumerate(ranks):
        print('rank',i,'n',len(r))
        if not r:continue
        fields=next(iter(r.values())).keys()
        for key in fields:
            xs=sorted(a[key] for a in r.values())
            print('%11s mean %6.2f p05 %6.2f p50 %6.2f p95 %6.2f'%(key,mean(xs),xs[math.floor(.05*len(xs))],median(xs),xs[math.ceil(.95*len(xs))-1]))
        fast=[a for a in r.values() if a['start_d']<0]
        for group in (fast,[a for a in r.values() if a['start_d']>=0]):
            if group:print(len(group),' '.join('%s %.1f'%(k,mean(a[k] for a in group)) for k in ('start_d','shared_down','up','down','ffn','ar')))
    if paired:
        a,b=ranks
        delta=[a[k]['ffn']-b[k]['ffn'] for k in a if k in b]
        print("delta >25",sum(x>25 for x in delta),"<-25",sum(x<-25 for x in delta),"abs mean",round(mean(map(abs,delta)),1))
        if details:
            for k,r in a.items():
                if k[0]==3:print(k,*[round(r[s]) for s in ('ffn','ar','up')],*[round(b[k][s]) for s in ('ffn','ar','up')])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kernel_csv')
    p.add_argument('--solo',action='store_true')
    p.add_argument('--details',action='store_true')
    args=p.parse_args()
    show(args.kernel_csv,not args.solo,args.details)
