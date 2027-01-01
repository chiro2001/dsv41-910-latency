"""检查经归一化的标量窗口，将早、中、晚模板缩放至各块的实测工时。"""
from .schedule import ROOT,L,N,MODES,Frame,Span,need,ordered,duration,estimate,net
from collections import defaultdict
from math import isfinite
import csv,sys

HEADER=('run input mode direction pairs windows serial_s ideal_saved_s contention_saved_s '
        'break_even_us').split()
RUNS=tuple((n,k)for n in MODES for k in (131072,524288))


def read(name):
    with (ROOT/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fit(run,length,windows,costs):
    need((run,length)in RUNS,'无此样本')
    n=length//N
    anchors=(3,n//2,n-2)
    need(len(windows)==3*L and len(costs)==n-2,'缺层或缺块')
    templates={}
    for j,anchor in enumerate(anchors):
        layers=[]
        for i,v in enumerate(windows[j*L:(j+1)*L]):
            need((int(v['chunk']),int(v['layer']))==(anchor,i),'模板或层顺序错误')
            s=Span(*(float(v[k])for k in Span._fields))
            cut=float(v['cut_us'])
            need(all(isfinite(x) and x>=0 for x in (*s,cut)) and min(s.a,s.f)>0 and
                 bool(cut)==(i==L-1),'非法时间或切点')
            if run==3093:
                ordered(0,s.sparse_start,s.sparse_start+s.sparse,s.local,s.a)
                need(s.sparse>0 and sum(s[6:])==0,'注意力窗口')
            else:
                ordered(0,s.send_start,s.send_start+s.send,s.back_start,
                        s.back_start+s.back,s.f-s.tp,s.f)
                need(sum(s[3:6])==0 and min(s.send,s.back,s.tp)>0,'通信窗口')
            layers.append(s)
        templates[anchor]=Frame(tuple(layers),cut)
    frames=[]
    for k,v in enumerate(costs,1):
        key=int(v['template'])
        value=float(v['calibrated_us'])
        need(key==min(anchors,key=lambda j:abs(k-j)) and int(v['chunk'])==k and
             isfinite(value) and value>0,'块号、模板选择或总时长错误')
        template=templates[key]
        f=value/duration(template)
        frames.append(Frame(tuple(Span(*(x*f for x in s))for s in template.layers),template.cut*f))
        need(abs(duration(frames[-1])-value)<1e-5,'校准丢失时间')
    return tuple(frames)


def select(rows):
    groups=defaultdict(list)
    for r in rows:groups[int(r['run']),int(r['length'])].append(r)
    need(set(groups)==set(RUNS),'缺少或增加校准档位')
    return groups


def frames_for(run,length):
    return fit(run,length,*(select(read(f))[run,length]for f in ('windows.csv','costs.csv')))


def summary(slow=1.5,overhead=50,pair_us=0):
    for n,length in RUNS:
        frames=frames_for(n,length)
        pairs=len(frames)//2
        for mode in MODES[n]:
            if mode in ('serial','free'):continue
            for direct in ([False] if mode=='one' else [False,True]):
                e=estimate(frames,mode,forward_only=direct)
                simulated=net(e,slow,overhead,pair_us,pairs)
                balance=net(e,slow,0,pair_us,pairs)/e.windows
                yield (n,length,mode,'forward' if direct or mode=='one' else 'both',pairs,e.windows,
                       *(round(x/1e6,6)for x in (e.base,e.saved,simulated)),round(balance,4))


if __name__=='__main__':
    rows=list(summary())
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(rows)
