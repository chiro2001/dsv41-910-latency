"""以单请求实测校准的双块调度模型。工时单位为微秒。"""
from collections import namedtuple
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parent
N, L = 2048, 20
SOURCES = (2, 8, 14)
CONSUMERS = tuple(i for i in range(3,L) if i not in SOURCES)
MODES = {3093: ('serial','free','one','sparse','local'),
         3100: ('serial','free','send','return','exchange','plus_tp','front')}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def ordered(*points):
    need(all(isfinite(t) and t>=0 for t in points) and list(points)==sorted(points), '层内时序或非有限值')


# 单位均为微秒。a 为 FFN 入口之前，f 包括本层的最终 mHC post。
Span = namedtuple('Span', 'gap a f local sparse_start sparse send_start send back_start back tp')
Frame = namedtuple('Frame','layers cut')
Estimate = namedtuple('Estimate','base saved windows')


def duration(frame):
    return sum(s.gap+s.a+s.f for s in frame.layers)+frame.cut


def relaxed(a,b):
    """撤去资源、通信与提交约束，仍保留同层完整注意力和切点顺序。"""
    x = y = 0.
    for l,r in zip(a.layers,b.layers,strict=True):
        x += l.gap+l.a
        y = max(y+r.gap,x)+r.a+r.f
        x += l.f
    return max(x+a.cut,y)+b.cut


def parts(row,mode):
    """拆为前段/局部/后段与 FFN 前段/可交叠段/余段。通信合计只作可任意切分的上界。"""
    pre,p,lead,f = 0.,row.a,0.,row.f
    if mode in ('sparse','one'):
        pre,p = row.sparse_start,row.sparse
    elif mode=='local':
        p = row.local
    elif mode=='send':
        lead,f = row.send_start,row.send
    elif mode=='return':
        lead,f = row.back_start,row.back
    elif mode in ('exchange','plus_tp'):
        f = row.send+row.back+(row.tp if mode=='plus_tp' else 0)
    ordered(0,pre,pre+p,row.a)
    ordered(0,lead,lead+f,row.f)
    return row.gap+pre,p,row.a-pre-p,lead,f,row.f-lead-f


@dataclass(frozen=True)
class Lock:
    """一个串行段或两个不同块同时起跑、都完成再释放的分叉。"""
    left: tuple
    right: tuple | None = None

    def overlap(self):
        return min(self.left[3],self.right[3]) if self.right else 0.


def schedule(a,b,mode,pick=9,forward_only=False):
    """按提交顺序显式构造带锁 DAG。每项为 (帧、层、阶段、持续时间)。"""
    need(mode in ('one','sparse','local','send','return','exchange','plus_tp','front') and
         pick in CONSUMERS and len(a.layers)==len(b.layers)==L, '模式或目标不合法')
    tasks = {(t,i):[(t,i,j,cost) for j,cost in enumerate(parts(row,mode))]
             for t,frame in enumerate((a,b)) for i,row in enumerate(frame.layers)}
    stages = []
    def chain(key,start=0,end=6):
        stages.extend(Lock(task) for task in tasks[key][start:end])
    if mode=='one':
        # A 停在第 pick 层 FFN 前，B 走到该层 SMLA 前，合流后先完成 A，再恢复 B。
        for t in (0,1):
            for i in range(pick):
                chain((t,i))
            chain((t,pick),0,4 if t==0 else 1)
        stages.append(Lock(tasks[0,pick][4],tasks[1,pick][1]))
        for t in (0,1):
            chain((t,pick),5 if t==0 else 2)
            for i in range(pick+1,L):
                chain((t,i))
            stages.append(Lock((t,L,0,(a,b)[t].cut)))
    else:
        calls = [(t,i) for i in range(L) for t in (0,1)]
        chain(calls[0],0,3)
        for prev,cur in zip(calls,calls[1:]):
            if cur[1] in CONSUMERS and (not forward_only or cur[0]==1):
                chain(cur,0,1)
                chain(prev,3,4)
                stages.append(Lock(tasks[prev][4],tasks[cur][1]))
                chain(prev,5)
                chain(cur,2,3)
            else:
                chain(prev,3)
                chain(cur,0,3)
        chain(calls[-1],3)
        stages.extend(Lock((t,L,0,frame.cut)) for t,frame in enumerate((a,b)))
    return stages


def validate(stages, shared_slots=2):
    """核验帧内完整顺序、先 A 后 B 的同层 KV 与唯一允许的 F∥P 分叉。"""
    need(shared_slots in (1,2), '共享索引槽数非法')
    cursors = [0,0]
    owners = [None]*shared_slots
    for node in stages:
        tasks = (node.left,node.right) if node.right else (node.left,)
        if node.right:
            t,i,j,_ = node.left
            u,k,m,_ = node.right
            need(t!=u and (j,m)==(4,1) and k in CONSUMERS and k==i+t, '通信锁或层次不合法')
        for t,i,j,v in tasks:
            need(t in (0,1) and 0<=i<=L and 0<=j<(6 if i<L else 1) and
                 isfinite(v) and v>=0 and cursors[t]==i*6+j, '步骤缺失、倒序或重复')
            if t==1 and j==0:
                need(cursors[0]>=i*6+(3 if i<L else 1), '前块 KV 写读或切点尚未结束')
            if j==1 and i in SOURCES:
                owners[t%shared_slots] = (t,i)
            if j==1 and i in CONSUMERS:
                src = max(s for s in SOURCES if s<i)
                need(owners[t%shared_slots]==(t,src), '共享索引已被其他块或层覆盖')
            cursors[t]+=1
    need(cursors==[6*L+1]*2, '未完整交付两块')


def estimate(frames,mode,pick=9,forward_only=False):
    need(len(frames)>0 and len(frames)%2==0, '不能包含末块或孤块')
    base = sum(map(duration,frames))
    savings = 0.
    windows = 0
    for a,b in zip(frames[::2],frames[1::2],strict=True):
        if mode=='serial':
            continue
        if mode=='free':
            savings += duration(a)+duration(b)-relaxed(a,b)
            continue
        stages = schedule(a,b,mode,pick,forward_only)
        validate(stages)
        work = sum(s.left[3]+(s.right[3] if s.right else 0) for s in stages)
        need(abs(work-duration(a)-duration(b))<1e-5, '出现重复计时或遗漏')
        areas = [s.overlap() for s in stages if s.right]
        need(len(areas)==(1 if mode=='one' else (1 if forward_only else 2)*len(CONSUMERS)) and min(areas)>0, '缺少候选窗口')
        windows += len(areas)
        savings += sum(areas)
    need(-1e-5<=savings<=base/2+1e-5, '两流上限异常')
    return Estimate(base,savings,windows)


def net(e,slow=1.,overhead=0.,pair_us=0.,pairs=1):
    """两条支路并行时均变慢 slow 倍。短支完成后长支余段恢复原速。"""
    need(all(isfinite(x) and x>=0 for x in (slow,overhead,pair_us)) and slow>=1 and
         type(pairs) is int and pairs>0, '资源参数非法')
    return (2-slow)*e.saved-e.windows*overhead-pair_us*pairs


def memory(heads=8,hc=4):
    need(type(heads) is int and heads>0 and type(hc) is int and hc>0,'几何参数')
    m = 1<<20
    x = N*5120*2
    residual = hc*x
    coef = N*(hc*hc+2*hc)*4
    selection = N*(512+2048+2)*4
    query = N*heads*512*2
    return dict(residual=residual/m,coef=coef/m,hidden=x/m,selection=selection/m,
                query=query/m,explicit=(residual+coef+x+selection+2*query)/m)
