"""复核七行混排前置检查，报告整段图回放事件，保留首次调用。"""
import csv
from math import ceil,isfinite
from pathlib import Path
from statistics import median,mean

HERE=Path(__file__).resolve().parent

def require(ok,reason):
    if not ok:raise ValueError(reason)


def records():
    with (HERE/'coverage.csv').open(encoding='utf-8') as f:
        (row,)=csv.DictReader(f)
    with (HERE/'windows.csv').open(encoding='utf-8') as f:
        return {k:int(v) for k,v in row.items()},list(csv.DictReader(f))


def audit(c,rows):
    require(c['copies']==8 and c['frames']==c['distinct']==64,'缺路或缺少长度变化')
    require(c['buffers']==8 and 0<c['bytes']<=16*2**20,'刷新预算')
    require(0<c['min_key']<c['max_key']<=133120,'长度越界')
    require(c['comparisons']==c['identical']==c['frames']*4 and
            c['shared_inputs']==c['shared_plans']==c['frames'],'规划器覆盖')
    require(c['elements']==c['frames']*7*(4*5120+4+3*5120),'出口元素数')
    require(c['stage_diffs']==c['output_diffs']==c['index_diffs']==0,'存在位差')
    require(c['captures']==1 and c['warm']==2 and
            c['warm']+c['replays']==c['frames'] and c['replays']==len(rows),'捕获次数')
    maxima=[]
    for i,row in enumerate(rows,c['warm']+1):
        a,b=(float(row[k]) for k in ('minimum_us','maximum_us'))
        require(int(row['frame'])==i and 0<a<=b and isfinite(b),'帧号或时间窗')
        maxima.append(b/1000)
    def stats(v):
        return [round(x,5) for x in (mean(v),median(v),sorted(v)[ceil(.95*len(v))-1])]
    return dict(comparisons=c['copies']*c['comparisons'],elements_per_worker=c['elements'],
                first_ms=round(maxima[0],5),all_ms=stats(maxima),after_first_ms=stats(maxima[1:]))


if __name__=='__main__':
    print(audit(*records()))
