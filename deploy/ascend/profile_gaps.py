"""Read existing kernel_details.csv files, including the lead-in excluded by operators.windows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from operators import read_csv, windows
import rank_trace
from stages910 import reduction_spans
from weights import require


def coverage(spans, left, right):
    """Union of sorted, possibly nested intervals. Include gaps at both ends."""
    cursor=left
    busy=gap=0.
    for a,b in spans:
        a,b=max(a,left),min(b,right)
        if b<=a or b<=cursor:
            continue
        gap=max(gap,a-cursor)
        busy+=b-max(a,cursor)
        cursor=b
    return busy,max(gap,right-cursor)


def spans(rows, left, right):
    require(right>left,'Non-increasing marker times')
    all_tasks,hccl,uva=[],[],[]
    for t,k,dt in rows:
        if t>=right:
            break
        if t+dt<=left or dt==0:
            continue
        task=(t,t+dt)
        all_tasks.append(task)
        if k.startswith('hcom_'):
            hccl.append(task)
        if 'engram_host_uva_gather' in k.lower():
            uva.append(task)
    busy,largest=coverage(all_tasks,left,right)
    return dict(window_ms=(right-left)/1000,visible_ms=busy/1000,
                uncovered_ms=max(0.,right-left-busy)/1000,max_gap_ms=largest/1000,
                hcom_ms=coverage(hccl,left,right)[0]/1000,
                uva_ms=coverage(uva,left,right)[0]/1000,uva_count=len(uva))


def analyze(rows):
    marks=[t for t,k,_ in rows if k=='prepare_dflash_inputs']
    require(len(marks)>=8,'Need at least eight prepare_dflash_inputs markers')
    intervals=[spans(rows,a,b) for a,b in zip(marks,marks[1:])]
    core=intervals[3:-3]
    result=dict(markers=len(marks),first3=intervals[:3],last3=intervals[-3:],
                interior_pairs=len(core),
                interior_mean={k:mean(x[k] for x in core) for k in core[0]},
                interior_p50_ms=median(x['window_ms'] for x in core),
                interior_max_gap_ms=max(x['max_gap_ms'] for x in core))
    if rows[0][0]<marks[0]:
        result['lead_in']=spans(rows,rows[0][0],marks[0])
    return result


def empty_ranges(rows):
    """Only holes in the union of ALL streams, flanked by visible tasks."""
    end=last=None
    for t,k,dt in rows:
        if dt<=0 or (end is not None and t+dt<=end):
            continue
        if end is not None and t>end:
            yield end,t,last,k
        end,last=t+dt,k


def edge_summary(rows):
    """Inspect local gaps before sums 80 and 87 without subtracting rank clocks."""
    cycles=windows(rows)
    rank_trace.intervals(cycles)  # verify continuity, gate order and all 88 sums
    holes=iter(empty_ranges(rows))
    gap=next(holes,None)
    samples={j:[] for j in rank_trace.groups()['other']}
    marks=[t for t,k,_ in rows if k=='prepare_dflash_inputs']
    for _,tasks in cycles:
        sums=reduction_spans(tasks)
        for j,series in samples.items():
            _,start,d=sums[j-1]
            left,right=start+d,sums[j][1]
            require(right>=left,'Overlapping boundary reductions')
            if left<marks[3] or right>marks[-4]:
                continue
            lost=[]
            while gap is not None and gap[0]<right:
                a,b,before,after=gap
                if b>left:
                    # Both ends are visible collectives, so a hole cannot cross one.
                    require(a>=left and b<=right,'Gap crosses a reduction')
                    lost.append(((b-a)/1000,before,after))
                gap=next(holes,None)
            series.append(((right-left)/1000,lost))
    result={}
    for j,series in samples.items():
        require(series,'No complete interior boundary intervals')
        missing=[]
        by_pair=defaultdict(list)
        for _,lost in series:
            missing.append(sum(dt for dt,_,_ in lost))
            for dt,a,b in lost:
                by_pair[a,b].append(dt)
        pairs=sorted(by_pair.items(),key=lambda item: -sum(item[1]))
        result[str(j)]=dict(
            count=len(series),window_ms=mean(dt for dt,_ in series),
            uncovered_ms=mean(missing),p50_uncovered_ms=median(missing),
            max_gap_ms=max((max(v) for _,v in pairs),default=0.),
            top_gaps=[dict(before=a,after=b,holes=len(v),ms_per_window=sum(v)/len(series),
                           max_ms=max(v)) for (a,b),v in pairs[:5]])
    return result


def read(source,edges=False):
    def summarize(path):
        rows=read_csv(path)[0]
        result=analyze(rows)
        if edges:
            result['before_reduce']=edge_summary(rows)
        return result
    if source.is_file():
        return {'single':summarize(source)}
    if (source/'raw').is_dir():
        source=source/'raw'
    paths=sorted(source.rglob('kernel_details.csv'))
    if len(paths)==1:
        return read(paths[0],edges)
    require(len(paths)==8,'Expected one capture for one length, with rank 0 or eight ranks')
    result={}
    for i in range(8):
        rank='rank'+str(i)
        traces=[f for f in paths if (source/rank) in f.parents]
        require(len(traces)==1,'Need one trace per logical rank')
        result[rank]=summarize(traces[0])
    require(len({v['markers'] for v in result.values()})==1,'Marker count differs across ranks')
    if edges:
        for j in ('80','87'):
            require(len({v['before_reduce'][j]['count'] for v in result.values()})==1,
                    'Boundary counts differ across ranks')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='one kernel_details.csv or operators/<length> directory')
    parser.add_argument('--edges',action='store_true',help='inspect the two stack boundaries in T6/K5')
    args=parser.parse_args()
    print(json.dumps(read(args.source,args.edges),allow_nan=False,indent=2))
