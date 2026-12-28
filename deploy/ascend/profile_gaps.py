"""Read existing kernel_details.csv files, including the lead-in excluded by operators.windows."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from operators import read_csv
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


def read(source):
    if source.is_file():
        return {'single':analyze(read_csv(source)[0])}
    if (source/'raw').is_dir():
        source=source/'raw'
    paths=sorted(source.rglob('kernel_details.csv'))
    if len(paths)==1:
        return read(paths[0])
    require(len(paths)==8,'Expected one capture for one length, with rank 0 or eight ranks')
    result={}
    for i in range(8):
        rank='rank'+str(i)
        traces=[f for f in paths if (source/rank) in f.parents]
        require(len(traces)==1,'Need one trace per logical rank')
        result[rank]=analyze(read_csv(traces[0])[0])
    require(len({v['markers'] for v in result.values()})==1,'Marker count differs across ranks')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='one kernel_details.csv or operators/<length> directory')
    print(json.dumps(read(parser.parse_args().source),allow_nan=False,indent=2))
