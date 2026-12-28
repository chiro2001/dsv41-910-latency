"""Break the saved draft-to-target interval into gather calls and local gaps."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from operators import read_csv, windows
from profile_gaps import coverage
from rank_trace import intervals, validate
from report import TAIL_EP, TAIL_DQ
from stages910 import reduction_spans
from weights import require


def chunks(rows, lo, hi):
    """Use rank-local times only. Labels record preceding lookups, not tensor identities."""
    cursor = lo
    slots = []
    uva = 0
    tasks = []
    for t, name, duration in rows:
        if t >= hi:
            break
        if t+duration <= lo or duration == 0:
            continue
        tasks.append((t,t+duration))
        if 'engram_host_uva_gather' in name.lower():
            uva += 1
        if name not in ('hcom_allGather', 'AivKernel'):
            continue
        require(cursor <= t and t+duration <= hi, 'Overlapping or truncated gather')
        visible = coverage(tasks, cursor, t)[0]
        slots.append((name,uva,t-cursor,max(0.,t-cursor-visible),duration))
        cursor = t+duration
    require(slots, 'No identified gather in interval 87')
    slots.append(('end',uva,hi-cursor,max(0.,hi-cursor-coverage(tasks,cursor,hi)[0]),0.))
    return slots


def samples(rows, expected):
    cycles = windows(rows)
    intervals(cycles)
    marks = [t for t,k,_ in rows if k=='prepare_dflash_inputs']
    values = []
    for _,tasks in cycles[1:]:
        sums = reduction_spans(tasks)
        _,t,d = sums[86]
        lo,hi = t+d,sums[87][1]
        values.append((chunks(rows,lo,hi),lo >= marks[3] and hi <= marks[-4]))
    require(math.isclose(mean(sum(x[2]+x[4] for x in slots) for slots,_ in values),
                         expected, abs_tol=.001), 'Interval 87 did not reconcile')
    return values


def report(data, trim):
    require(len(data) in (2,8) and len({len(x) for x in data})==1, 'Missing rank or step')
    seq = [[slots for slots,keep in rank if keep or not trim] for rank in data]
    require(len({tuple(ok for _,ok in rank) for rank in data})==1, 'Trim masks differ')
    if not seq[0]:
        return []
    signatures = {tuple((x[0],x[1]) for x in slots) for rank in seq for slots in rank}
    require(len(signatures)==1, 'Gather order differs across ranks or steps')
    signature, = signatures
    out = []
    for slot,(op,uva) in enumerate(signature):
        cols = [[step[slot][2:] for step in rank] for rank in seq]
        gap,hole,dur = map(list, zip(*(x for col in cols for x in col)))
        ticks = list(zip(*cols))
        # Slowest local gap can differ by rank at every step.
        last = [max(tick,key=lambda x:x[0]) for tick in ticks]
        min_call = [min(x[2] for x in tick) for tick in ticks]
        out.append(dict(op=op,uva=uva,n=len(ticks),
                        gap=mean(gap),hole=mean(hole),slow_gap=mean(v[0] for v in last),
                        slow_hole=mean(v[1] for v in last),slow_call=mean(v[2] for v in last),
                        call=mean(dur),p50=median(dur),peak=max(dur),min_call=mean(min_call)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    root = parser.parse_args().run
    for profile in (TAIL_EP, TAIL_DQ):
        for n in (128,2048):
            path = root/profile/'operators'/str(n)
            print(profile,n)
            csvs = [list((path/'raw'/f'rank{i}').rglob('kernel_details.csv')) for i in range(8)]
            if not all(csvs) or not all((path/k).is_file() for k in ('summary.json','ranks.json')):
                print('unavailable')
                continue
            require(all(len(p)==1 for p in csvs), 'Ambiguous rank CSV')
            meta = json.loads((path/'summary.json').read_text())
            require((meta['profile'],meta['length'],meta['rank'],meta['tokens'])==
                    (profile,n,0,96) and meta.get('rank_trace') is True, 'Unexpected rank capture')
            trace = json.loads((path/'ranks.json').read_text())
            validate(trace,8,meta['cycles'])
            data = [samples(read_csv(paths[0])[0],expected) for paths,expected in
                    zip(csvs,trace['intervals'][87]['mean_gap_us'])]
            require(all(len(v)==trace['cycles'] for v in data),'CSV cycle count mismatch')
            for trim in (False,True):
                lines = report(data,trim)
                print('interior' if trim else 'full','windows per rank',lines[0]['n'] if lines else 0)
                for i,r in enumerate(lines):
                    print(i,r['op'],'uva',r['uva'],*[f'{k}={r[k]/1000:.4f}' for k in
                          ('gap','hole','slow_gap','slow_hole','call','p50','peak','min_call','slow_call')])


if __name__=='__main__':
    main()
