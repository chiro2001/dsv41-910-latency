"""Align complete T6/K5 collective intervals without cross-device clock subtraction."""
from collections import Counter
from math import isclose, isfinite
from statistics import mean

from weights import require
from stages910 import reduction_spans


def groups():
    # windows() starts at target layer 0 attention. Indices 80 and 87 are
    # the two embedding reductions between the target and draft stacks.
    return dict(target_att=list(range(0,80,2)), target_ffn=list(range(1,80,2)),
                draft_att=[81,83,85], draft_ffn=[82,84,86], other=[80,87])


def intervals(cycles):
    """Local start to end intervals between successive hidden-state sum completions."""
    require(len(cycles)>=6,'Need at least six complete cycles on every rank')
    previous = None
    result = []
    expected = groups()
    for dt, rows in cycles:
        reductions = [(t,d) for _,t,d in reduction_spans(rows)]
        gates = [t for t,k,d in rows if k.startswith('MoeGating')]
        require(len(reductions)==88 and len(gates)==43, 'Expected 88 reductions and 43 MoE routing calls')
        require(all(reductions[i-1][0] < t < reductions[i][0] for t,i in
                    zip(gates,expected['target_ffn']+expected['draft_ffn'])),
                'Cannot identify the two reductions in each MoE layer')
        require(all(isfinite(t) and isfinite(d) and d>0 for t,d in reductions),
                'Invalid reduction time')
        if previous is not None:
            due,last=previous
            require(abs(rows[0][0]-due)<.01,'Incomplete or discontinuous T6/K5 rank trace')
            origin=last
            work=[]
            reduce=[]
            for t,d in reductions:
                require(t>=last, 'Overlapping reduction intervals are unsupported')
                work.append(t-last)
                reduce.append(d)
                last=t+d
            require(isclose(sum(work)+sum(reduce),last-origin,abs_tol=.001),
                    'Unaccounted time between reductions')
            result.append((work,reduce))
        t,d=reductions[-1]
        previous=rows[0][0]+dt,t+d
    return result


def summarize(traces):
    """Subtract the same waiting time only once.

    At each collective j take the largest *local* gap after j-1 completes.
    A late previous completion changes the next gap, so this is a skew
    indicator, never an exact transport or clock-aligned wait measurement.
    """
    require(len(traces) in (2,8),'Expected two or eight physical ranks')
    per_rank=[intervals(trace) for trace in traces]
    n=len(per_rank[0])
    require(all(len(t)==n for t in per_rank),'Rank cycle counts disagree')
    parts=groups()
    totals={'all':list(range(88)),**parts}
    sections={}
    for name,cols in totals.items():
        ranks,critical,communication=[],[],[]
        winners=Counter()
        for tick in range(n):
            for j in cols:
                gaps=[r[tick][0][j] for r in per_rank]
                ranks.append(mean(gaps))
                critical.append(max(gaps))
                communication.append(mean(r[tick][1][j] for r in per_rank))
                winners[gaps.index(max(gaps))]+=1
        work=sum(ranks)/(n*1000)
        slow=sum(critical)/(n*1000)
        comm=sum(communication)/(n*1000)
        sections[name]=dict(boundaries=len(cols),mean_gap_ms=work,max_gap_sum_ms=slow,
                            spread_ms=slow-work,mean_reduce_ms=comm,
                            residual_ms=work+comm-slow,cycle_ms=work+comm,
                            longest_gap_counts=[winners[i] for i in range(len(traces))])
    matrix=[]
    for j in range(88):
        gap=[[row[0][j] for row in series] for series in per_rank]
        dur=[[row[1][j] for row in series] for series in per_rank]
        matrix.append(dict(index=j,mean_gap_us=list(map(mean,gap)),mean_reduce_us=list(map(mean,dur)),
                           max_gap_us=mean(max(v) for v in zip(*gap))))
    return dict(world=len(traces),cycles=n,sections=sections,intervals=matrix)


def validate(item,world,cycles):
    require(item.get('world')==world and item.get('cycles')==cycles-1 and cycles>=6,
            'Wrong synchronized rank trace size')
    sections=item['sections']
    require(set(sections)=={'all',*groups()},'Unknown rank sections')
    matrix=item['intervals']
    require(len(matrix)==88 and all(row['index']==j for j,row in enumerate(matrix)),
            'Missing or out of order reductions')
    for row in matrix:
        require(all(len(row[k])==world and all(isfinite(x) and x>=0 for x in row[k])
                    for k in ('mean_gap_us','mean_reduce_us')) and
                isfinite(row['max_gap_us']) and row['max_gap_us']>=max(row['mean_gap_us'])-1e-6,
                'Invalid rank interval durations')
    for k,ids in {'all':list(range(88)),**groups()}.items():
        fields=sections[k]
        counts=fields['longest_gap_counts']
        require(fields['boundaries']==len(ids) and len(counts)==world
                and all(type(v)==int and v>=0 for v in counts) and sum(counts)==len(ids)*(cycles-1),
                'Invalid rank statistics')
        local=sum(mean(matrix[i]['mean_gap_us']) for i in ids)/1000
        slow=sum(matrix[i]['max_gap_us'] for i in ids)/1000
        comm=sum(mean(matrix[i]['mean_reduce_us']) for i in ids)/1000
        expected=dict(mean_gap_ms=local,max_gap_sum_ms=slow,mean_reduce_ms=comm,
                      spread_ms=slow-local,residual_ms=local+comm-slow,cycle_ms=local+comm)
        require(all(isclose(fields[key],v,abs_tol=1e-6) for key,v in expected.items()),
                'Rank summary does not reconcile')
    return sections


def feedback(items,profiles,length):
    lines=[f'### L={length} 各 rank 相邻归约间隔（ms/step）','',
           '| 配置 | 区间 | 平均间隔合计 | 逐段最大间隔合计 | 差额 | 平均 AllReduce 合计 | 残差 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for name,parts in zip(profiles,items):
        for group in ['all',*groups()]:
            row=parts[group]
            fields=('mean_gap_ms','max_gap_sum_ms','spread_ms','mean_reduce_ms','residual_ms')
            lines.append(f'| {name} | {group} | '+' | '.join(f'{row[k]:.4f}' for k in fields)+' |')
    lines.extend(['','间隔从本 rank 上一次 AllReduce 完成到下一次开始，包含本地计算、Gather 和调度。'
                  '差额为各段最大值与平均值之差的合计。平均间隔合计与平均 AllReduce 合计相加得到周期。'
                  '残差为平均 AllReduce 合计减去差额，受归约完成时刻偏移影响，不能视作纯链路耗时。',''])
    return lines
