"""只使用脱敏标量独立复核。先判逐位，再检查是否允许计时。"""
from pathlib import Path
from statistics import median
import math,json,sys
from .checks import (WORLD,WIDTH,HALF,FULL,TILE,CASES,ORDERS,FRAMES,CROSS,ROUNDS,BLOCKS,
                    SAME,ORACLE,REPEAT,config,hypothesis,require,exact)

def verify(d,n):
    count=n*WIDTH
    require(d['rows']==n and d['elements']==count,'行数或元素数异常')
    rows,els=d['row_bands'],d['element_bands']
    require(len(rows)==len(els)==n//TILE and
            all(type(r) is int and type(e) is int and 0<=r<=TILE and r<=e<=r*WIDTH
                for r,e in zip(rows,els)),'分带错误')
    r,e=sum(rows),sum(els)
    require(d['different_rows']==r and d['different_elements']==e,'分带计数之和错误')
    if r:
        nz=[i for i,v in enumerate(rows) if v]
        require(0<=d['first']<=d['last']<n and r<=d['last']-d['first']+1 and
                nz[0]==d['first']//TILE and nz[-1]==d['last']//TILE,'首末差异位置错误')
    else:
        require(d['first']==d['last']==-1,'相同输出含有差异位置')
    require(0<=d['nonfinite']<=count and 0<=d['finite_diff']<=e
            and e-d['finite_diff']<=d['nonfinite'] and all(type(d[k]) is int and d[k]>=0 for k in
                ('ulp0','ulp1','ulp_gt1','max_ulp'))
            and d['ulp0']+d['ulp1']+d['ulp_gt1']==d['finite_diff']
            and 0<=d['max_ulp']<65536 and math.isfinite(d['max_abs']) and d['max_abs']>=0,
            '非有限元素或 ULP 统计错误')
    require((d['max_ulp']==0)==(d['max_abs']==0) and
            (d['max_ulp']>1)==bool(d['ulp_gt1']) and (d['max_ulp']>0)==bool(d['ulp1']+d['ulp_gt1']),
            '最大误差与位差分类矛盾')


def brief(d):
    return {k:d[k] for k in ('first','last','different_rows','different_elements','nonfinite',
                             'ulp0','ulp1','ulp_gt1','max_ulp','max_abs')}


def timing(logs):
    order=''.join(BLOCKS)
    for worker in logs:
        rows=worker['rows']
        require(len(rows)==2*len(order),'计时覆盖错误')
        for i,v in enumerate(rows):
            q,j=divmod(i,len(order))
            require((v['n'],v['order'],v['mode'])==((HALF,FULL)[q],j,order[j])
                    and all(0<v[k] and math.isfinite(v[k]) for k in ('wall_us','npu_us')),
                    '计时顺序、值或形状不符')
    result={}
    for q,n in enumerate((HALF,FULL)):
        result[n]={}
        for k in ('wall_us','npu_us'):
            samples=[max(w['rows'][i+q*len(order)][k] for w in logs) for i in range(len(order))]
            result[n][k]=paired(samples)
    return result


def paired(samples):
    order=''.join(BLOCKS)
    require(len(samples)==len(order) and all(math.isfinite(x) and x>0 for x in samples),'计时轮次无效')
    fwd,rev,all_pairs=[],[],[]
    for j in range(0,len(order),2):
        a,b=samples[j:j+2]
        if order[j]=='A':
            fwd.append(a-b)
        else:
            a,b=b,a
            rev.append(a-b)
        all_pairs.append((a,b))
    return dict(native=median(x for x,y in all_pairs),candidate=median(y for x,y in all_pairs),
                delta_us=median(x-y for x,y in all_pairs),
                fwd_us=median(fwd),rev_us=median(rev),pairs=len(all_pairs),
                wins=sum(x>y for x,y in all_pairs),ratio=median(x/y for x,y in all_pairs))


def audit_rows(logs,plan):
    require(config(plan['merge'],plan['factor'])==plan and len(logs)==WORLD,'参数或八路覆盖错误')
    settings=logs[0]['settings']
    require(settings['HCCL_DETERMINISTIC']=='true' and settings['HCCL_BUFFSIZE']=='256','确定性环境错误')
    expected=[(case,n,start,order) for case in CASES for n,start in FRAMES for order in ORDERS]
    failures={}
    for rank,rec in enumerate(logs):
        require(rec['rank']==rank and rec['plan']==plan and rec['settings']==settings
                and rec['group']==list(range(WORLD)) and rec['backend']=='hccl','路号、通信组或配置不匹配')
        checks=rec['correctness']
        require([(v['case'],v['n'],v['start'],v['order']) for v in checks]==expected,'同帧配对或先后顺序错误')
        for row in checks:
            kinds=SAME+(ORACLE if row['case']=='integer' else ())+(REPEAT if row['order']=='BA' else ())
            require(set(row['checks'])==set(kinds),'同形对照漏项')
            for label,d in row['checks'].items():
                size=row['n']//WORLD if label in ('slice_rs','slice_gather','route_owner','local_merged') else row['n']
                verify(d,size)
                if not exact(d):
                    failures[label]=failures.get(label,0)+1
        require([p['case'] for p in rec['cross']]==list(CASES),'跨长度诊断缺失')
        for row in rec['cross']:
            require(set(row['checks'])==set(CROSS),'跨长度诊断项错误')
            for d in row['checks'].values():
                verify(d,FULL)
    gate=not failures
    require(all(w['gate'] is gate for w in logs),'投票结果与八路真实逐位统计不符')
    stopped=logs[0]['timing_failure']
    if stopped is not None:
        require(gate and stopped['reason'] in ('repeat','last') and stopped['n'] in (HALF,FULL),
                '计时停止原因异常')
        found=False
        for w in logs:
            state=w['timing_failure']
            require(all(state[k]==stopped[k] for k in ('reason','n','order')),'计时失败点不一致')
            if state['reason']=='last':
                verify(state['last'],state['n'])
                found |= not exact(state['last'])
            else:
                require(set(state['checks'])==set(SAME),'计时前核对不完整')
                for k,d in state['checks'].items():
                    verify(d,state['n']//8 if k in ('slice_rs','slice_gather','route_owner','local_merged') else state['n'])
                    found |= not exact(d)
        require(found,'未见导致计时停止的真实位差')
    else:
        require(all(w['timing_failure'] is None for w in logs),'计时停止状态矛盾')
    if gate and stopped is None:
        times=timing(logs)
    else:
        require(all(not w['rows'] for w in logs),'逐位门槛未通过却记录了计时')
        times=None

    same=[]
    for i,(case,n,start,order) in enumerate(expected):
        if order!='AB':
            continue
        vals=[w['correctness'][i]['checks'] for w in logs]
        d=vals[0]['ar_rs']
        same.append(dict(case=case,n=n,start=start,rank0=brief(d),
                         ar_rs_stats_agree=all(v['ar_rs']==d for v in vals),
                         local_rs_sum=sum(v['slice_rs']['different_elements'] for v in vals),
                         predicted_row_misses=hypothesis(d,False),
                         merged=vals[0]['merged']['different_elements']))
    cross=[]
    for i,case in enumerate(CASES):
        for op in ('ar','rs'):
            vals=[w['cross'][i]['checks'][op] for w in logs]
            d=vals[0]
            cross.append(dict(case=case,path=op,rank0=brief(d),stats_agree=all(v==d for v in vals),
                              predicted_row_misses=hypothesis(d,True)))
    return dict(plan=plan,settings=settings,gate=gate,failures=failures,per_rank_samples=len(expected),
                cross=cross,same=same,timing_failure=stopped is not None,timing=times)


def audit(dest):
    data=[json.loads((Path(dest)/f'bench{i}.json').read_bytes()) for i in range(WORLD)]
    return audit_rows(data,data[0]['plan'])


if __name__=='__main__':
    result=audit(sys.argv[1])
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    if not result['gate'] or result['timing_failure']:
        sys.exit(1)
