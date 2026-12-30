"""Optional, post-timing Level0 rank-zero profiling for 0.35 T6/K5 decode.

This file can re-read a kernel_details.csv with only the Python stdlib. Raw
traces are local to the test. No prompt, tensor shapes or absolute timestamps
are included in the per-operation report.
"""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from weights import require


def clean(name):
    if name.startswith('aclnn'):
        name = name[5:].split('_')[0]
    name = name.strip('_').replace('_kernel', '')
    if name.startswith('hcom_'):
        name = name.split('__')[0]
    if not re.fullmatch(r'[a-zA-Z0-9_.$:+-]{1,240}', name):
        return 'other'
    return name


def read_csv(path):
    records = []
    origin = None
    with path.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            start = Decimal(row['Start Time(us)'].strip())
            if origin is None:
                origin = start
            t = float(start-origin)
            x = float(row['Duration(us)'].strip())
            require(math.isfinite(t) and math.isfinite(x) and x >= 0, 'Invalid kernel timestamp')
            name = row['Name'].strip()
            child = name.startswith('hcom_') and '__' in name
            records.append((t, child, clean(name), x))
    # CANN sometimes lists an AIV or HCCL interval a second time as a
    # COMMUNICATION task. Discard only verified duplicates, never a sole row.
    records.sort()
    counts = Counter((t, x) for t, child, key, x in records
                     if not child and (key.startswith('hcom_') or key == 'AivKernel'))
    rows = []
    for t, child, key, x in records:
        if child and counts[t, x]:
            counts[t, x] -= 1
        else:
            rows.append((t, key, x))
    return rows, len(records)-len(rows)


def windows(rows):
    # Align on the first target attention after each three-layer draft,
    # regardless of how many pieces were needed for the initial prefill.
    def attention(name):
        # A3 can replace 30 of 40 target attentions with the T6 bridge.
        # Count its entry exactly once, including the auxiliary variant.
        return (name == 'SparseFlashMlaVllm' or 'lx_paged_swa' in name
                or 'lx_paged_prefix' in name or 'lx_paged_sparse' in name
                or name.startswith('Z9bridge147ILi6E'))
    mids = [i for i, (_, key, _) in enumerate(rows) if key == 'prepare_dflash_inputs']
    starts = []
    for a,b in zip(mids, mids[1:]):
        points = [i for i in range(a,b) if attention(rows[i][1])]
        starts.append(points[3] if len(points)==43 else None)
    out = []
    for a,b in zip(starts, starts[1:]):
        if a is None or b is None:
            continue
        part = rows[a:b]
        c = Counter(key for _,key,_ in part)
        if sum(cnt for key,cnt in c.items() if attention(key))==43 and c['prepare_dflash_inputs']==1:
            out.append((rows[b][0]-rows[a][0], part))
    require(len(out)>=6,'Too few complete 40 + 3 attention cycles')
    return out


def _shared_intervals(cycles):
    """Recognize both streams by their complete dependency chains, not timestamps alone."""
    ep=('MoeGating','lx_ep8_dispatch','lx_ep8_gemmILj5120','lx_ep8_merge',
        'lx_ep8_gemmILj2304','lx_ep8_sum')
    bitmap=('lx_e17_upILj5120','lx_e15_pack','lx_ep8_gemmILj2304','lx_ep8_sum')
    target=('MoeGating','lx_nz_tri','lx_nz8_act',('lx_tokdown','lx_tri_down'),'lx_nz8_sum')
    draft=('MoeGating','lx_nz5_quant','lx_nz5_up','lx_nz5_act','lx_nz5_pad','lx_nz5_sum')
    w8=('DynamicQuantV2','lx_share_up','DequantSwigluQuant','lx_share_down')
    d84=('DynamicQuantV2','lx_share_limited_up','DequantSwigluQuant','sd84')
    # Only the T6 dual gate has already quantized the shared input.
    limited=('lx_share_limited_up','DequantSwigluQuant','lx_share_limited_down')
    split=any('lx_dual_gate' in r[1] for r in cycles[0][1]) if cycles else False
    resident=any('sd84' in r[1] for r in cycles[0][1]) if cycles else False
    if resident and split:
        return cycles,{}
    count=132 if split else 172
    trimmed=[]
    concurrent=[]
    cost=[]
    for dt,rec in cycles:
        gates=[i for i,r in enumerate(rec) if r[1]=='lxr_ffn_gate']
        dual=[i for i,r in enumerate(rec) if 'lx_dual_gate' in r[1]]
        fused=[i for i,r in enumerate(rec) if 'lxr_ffn_gate_route_t6' in r[1]]
        if fused:
            if not resident or dual or len(fused)!=40 or len(gates)!=3 or fused[-1]>=gates[0]:
                return cycles,{}
        elif (len(gates),len(dual))!=((3,40) if split else (43,0)):
            return cycles,{}
        omit=set()
        total=overlap=0.
        layers=[(i,draft if split else ep,w8) for i in gates]+[(i,target,limited) for i in dual]
        if fused:
            layers=[(i,bitmap,d84) for i in fused]+[(i,ep,w8) for i in gates]
        elif resident:
            # windows() starts in target layer zero. The final three T5
            # branches must still use both original shared projections.
            layers=[(i,ep,d84 if j<40 else w8) for j,i in enumerate(gates)]
        for i,main,side in layers:
            end=i+len(main)+len(side)
            ordered=[]
            shared=[]
            if end>=len(rec) or main[-1] not in rec[end][1]:
                return cycles,{}
            for j in range(i+1,end+1):
                item=rec[j]
                if len(ordered)<len(main):
                    key=main[len(ordered)]
                    if any(k in item[1] for k in (key if isinstance(key,tuple) else (key,))):
                        ordered.append(item)
                        continue
                if len(shared)>=len(side) or side[len(shared)] not in item[1]:
                    return cycles,{}
                omit.add(j)
                shared.append(item)
            if len(ordered)!=len(main) or len(shared)!=len(side):
                return cycles,{}
            # Profiler starts and durations are independently rounded to 0.01 us.
            for chain in ([rec[i]]+ordered,[rec[i]]+shared+[ordered[-1]]):
                if any(a[0]+a[2]>b[0]+.03 for a,b in zip(chain,chain[1:])):
                    return cycles,{}
            total+=sum(x[2] for x in shared)
            overlap+=sum(max(0.,min(a+u,b+v)-max(a,b))
                         for a,_,u in shared for b,_,v in ordered[:-1])
        if len(omit)!=count:
            return cycles,{}
        trimmed.append((dt,[r for j,r in enumerate(rec) if j not in omit]))
        concurrent.append(overlap)
        cost.append(total)
    if not trimmed:
        return cycles,{}
    return trimmed,dict(shared_records_per_cycle=count,shared_side_ms=mean(cost)/1000,
                        shared_concurrent_ms=mean(concurrent)/1000)


def main_intervals(cycles,details=None):
    """Keep asynchronous AI CPU tasks in raw totals, outside stream order.

    Only omit a scheduler task from the ordered list when its HCCL interval
    exists in every cycle. Keep the same boundaries and timestamps.
    """
    schedulers={'allreduceAicpuKernel':'hcom_allReduce','allgatherAicpuKernel':'hcom_allGather'}
    names=[{key for _,key,_ in rec} for _,rec in cycles]
    skip={op for op,collective in schedulers.items()
          if any(op in n for n in names) and all(collective in n for n in names)}
    if skip:
        cycles=[(dt,[row for row in rec if row[1] not in skip]) for dt,rec in cycles]
    cycles,shared=_shared_intervals(cycles)
    if details is not None:details.update(shared)
    return cycles


def summarize(path):
    rows, duplicates = read_csv(path)
    cs = windows(rows)
    values = defaultdict(list)
    for dt, rec in cs:
        require(dt>0, 'Unordered device intervals')
        for _, name, us in rec:
            values[name].append(us)
    n = len(cs)
    by_name = [dict(op=k,calls_per_step=len(v)/n,mean_us=mean(v),mean_us_per_step=sum(v)/n)
               for k, v in sorted(values.items(), key=lambda kv:-sum(kv[1]))]
    data = dict(cycles=n, duplicate_tasks_removed=duplicates,
                device_cycle_ms=mean(dt for dt,_ in cs)/1000,
                records_per_cycle=mean(len(rec) for _,rec in cs), by_name=by_name)
    cs=main_intervals(cs,data)
    data['main_records_per_cycle']=mean(len(rec) for _,rec in cs)
    data['async_records_per_cycle']=(data['records_per_cycle']-data['main_records_per_cycle']
                                     -data.get('shared_records_per_cycle',0))
    seq = tuple(k for _,k,_ in cs[0][1])
    constant = all(tuple(k for _,k,_ in rec)==seq for _,rec in cs)
    data['fixed_order']=constant
    if constant:
        samples = [[v for _,_,v in rec] for _,rec in cs]
        data['sum_position_medians_ms'] = sum(map(median, zip(*samples)))/1000
    # Some images and native configurations have different launch boundaries.
    # In this case the aggregate is still usable, but skip the stage mapping.
    data['stage_map'] = 'unsupported'
    native=seq.count('HcPre')==seq.count('HcPost')==86 and 'lxr_qkv_norm' not in seq
    if __debug__ and constant and (native or len([x for x in seq if 'lx_qb8' in x])==43):
        from stages910 import stages, kernel_table
        try:
            mapped = [stages(dt,rec) for dt,rec in cs]
            table = kernel_table(mapped)
        except (AssertionError, IndexError, KeyError, StopIteration, ValueError):
            return data
        layout='T6K5-native-v1' if native else 'T6K5-QB-v1'
        if 'lx_roll' in seq or 'lx_roll_piece' in seq or 'lxr_ffn_gate' in seq:
            layout='T6K5-boundary-v1'
        data.update(stage_map=layout, positions_us=table['scope_us'],
                    stage_records=table['scope_count'], by_stage=table['kernels'],
                    stage_cycle_ms={k:mean(d['us'][k] for d in mapped)/1000 for k in mapped[0]['us']})
    return data


def collect(llm, generate, prompt, sampling, tok, args, dest, *, prepare_mode='off'):
    # Perform separate generations *after* timing and any NPU events.
    from report import measure
    for length in map(int,args.lengths.split(',')):
        folder=dest/'operators'/str(length)
        folder.mkdir(parents=True,exist_ok=False)
        all_ranks=getattr(args,'rank_trace',False)
        print('Starting separate NPU profile, ranks',8 if all_ranks else 1,'prompt',length,flush=True)
        ids=prompt(tok,length)
        try:
            ranks=llm.collective_rpc('lx_rank0_profile',args=(str(folder/'raw'),all_ranks))
            require(sorted(ranks)==list(range(8)),'Missing profiler RPC participants')
            request=generate(llm,sampling,ids,96,args.temperature,args.seed)
        finally:
            llm.collective_rpc('lx_rank0_profile',args=('',all_ranks))
        # Re-check graph, hardware and hook coverage before accepting this capture.
        steady=measure(request,args.profile,args.draft)
        meta=dict(profile=args.profile,length=length,seed=args.seed,temperature=args.temperature,
                  rank=0,rank_trace=all_ranks,tokens=96,steady_intervals=len(steady[0]))
        if getattr(args, 'prepare_trace', False):
            from prepare_pair import check_coverage
            meta['prepare_mode'] = prepare_mode
            meta['prepare_coverage'] = check_coverage(request, prepare_mode)
        (folder/'capture.json').write_text(json.dumps(meta,indent=2)+'\n')


def process(directory):
    # Run only after the engine process exits, outside daemon workers.
    from report import save
    root=directory/'operators'
    files=sorted(root.glob('*/capture.json'))
    require(files,'No completed capture found')
    for capture in files:
        folder=capture.parent
        meta=json.loads(capture.read_text())
        raw=folder/'raw'
        def read_rank(root):
            if not list(root.rglob('kernel_details.csv')):
                from torch_npu.profiler.profiler import analyse
                analyse(str(root))
            path,=root.rglob('kernel_details.csv')
            return path
        if meta.get('rank_trace'):
            import rank_trace
            paths=[read_rank(raw/f'rank{i}') for i in range(8)]
            info=summarize(paths[0])
            traces=[windows(read_csv(p)[0]) for p in paths]
            comparison=rank_trace.summarize(traces)
            rank_trace.validate(comparison,8,info['cycles'])
            save(folder/'ranks.json',comparison)
            # The CANN parser's raw directories may only be accessible inside
            # the profiling container. Export just the aggregate before exit.
            if (meta.get('prepare_mode')=='single' and meta['length']==128
                    and meta['profile']=='fast-qb-wo-tail-ep'):
                import ep_skew
                save(folder/'ep_skew.json',ep_skew.from_traces(traces,comparison))
            del traces
        else:
            info=summarize(read_rank(raw))
        save(folder/'summary.json',dict(**meta,**info))
        print('PROFILE',meta['profile'],meta['length'],info['cycles'],'cycles',
              round(info['device_cycle_ms'],4),'ms',info['stage_map'],flush=True)
        for v in info['by_name'][:16]:
            print('OP',meta['length'],v['op'],round(v['calls_per_step'],2),
                  round(v['mean_us_per_step'],3),'us/step',flush=True)


def feedback(root, plan, profiles):
    """Produce a concise comparison without traces, names from hosts or prompts."""
    from report import PROFILES
    require(all(k in PROFILES for k in profiles), 'Unknown profile')
    result=[]
    for n in plan['lengths']:
        require(type(n) is int and n>0,'Invalid length')
        fields=[]
        ranks=[]
        for profile in profiles:
            path=root/profile/'operators'/str(n)/'summary.json'
            item=json.loads(path.read_text())
            require((item['profile'],item['length'],item['seed'],item['temperature'],item['rank'],item['tokens'])
                    == (profile,n,plan['seed'],plan['temperature'],0,96), 'Inconsistent profiler request')
            require(item['cycles']>=6,'Insufficient profiler samples')
            require(item.get('rank_trace',False) is plan.get('rank_trace',False),'Rank profile flag mismatch')
            if plan.get('rank_trace'):
                import rank_trace
                evidence=json.loads(path.with_name('ranks.json').read_text())
                ranks.append(rank_trace.validate(evidence,8,item['cycles']))
            cols={'cycles':item['cycles'], 'records':item['records_per_cycle'],
                  'profiled_cycle_ms':item['device_cycle_ms']}
            if item.get('async_records_per_cycle'):
                cols['async_hccl_records']=item['async_records_per_cycle']
            if item.get('shared_records_per_cycle'):
                for key in ('shared_records_per_cycle','shared_side_ms','shared_concurrent_ms'):
                    cols[key]=item[key]
            if item['fixed_order']:
                cols['position_medians_ms']=item['sum_position_medians_ms']
            if item['stage_map'] in ('T6K5-QB-v1','T6K5-native-v1','T6K5-boundary-v1'):
                for k in ('track','mix','other'):
                    cols[k+'_position_ms']=item['positions_us'][k]/1000
                for k in ('mhc','qkv','index_kv','smla','wo','att_reduce','routing','expert_and_shared',
                          'ffn_reduce','engram_block','target_head','target_vocab','verify','draft_input',
                          'draft_layers','draft_head','draft_vocab','draft_sample','next_step'):
                    cols[k+'_interval_ms']=item['stage_cycle_ms'].get(k,0.)
            grouped=defaultdict(float)
            for row in item['by_name']:
                name=row['op']
                if name in ('plan_lookup','bs1_ngram','visible',
                            'lxr_categorical_sample_1k','lxr_categorical_finalize_1k'):
                    cols[name+'_calls']=row['calls_per_step']
                for label, expr in (
                        ('W1_with_activation','GroupedMatmulSwigluQuantWeightNzV2'),
                        ('W2','GroupedMatmulWeightNz'),
                        ('expert_init','MoeInitRoutingV3'),
                        ('ep8_w1',r'lx_ep8_gemmILj5120|lx_e17_upILj5120'),
                        ('ep8_pack','lx_e15_pack'),
                        ('gate_route','lxr_ffn_gate_route_t6'),
                        ('peer_sum','^hop8$'),
                        ('w2_combine_peer','epjoin10lx_ep8_sum'),
                        ('attention_bridge','^Z9bridge147ILi6E'),
                        ('ep8_w2','lx_ep8_gemmILj2304'),
                        ('ep8_act','lx_ep8_merge'),
                        ('nz_w1',r'lx_nz[58]_up|lx_nz_resident|lx_nz_tri'),
                        ('nz_w2',r'lx_tokdown|lx_nz5_pad|lx_tri_down'),
                        ('nz_act',r'lx_nz[58]_act'),
                        ('shared_up',r'lx_share_(limited_)?up'),
                        ('shared_down',r'lx_share_(limited_)?down|sd84'),
                        ('reduce','hcom_allReduce'),
                        ('rank_sum','lx_rank_order_sum'),
                        ('gather','hcom_allGather'),
                        ('async_hccl_cpu',r'^(allreduce|allgather)AicpuKernel$'),
                        ('mhc_fast','lxr_mhc910_fast'),
                        ('mhc_qakv',r'^lx_roll(_piece)?$'),
                        ('mhc_gate',r'^lxr_ffn_gate$|lx_dual_gate'),
                        ('paged_swa','lx_paged_swa'),
                        ('paged_prefix','lx_paged_prefix'),
                        ('paged_gather','lx_sparse_gather'),
                        ('paged_sparse','lx_paged_sparse'),
                        ('rope_lookup','rope_get'),
                        ('hc_collapse','collapse_end'),
                        ('query','lx_qb8'),
                        ('smla','^SparseFlashMlaVllm$'),
                        ('plans','Metadata|plan_lookup'),
                        ('sampling','categorical_sample|categorical_finalize')):
                    if re.search(expr,name):
                        grouped[label]+=row['mean_us_per_step']/1000
                        break
            for k,v in grouped.items():
                cols[k+'_kernel_ms']=v
            fields.append(cols)
        result.extend([f'### L={n} rank 0 Level0', '',
                       '| 指标 | '+' | '.join(profiles)+' |',
                       '|---|'+'---:|'*len(profiles)])
        for k in dict.fromkeys(k for c in fields for k in c):
            require(all(math.isfinite(c[k]) and c[k]>=0 for c in fields if k in c),'Invalid operator time')
            result.append('| '+k+' | '+' | '.join(f'{c[k]:.4f}' if k in c else '—' for c in fields)+' |')
        result.append('')
        if ranks:
            result.extend(rank_trace.feedback(ranks,profiles,n))
    note = ('设备时间线来自独立的 96 token 请求。正式速度和数值一致性以 summary.json 为准。'
            'position 为逐位置中位数之和，interval 含启动间隙，kernel 为每步累计设备执行时间。三类数值分别阅读。')
    return note+'\n\n'+'\n'.join(result)


def process_run(base):
    """Process the ordinary capture and every independently timed prepare arm."""
    process(base)
    extra = base/'prepare-trace'
    if not extra.is_dir():
        return
    if (extra/'operators').is_dir():
        require(not any((extra/m).exists() for m in ('fused','single')),
                'Mixed single and compare profile layouts')
        process(extra)
        return
    lengths = {p.parent.name for p in (base/'operators').glob('*/capture.json')}
    for mode in ('single','fused'):
        dest = extra/mode
        captures = list((dest/'operators').glob('*/capture.json'))
        require(lengths and {p.parent.name for p in captures}==lengths,
                f'Incomplete {mode} profile lengths')
        for capture in captures:
            meta = json.loads(capture.read_text())
            require(meta.get('prepare_mode')==mode and str(meta.get('length'))==capture.parent.name,
                    f'Mismatched {mode} capture')
        process(dest)


if __name__=='__main__':
    import sys
    process_run(Path(sys.argv[1]))
