"""Disjoint stage timing and approximate scope match to the 950DT grouped decoder.

Times are launch-to-launch intervals in a rank-zero profile, including exposed
gaps. This parser is deliberately limited to the validated T6/T5 traces.
"""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median
import sys



def operations(records):
    # CANN can list both a software collective and the tasks it owns.
    # Keep its parent interval, or the AIV interval when the parent is absent.
    return [(t, k, x) for t, k, x in records
            if not k.startswith(('hcom_allReduce__', 'hcom_allGather__'))]


def reduction_spans(records):
    """Map the fixed-order local kernel to its own gather, ignoring unrelated gathers."""
    direct=[(i,t,d) for i,(t,k,d) in enumerate(records) if k=='hcom_allReduce']
    sums=[i for i,(_,k,_) in enumerate(records) if k=='lx_rank_order_sum']
    if not sums:
        return direct
    if direct or len(sums)!=88:
        raise ValueError('Expected 88 ordered sums with no mixed AllReduce')
    spans=[]
    for end in sums:
        start=end-1
        while start>=0 and records[start][1]=='allgatherAicpuKernel':
            start-=1
        if start<0 or records[start][1]!='hcom_allGather':
            raise ValueError('Missing AllGather for the local rank sum')
        begin,_,duration=records[start]
        final,_,local=records[end]
        if duration<=0 or local<=0 or begin+duration>final+.01:
            raise ValueError('Inconsistent gather and local sum timing')
        spans.append((start,begin,final+local-begin))
    return spans


def stages(dt, records):
    records=operations(records)
    tags=[None]*len(records)
    scopes=['other']*len(records)
    def ids(op):
        return [i for i,(_,key,_) in enumerate(records) if key == op]
    def key(i):
        return records[i][1]
    def t(i):
        return dt if i==len(records) else records[i][0]-records[0][0]
    def put(tag,i,j):
        assert t(j)>=t(i),(i,j)
        assert not any(tags[i:j]),(tag,i,j)
        tags[i:j]=[tag]*(j-i)
        parts[tag]+=t(j)-t(i)
    parts=defaultdict(float)
    att=[i for i in range(len(records)) if key(i)=='SparseFlashMlaVllm'
         or 'lx_paged_swa' in key(i) or 'lx_paged_prefix' in key(i) or 'lx_paged_sparse' in key(i)]
    sparse=sum('lx_paged_sparse' in key(i) for i in att)
    gathers=sum('lx_sparse_gather' in key(i) for i in range(len(records)))
    def attention_start(a):
        if 'lx_paged_sparse' not in key(a):
            return a
        if piece and gathers<sparse and att.index(a) not in (2,8,14,20,24,28,32,36):
            assert 'lx_sparse_gather' not in key(a-1)
            return a
        assert a>0 and 'lx_sparse_gather' in key(a-1)
        return a-1
    pre=ids('HcPre')
    post=ids('HcPost')
    front=ids('lxr_qkv_norm')
    native=not front
    piece=ids('lx_roll_piece')
    roll=ids('lx_roll')+piece
    fused_gate=ids('lxr_ffn_gate')+[i for i in range(len(records)) if 'lx_dual_gate' in key(i)]
    assert len(roll) in (0,39) and len(fused_gate) in (0,43)
    assert len(att)==43 and att[0]==0
    if native:
        assert len(pre)==len(post)==86
        all_pre,all_post=pre,post
        pre=[pre[i] for i in (1,27,79,85)]
        post=[post[i] for i in (1,27,79,85)]
    else:
        assert len(front)==43 and len(pre)==len(post)==4
    assert sum(len(ids(k)) for k in ('categorical_sample', 'lxr_categorical_sample_1k',
                                      'lxr_bias_categorical_sample_1k')) == 5
    sums={i for i,_,_ in reduction_spans(records)}
    assert len(sums) in (88,0)
    # The leading QKV for L0 sits at the very end of this cyclic window.
    if native:
        q=[i+2 for i in all_pre[1::2]]
        pattern=['DynamicQuantV2','QuantMatmulWeightNz','RmsNorm','QuantMatmulWeightNz',
                 'DynamicQuantV2','RmsNorm','QuantMatmulWeightNz','InplacePartialRotaryMul',
                 'ScatterNdUpdateSk','InplacePartialRotaryMul']
        width=len(pattern)
        assert all([key(i+j) for j in range(width)]==pattern for i in q)
    else:
        # Charge the entire fused projection to mHC, never to both stages.
        # Up to three optional Mean operations serve the auxiliary residuals.
        q=[i if key(i-1-int(key(i-1)=='Mean')) in ('lx_roll','lx_roll_piece') else i-2 for i in front]
        width=4
        assert sum(a==b for a,b in zip(q,front))==len(roll)
        assert all((i==j or key(i)=='DynamicQuantV2') and 'lx_qb8' in key(j+1) for i,j in zip(q,front))
    assert q[-1]+width==len(records)
    put('mhc',pre[-1],q[-1])
    put('qkv',q[-1],len(records))
    starts=[2,8,14,20,24,28,32,36]
    for i in range(40):
        a=att[i]
        if i:
            qend=q[i-1]+width if native else front[i-1]+2
            put('qkv',q[i-1],qend)
            put('index_kv',qend,attention_start(a))
        # Fused inverse RoPE may feed the exact native Wo_A fallback.
        assert key(a+1)=='InplacePartialRotaryMul' or ('lx_paged_' in key(a) and
                ('lx_wo8' in key(a+1) or 'matmul' in key(a+1).lower()))
        put('smla',attention_start(a),a+1)
        h=all_post[2*i] if native else next(j for j in range(a,att[i+1]) if key(j)=='lxr_mhc910_fast' or j in fused_gate)
        r=[j for j in range(a,att[i+1]) if j in sums]
        if r:
            assert r[0]<h<r[1]
            put('att_reduce',r[0],h)
        put('wo',a+1,r[0] if r else h)
        gate=h+1
        if native:
            assert h+1==all_pre[2*i] and key(h+2)=='RmsNorm'
            gate=h+3
        put('mhc',h,gate)
        topk=gate if h in fused_gate else gate+1
        assert (topk==gate or key(gate)=='Mm') and key(topk).startswith('MoeGating')
        put('routing',gate,topk+1)
        if i==39:
            finish=post[2]
        elif i in (0,13):
            n=int(i==13)
            finish=post[n]
            put('engram_block',finish,pre[n])
            put('mhc',pre[n],q[i])
        elif native:
            finish=all_post[2*i+1]
            assert all_pre[2*i+1]==finish+1+int(key(finish+1)=='Mean')
            put('mhc',finish,q[i])
        else:
            finish=q[i]-1-int(key(q[i]-1)=='Mean')
            assert key(finish) in ('lxr_mhc910_fast','lx_roll','lx_roll_piece')
            put('mhc',finish,q[i])
        put('expert_and_shared',topk+1,r[1] if r else finish)
        if r:
            put('ffn_reduce',r[1],finish)
    sample,=ids('gather_draft_sampled')
    draft,=ids('prepare_dflash_inputs')
    resume,=ids('expand_idx_mapping')
    head0=next(i for i in ids('Matmul') if i>post[2])
    head1=next(i for i in ids('Matmul') if i>post[3])
    gather_end=next(i for i in ids('Cat') if i>head1)+1
    put('target_head',post[2],head0+1)
    put('target_vocab',head0+1,sample)
    put('verify',sample,draft)
    put('draft_input',draft,pre[2])
    put('draft_layers',pre[2],post[3])
    put('draft_head',post[3],head1+1)
    put('draft_vocab',head1+1,gather_end)
    put('draft_sample',gather_end,resume)
    put('next_step',resume,pre[-1])
    assert abs(sum(parts.values())-dt)<.01,(sum(parts.values()),dt)
    # Target groups start with attention after the source-layer front.
    # A boundary with Engram or the final layer ends at HcPost.
    ends=[q[7],post[1],q[19],q[23],q[27],q[31],q[35],post[2]]
    bounds=[(attention_start(att[i]),end) for i,end in zip(starts,ends)]
    groups=[t(end)-t(start) for start,end in bounds]
    # Exclude draft HC boot, include its first QKV and the three FFNs.
    groups.append(t(post[3])-t(q[39]))
    mix=[parts['target_head'],parts['draft_head']]
    comparable=dict(track=sum(groups),mix=sum(mix),other=dt-sum(groups)-sum(mix))
    assert min(comparable.values())>0
    assert all(tags)
    for start,end in [*bounds,(q[39],post[3])]:
        scopes[start:end]=['track']*(end-start)
    for i,tag in enumerate(tags):
        if tag in ('target_head','draft_head'):
            assert scopes[i]=='other'
            scopes[i]='mix'
    # Also preserve profiler durations to sum medians by operation position.
    positions=[(scope,tag,k,dur) for scope,tag,(_,k,dur) in zip(scopes,tags,records)]
    return dict(us=dict(parts),cycle=dt,groups=groups,approx=comparable,positions=positions)


def kernel_table(data):
    sequence=[row[:3] for row in data[0]['positions']]
    for d in data:
        assert [row[:3] for row in d['positions']]==sequence, 'Unexpected launch order'
    per_op=defaultdict(list)
    by_scope=defaultdict(float)
    scope_count=defaultdict(int)
    for pos,(scope,stage,op) in enumerate(sequence):
        samples=[d['positions'][pos][3] for d in data]
        assert min(samples)>=0
        by_scope[scope]+=median(samples)
        scope_count[scope]+=1
        per_op[stage,op].extend(samples)
    rows=[dict(stage=stage,op=op,calls=len(values)//len(data),
               mean_call_us=round(mean(values),4),mean_step_us=round(sum(values)/len(data),4))
          for (stage,op),values in per_op.items()]
    return dict(scope_us=dict(by_scope),scope_count=dict(scope_count),kernels=rows)


def dump_table(name,rows):
    with name.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(path, verbose=True):
    from operators import read_csv, windows, main_intervals
    records,_=read_csv(path)
    data=[stages(*cycle) for cycle in main_intervals(windows(records))]
    assert len(data)>=6
    def avg(field):
        return {k:mean(d[field][k] for d in data)/1000 for k in data[0][field]}
    totals=avg('us')
    grouped=avg('approx')
    extra=kernel_table(data)
    result=dict(count=len(data),parts_ms=totals,approx_ms=grouped,cycles=data,**extra)
    if not verbose:
        return result
    print(path.name,len(data),'cycles')
    for k,v in {**totals,**grouped,'total':sum(totals.values())}.items():
        print(k,round(v,5))
    print('sum of group medians us',round(sum(map(median,zip(*(d['groups'] for d in data)))),2))
    print('sum of positional kernel medians us',
          {k:round(x,2) for k,x in extra['scope_us'].items()},
          'total',round(sum(extra['scope_us'].values()),2),'counts',extra['scope_count'])
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('path', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, help='write individual kernel timing rows here')
    args=parser.parse_args()
    for path in args.path:
        result=analyze(path)
        if args.out:
            args.out.mkdir(parents=True,exist_ok=True)
            dump_table(args.out/(path.stem+'-by-op.csv'),result['kernels'])


if __name__=='__main__':
    main()
