"""Check the two-rank communication replay, queue evidence and engine controls."""
import json
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean
from verify import operators, read
import rank_trace
from verify_t6probe import records, check_run
from verify_core import ROOT
from report import CORE_DQ
import comm910

DATA=ROOT/'comm'


def graphs():
    rows=json.loads((DATA/'graph.json').read_text())
    assert [x['mode'] for x in rows]==['inherit','aiv','aiv','inherit']
    hashes=set()
    for x in rows:
        assert comm910.summarize(x['ranks'],2,64,x['mode'])==x
        assert x['env']['HCCL_OP_EXPANSION_MODE']==('AIV' if x['mode']=='aiv' else None)
        assert x['env']['HCCL_BUFFSIZE']=='256' and x['env']['HCCL_DETERMINISTIC'] is None
        assert x['fp_replay_stable'] and x['fp_ranks_equal']
        for r in x['ranks']:
            hashes.update(r['fp_hashes'])
    assert len(hashes)==1
    for mode in ('inherit','aiv'):
        print('2 ranks',mode,'88 ops and with projections, ms',
              *[round(mean(x[k] for x in rows if x['mode']==mode),4) for k in ('mean_ms','added_ms')])


def precision():
    rows=json.loads((DATA/'precision.json').read_text())
    assert all(comm910.check_precision(rows,world=2))
    assert all(r['fp_ref_mismatches']==r['spaced_fp_ref_mismatches']==0 for r in rows)
    for mode in comm910.PRECISION:
        print('2 ranks',mode,'reduce and projection increment, ms',
              *[round(mean(r[k] for r in rows if r['mode']==mode),4) for k in ('mean_ms','added_ms')])


def hidden_sums():
    reference=None
    for name,method in [('stepPlainEp20a','native'),('stepFloatEp20a','fp32'),
                        ('stepGatherEp20a','gather'),('stepGatherTraceEp','gather')]:
        path=DATA/(name+'.jsonl')
        cfg=records(path)[0]
        assert cfg['hccl_env']['HCCL_OP_EXPANSION_MODE']=='AIV'
        assert cfg['sum_method']==method
        for shard in cfg['shards']:
            expected=None if method=='native' else dict(method=method,world=2,t5=7,t6=243)
            assert shard.get('reduction')==expected
        digests,_=read(path,2,'fast-qb-wo-tail-ep','meta910,engram910,scan910,dynamic910',reject=True)
        counters=[r['counters'] for r in records(path) if r['kind']=='timing']
        assert len(digests)==7 and len(counters)==6
        if reference is None:
            reference=digests,counters
        assert reference==(digests,counters)
    with TemporaryDirectory() as tmp:
        for length in ('','L'):
            traces=[]
            for rank in ('','R1'):
                file=Path(tmp)/('stepGatherTraceEp'+rank+length+'kernels.csv')
                file.write_bytes(gzip.decompress((DATA/(file.name+'.gz')).read_bytes()))
                stats=operators.summarize(file)
                freq={r['op']:r['calls_per_step'] for r in stats['by_name']}
                assert freq['lx_rank_order_sum']==88 and freq['hcom_allGather']==92 and 'hcom_allReduce' not in freq
                assert stats['stage_map']=='T6K5-boundary-v1'
                assert all(stats['stage_cycle_ms'][k]>0 for k in ('att_reduce','ffn_reduce'))
                traces.append(operators.windows(operators.read_csv(file)[0]))
            proof=rank_trace.summarize(traces)
            whole=rank_trace.validate(proof,2,len(traces[0]))['all']
            print('Gathered SUM, 88 boundaries, cycle and reductions',length,
                  round(whole['cycle_ms'],4),round(whole['mean_reduce_ms'],4))


def check(name,mode):
    p=DATA/(name+'.jsonl')
    rows=records(p)
    assert rows[0]['hccl_mode']==mode
    assert rows[0]['hccl_env']['HCCL_OP_EXPANSION_MODE']==('AIV' if mode=='aiv' else None)
    digests,steps=read(p,2,CORE_DQ,'meta910,engram910,scan910,dynamic910',reject=True)
    counts=[r['counters'] for r in rows if r['kind']=='timing']
    reference,_=check_run(ROOT/'tprej2.jsonl',2,native=True)
    assert (digests,counts)==reference
    for suffix in ('','L'):
        data=operators.summarize(DATA/(name+suffix+'kernels.csv'))
        assert data['cycles']>=6 and data['fixed_order'] and data['stage_map']=='T6K5-boundary-v1'
        assert (data['async_records_per_cycle']>0)==(mode=='default')
        assert abs(sum(data['stage_cycle_ms'].values())-data['device_cycle_ms'])<1e-6
        row,=[x for x in data['by_name'] if x['op']=='hcom_allReduce']
        assert row['calls_per_step']==88
        interval=sum(data['stage_cycle_ms'][part] for part in ('att_reduce','ffn_reduce'))
        print(name+suffix, 'AllReduce / main intervals, ms',round(row['mean_us_per_step']/1000,4),round(interval,4))
    return steps


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    graphs()
    precision()
    hidden_sums()
    a=check('commDef','default')
    b=check('commAiv','aiv')
    print('Dual rank step difference',*[round(a[n]-b[n],6) for n in (128,2048)])
