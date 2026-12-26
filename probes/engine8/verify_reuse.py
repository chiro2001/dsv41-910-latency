"""Reconcile the opt-in TP8 reuse profile against the unmodified worker records."""
import math
from pathlib import Path
from statistics import mean, median

from verify import check_sparse_reference, read, operators
from verify_t6probe import check_run, records
from report import REUSE_DQ

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'reuse'


def times(row,count):
    assert len(row['us'])==2
    for group in row['us']:
        assert len(group)==count and all(math.isfinite(v) and v>0 for v in group)
    assert row['medians']==list(map(median,row['us']))


def c2():
    rows=records(DATA/'c2.jsonl')
    assert [(r['n'],r['valid'],r['rope']) for r in rows]==[
        (6,6,True),(6,5,True),(5,5,True),(6,6,False),(5,3,False)]
    for r in rows:
        assert (r['graph'],r['eager'],r['reps'])==(96,12,64)
        assert r['checked']==(5+r['n']*(2+128*r['rope']))*108
        times(r,92)
        print('C2',r['n'],r['valid'],r['rope'],'us',*map(lambda v: round(v,4),r['medians']))


def roll(seed,replays,modes):
    rows=records(DATA/f'roll{seed}.jsonl')
    assert [(r['n'],r['mode']) for r in rows]==[(n,m) for n in (6,5) for m in [-1,*modes]]
    for n,layers in ((6,39),(5,3)):
        tests={}
        for r in rows:
            if r['n']!=n:continue
            assert (r['seed'],r['layers'],r['rounds'])==(seed+n,layers,1 if n==6 else 16)
            assert (r['eager'],r['graph'])==(5,replays+4)
            assert r['items']==[i*n*layers*(replays+9) for i in (20480,5120,4,16,4,5120,1,1792,1792)]
            values=r['ms']
            assert len(values)==replays and all(math.isfinite(x) and x>0 for x in values)
            assert r['avg']==mean(values) and r['p50']==median(values)
            tests[r['mode']]=values
        a,b=tests[-1],tests[7]
        print('mHC/QKV T',n,seed,'ms',round(mean(a),6),round(mean(b),6),
              'wins',sum(y<x for x,y in zip(a,b)),len(a))


def paged():
    a,b=[records(DATA/f'{s}.jsonl') for s in ('sparse','reuse')]
    for group in a,b:
        check_sparse_reference(group)
    for x,y in zip(a,b):
        assert x['rotate'] and y['rotate'] and (y['reuse_group'],y['independent_swa'])==(4,2)
        assert all(x[k]==y[k] for k in ('seed','cap','ratio','timed_ends','eager_ends'))


def trace(name,n):
    for suffix in ('','L'):
        data=operators.summarize(DATA/(name+suffix+'kernels.csv'))
        assert data['cycles']>=6 and data['fixed_order'] and data['stage_map']=='T6K5-boundary-v1'
        assert abs(sum(data['stage_cycle_ms'].values())-data['device_cycle_ms'])<1e-5
        def calls(needle):
            return sum(x['calls_per_step'] for x in data['by_name'] if needle in x['op'])
        assert calls('lx_nz_resident')==40 and calls('lx_roll_piece')==39
        assert calls('lxr_bias_categorical_prepare_mass')==calls('lxr_bias_categorical_sample_1k')==5
        assert calls('lx_sparse_gather')==(8 if suffix else 0)
        assert calls('lx_paged_sparse')==(38 if suffix else 0)
        assert calls('lx_paged_prefix')==(0 if suffix else 38)
        assert calls('hcom_allReduce')==(88 if n==2 else 0)
        print('trace',name+suffix,data['cycles'],'cycles',round(data['device_cycle_ms'],4),'ms')


def engine(n,name):
    native,_=check_run(ROOT/f'tprej{n}.jsonl',n,native=True)
    add,base=check_run(ROOT/f'tpaddrej{n}.jsonl',n)
    path=DATA/(name+'.jsonl')
    rows=records(path)
    cfg=rows[0]
    assert cfg['resident_w1'] and cfg['draft_bias']
    assert all(s['bias_steps']==list(range(5)) for s in cfg['shards'])
    digests,stats=read(path,n,REUSE_DQ,'meta910,engram910,scan910,dynamic910',reject=True)
    counts=[r['counters'] for r in rows if r['kind']=='timing']
    assert len(digests)==7 and len(counts)==6 and (digests,counts)==add==native
    print(name,'step delta vs add, ms',*[round(stats[k]-base[k],6) for k in (128,2048)])
    trace(name,n)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions')
    c2()
    roll(6391,64,range(12))
    roll(17354,96,[7,6,5,4])
    paged()
    engine(1,'cleanR1')
    engine(2,'cleanR2')
