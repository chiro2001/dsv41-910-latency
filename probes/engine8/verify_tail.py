"""Recompute dummy-only latency, graph coverage and dual-rank interval statistics."""
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from verify_core import ROOT, engine, read, records, operators
from report import ADD_DQ, ADD_EP
import comm910
import rank_trace
import route_data

DATA=ROOT/'tail'


def routes():
    total=0
    with TemporaryDirectory() as td:
        for layout,ref in (('ep','tailEp24b'),('tp','tailTp20b')):
            name=layout+'Routes'
            src=DATA/(name+'.jsonl')
            original=records(DATA/(ref+'.jsonl'))
            candidate=records(src)
            assert original[0]['profile']==candidate[0]['profile']
            for k in ('counters','output'):
                assert [s.get(k) for s in original]==[s.get(k) for s in candidate]
            read(src,2,original[0]['profile'],'meta910,engram910,scan910,dynamic910',reject=True)
            samples=Path(td)/(name+'.json')
            samples.write_bytes(gzip.decompress((DATA/(name+'.json.gz')).read_bytes()))
            _,summary=route_data.inspect_samples(samples,original[0]['profile'],[128,2048],2)
            for length,r in summary.items():
                assert all(r['agreement'].values())
                total+=r['steps']
                print(name,length,r['steps'],'steps',r['target']['mean_busiest_unique'])
    assert total==361


def micro():
    rows=records(DATA/'micro.jsonl')
    assert [(r['tokens'],r['dtype']) for r in rows]==[
        (t,'torch.int'+bits) for t in (5,6) for bits in ('64','32')]
    for r in rows:
        t=r['tokens']
        head=r['dtype']=='torch.int64'
        assert r['replays']==64 and r['repeats']==32
        assert r['checked_head']==t*5120*64*head and r['checked_rope']==t*128*64
        keys={'native_gather','fused_gather'}
        if head:
            keys.update({'native_head','fused_head'})
        assert set(r['us'])==set(r['median_us'])==keys
        for key,samples in r['us'].items():
            assert len(samples)==r['replays'] and all(isfinite(x) and x>0 for x in samples)
            assert median(samples)==r['median_us'][key]
        print('tail',t,r['dtype'],{k:round(x,3) for k,x in r['median_us'].items()})
    rows=json.loads((DATA/'comm.json').read_text())
    assert [r['mode'] for r in rows]==['inherit','deterministic','deterministic','inherit']
    for row in rows:
        assert row==comm910.summarize(row['ranks'],2,64,row['mode'])
        assert row['fp_replay_stable'] and row['fp_ranks_equal']
        print('collectives',row['mode'],row['mean_ms'],row['added_ms'])


def control(path,n,ep):
    ref=ROOT/(('ep' if ep else 'tp')+f'rej{n}.jsonl')
    a=read(ref,n,'native-ep' if ep else 'native','',reject=True)[0]
    b=read(path,n,ADD_EP if ep else ADD_DQ,'meta910,engram910,scan910,dynamic910',reject=True)[0]
    def counters(p):
        return [x['counters'] for x in records(p) if x['kind']=='timing']
    assert a==b and len(a)==7 and counters(ref)==counters(path)
    for length in ('','L'):
        stats=operators.summarize(path.with_name(path.stem+length+'kernels.csv'))
        assert stats['cycles']>=6 and stats['fixed_order']
        def calls(op):
            return sum(x['calls_per_step'] for x in stats['by_name'] if op in x['op'])
        assert calls('hcom_allReduce')==(88 if n==2 else 0)
        assert calls('lx_paged')==43 and calls('lx_wo8')==86
        assert not calls('rope_get') and not calls('collapse_end')


def archive(name,n,ep,grid=0,dual=False):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        path=root/(name+'.jsonl')
        path.write_bytes((DATA/path.name).read_bytes())
        for length in ('','L'):
            traces=[]
            for rank in (('','R1') if dual else ('',)):
                file=root/(name+rank+length+'kernels.csv')
                file.write_bytes(gzip.decompress((DATA/(file.name+'.gz')).read_bytes()))
                traces.append(operators.windows(operators.read_csv(file)[0]))
            if dual:
                out=rank_trace.summarize(traces)
                parts=rank_trace.validate(out,2,len(traces[0]))
                for group in ('all','target_ffn'):
                    print(name+length,group,'cycle/gap/spread/reduce/residual ms',
                          *[round(parts[group][k],5) for k in
                            ('cycle_ms','mean_gap_ms','spread_ms','mean_reduce_ms','residual_ms')])
        if grid:
            engine(name,n,grid,ep=ep,overlap=True,data=root,tail=True)
        else:
            control(path,n,ep)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    micro()
    routes()
    for ep,layout in [(True,'Ep'),(False,'Tp')]:
        for n,label in [(1,'a'),(2,'b')]:
            archive(f'add{layout}{label.upper()}',n,ep,dual=n==2)
            for grid in (20,24):
                archive(f'tail{layout}{grid}{label}',n,ep,grid,dual=(n==2 and grid==(24 if ep else 20)))
