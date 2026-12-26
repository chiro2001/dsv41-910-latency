"""Validate W4A8 grid experiments against archived dummy engine runs."""
from pathlib import Path
from statistics import mean, median
import csv
import math
import sys

from verify import read, operators
from verify_t6probe import check_run, records
from report import CORE_DQ

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'core'
W4 = ROOT.parent / 'w4a8'
sys.path.insert(0, str(W4))


def verify_static():
    from core20gen import up, down, proxy
    assert up().count('<<<18,') == down().count('<<<20,') == 1
    assert all('pid+=20' in proxy(up) for up in (True,False))
    # Each token has 6 slots, each weight slice must be covered exactly once.
    assert sorted((p//3, i, (p%3)*3+j) for p in range(18)
                  for i in range(6) for j in range(3)) == [
                      (t,i,j) for t in range(6) for i in range(6) for j in range(9)]
    assert sorted(((p%2)*18+i,p//2) for p in range(20) for i in range(18)) == [
        (slot,c) for slot in range(36) for c in range(10)]


def screens():
    rows = records(W4 / 'core20_screen.jsonl')
    checked = 0
    for seed, count in [(9147,32), (12863,64)]:
        for down, mode, width in [(False,32,576), (True,10,5120)]:
            samples = []
            for m in (-1,-2,mode):
                row = rows.pop(0)
                assert row['physical']==24 and row['seed']==seed and row['down'] is down and row['mode']==m
                assert row['banks']==row['layers']==40 and row['checked']==40*72*width*count
                times = row['ms']
                assert len(times)==count and all(0<t<100 and math.isfinite(t) for t in times)
                assert (mean(times),median(times))==(row['mean'],row['median'])
                samples.append(times)
                assert row['wins']==sum(t<b for t,b in zip(times,samples[0]))
            checked += row['checked']
            print('W2' if down else 'W1', seed, '24 / 24 jobs on 20 blocks / new, ms',
                  *[round(mean(x),5) for x in samples])
    assert not rows and checked==1574830080
    print('FP16 values per alternative',checked)


def trace(name,n,grid):
    for suffix in ('','L'):
        p = DATA/(name+suffix+'kernels.csv')
        stats = operators.summarize(p)
        assert stats['cycles']>=6 and stats['fixed_order'] and stats['stage_map']=='T6K5-boundary-v1'
        assert abs(sum(stats['stage_cycle_ms'].values())-stats['device_cycle_ms']) < 1e-5
        def calls(needle):
            return sum(x['calls_per_step'] for x in stats['by_name'] if needle in x['op'])
        up = 'lx_nz_tri' if grid==20 else 'lx_nz_resident'
        down = 'lx_tri_down' if grid==20 else 'lx_tokdown'
        assert calls(up)==calls(down)==40
        assert calls('lx_nz5_up')==calls('lx_nz5_pad')==3
        assert calls('lx_roll_piece')==39 and calls('lx_dual_gate')==40
        assert calls('hcom_allReduce')==(88 if n==2 else 0)
        assert calls('lx_sparse_gather')==(8 if suffix else 0)
        with p.open() as f:
            raw=list(csv.DictReader(f))
        for label,blocks in [(up,18 if grid==20 else 24),(down,grid)]:
            assert {int(x['Block Num']) for x in raw if label in x['Name']} == {blocks}
        print(name+suffix, 'cycles',stats['cycles'],'device ms',round(stats['device_cycle_ms'],5))


def engine(name,n,grid):
    original,_ = check_run(ROOT / f'tprej{n}.jsonl',n,native=True)
    p = DATA/(name+'.jsonl')
    rows = records(p)
    assert rows[0]['resident_w1'] and rows[0]['draft_bias']
    assert all(s['bias_steps']==list(range(5)) for s in rows[0]['shards'])
    digests,_ = read(p,n,CORE_DQ,'meta910,engram910,scan910,dynamic910',reject=True)
    counts = [x['counters'] for x in rows if x['kind']=='timing']
    assert len(counts)==6 and len(digests)==7 and (digests,counts)==original
    for row in rows:
        if row['kind']=='timing' and row['seed']==77:
            for hooks in row['hooks']:
                plan = hooks['expert_grid']
                assert plan['physical']==plan['effective']==[24,48] and plan['grid']==grid
                assert plan['request']==('20' if grid==20 else 'auto')
                assert not hooks['wo8_layers']['rejected']
    trace(name,n,grid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    verify_static()
    screens()
    engine('grid20a',1,20)
    engine('grid24a',1,24)
    engine('coreFull2a',2,24)
    engine('coreFull20b',2,20)
