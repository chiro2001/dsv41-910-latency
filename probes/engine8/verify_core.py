"""Validate W4A8 grid experiments against archived dummy engine runs."""
from pathlib import Path
from statistics import mean, median
import csv
import math
import shutil
import subprocess
import sys
import tempfile

from verify import read, operators
from verify_t6probe import check_run, records
from report import CORE_DQ, CORE_EP, OVERLAP_EP, OVERLAP_DQ, TAIL_DQ, TAIL_EP

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'core'
W4 = ROOT.parent / 'w4a8'
sys.path.insert(0, str(W4))


def check_weight_reads():
    """Exercise the same generators used by the TP8 and EP8 builds."""
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'tpbuild').mkdir()
        shutil.copyfile(W4/'gate.asc',root/'gate.asc')
        subprocess.run([sys.executable,'-B',str(W4/'dualgen.py')],cwd=root,check=True)
        subprocess.run([sys.executable,'-B',str(W4/'wogen.py'),'--dest',tmp],cwd=root,check=True)
        for mode in 'bcdefg':
            assert '#define LX_NO_L2 1' in (root/f'wo8{mode}.asc').read_text()
        for stem in ['splitgate','dualgate']:
            s=(root/f'tpbuild/{stem}.asc').read_text()
            if stem=='splitgate':
                assert s.count('constexpr int Early=Ahead?4096:0,Prefix=Ahead?0:1024;')==1
            else:
                assert s.count('lx_dual_gate<')==7
                for mode in range(7):
                    params='512,2048,2048,1' if mode==6 else f'{256 if mode<3 else 512},0,1024,{mode%3}'
                    assert f'if(mode=={mode}) lx_dual_gate<1,{params}>' in s
            assert s.count('gate<D,Prefix>')==1 and 'constexpr int D=512' not in s
        # Only the first read runs while mHC still owns half of L1.
        # Later reads can reuse its upper 64 KiB after project().
        for early,prefix in [(2048,2048),(0,1024),(4096,0)]:
            k=5120
            parts=[(k-early,k),(prefix,k-early),(0,prefix)]
            assert sorted(i for a,b in parts for i in range(a,b))==list(range(k))
            for i,(a,b) in enumerate(parts):
                lo,hi=(192*1024+j*32*2 for j in (a,b))
                assert (256 if i==0 else 192)*1024 <= lo <= hi <= 512*1024


def verify_static():
    from core20gen import up, down, proxy
    from ep8gen import stream
    check_weight_reads()
    for width in (20,24):
        source=stream(width)
        assert source.count(f'cursor += {width};')==1
        assert source.count(f'<<<{width}, nullptr, stream>>>')==1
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


def ep_worker():
    rows=records(W4/'ep20worker.jsonl')
    for layers,t,cases in [(40,6,[(5492,1),(2285,7)]),(3,5,[(4186,5),(5179,0)])]:
        times={'native':[],'ep':[]}
        wins=0
        for seed,rank in cases:
            pair={'native':[],'ep':[]}
            for path in (['native','ep','ep-b','native-b'] if seed%2==0 else ['ep','native','native-b','ep-b']):
                r=rows.pop(0)
                assert (r['path'],r['layers'],r['steps'],r['seed'],r['rank'])==(path,layers,96,seed,rank)
                assert r['busy'] and r['checked']==96*layers*t*5120
                assert r['coverage']==dict(validated=layers,seen=layers,captured=layers,owners=[rank])
                ms=r['ms']
                assert len(ms)==96 and all(math.isfinite(m) and m>0 for m in ms)
                assert mean(ms)==r['mean_ms'] and sorted(ms)[91]==r['p95_ms']
                key=path.split('-')[0]
                times[key].extend(ms)
                pair[key].append(ms)
            wins+=sum(a+b<c+d for a,b,c,d in zip(*pair['ep'],*pair['native']))
        print('EP8 20 blocks',layers,'layers, native and EP mean ms',*(mean(x) for x in times.values()),
              'wins',wins,'/ 192')
    assert not rows


def trace(name,n,grid,ep=False,overlap=False,*,data=DATA,tail=False):
    for suffix in ('','L'):
        p = data/(name+suffix+'kernels.csv')
        stats = operators.summarize(p)
        assert stats['cycles']>=6 and stats['fixed_order'] and stats['stage_map']=='T6K5-boundary-v1'
        if overlap:
            assert stats['shared_records_per_cycle']==(172 if ep else 132)
            assert 0<stats['shared_concurrent_ms']<=stats['shared_side_ms']+.001
        else:
            assert 'shared_side_ms' not in stats
        assert abs(sum(stats['stage_cycle_ms'].values())-stats['device_cycle_ms']) < 1e-5
        def calls(needle):
            return sum(x['calls_per_step'] for x in stats['by_name'] if needle in x['op'])
        if tail:
            assert overlap and calls('rope_get')==4 and calls('collapse_end')==2
        if ep:
            up,down='lx_ep8_gemmILj5120','lx_ep8_gemmILj2304'
            assert calls(up)==calls(down)==calls('lxr_ffn_gate')==43
            assert calls('lx_qb8')==calls('lx_paged')==43
            assert calls('lx_wo8')==86
            assert calls('lx_ep8_dispatch')==calls('lx_ep8_merge')==calls('lx_ep8_sum')==43
            assert not calls('lx_nz') and not calls('lx_dual_gate')
        else:
            up = 'lx_nz_tri' if grid==20 or overlap else 'lx_nz_resident'
            down = 'lx_tri_down' if grid==20 else 'lx_tokdown'
            assert calls(up)==calls(down)==40
            assert calls('lx_nz5_up')==calls('lx_nz5_pad')==3
            assert calls('lx_dual_gate')==40
        assert calls('lx_roll_piece')==39
        assert calls('hcom_allReduce')==(88 if n==2 else 0)
        assert calls('lx_sparse_gather')==(8 if suffix else 0)
        with p.open() as f:
            raw=list(csv.DictReader(f))
        checks=[(up,18 if up=='lx_nz_tri' else grid),(down,grid)]
        if overlap and not ep:
            assert calls('lx_share_limited_up')==calls('lx_share_limited_down')==40
            assert calls('lx_share_up')==calls('lx_share_down')==3
            assert calls('lx_nz8_sum')==40 and calls('lx_nz5_sum')==3
            checks.extend([('lx_share_limited_up',6 if grid==24 else 2),
                           ('lx_share_limited_down',5 if grid==24 else 2)])
            print(name+suffix,'shared side/concurrent ms',round(stats['shared_side_ms'],4),
                  round(stats['shared_concurrent_ms'],4))
        for label,blocks in checks:
            assert {int(x['Block Num']) for x in raw if label in x['Name']} == {blocks}
        print(name+suffix, 'cycles',stats['cycles'],'device ms',round(stats['device_cycle_ms'],5))


def engine(name,n,grid,ep=False,overlap=False,*,data=DATA,tail=False):
    if ep:
        path=ROOT / f'eprej{n}.jsonl'
        original=(read(path,n,'native-ep','',reject=True)[0],
                  [x['counters'] for x in records(path) if x['kind']=='timing'])
    else:
        original,_ = check_run(ROOT / f'tprej{n}.jsonl',n,native=True)
    p = data/(name+'.jsonl')
    rows = records(p)
    assert rows[0]['resident_w1'] is (not ep) and rows[0]['draft_bias']
    assert all(s['bias_steps']==list(range(5)) for s in rows[0]['shards'])
    profile=(OVERLAP_EP if ep else OVERLAP_DQ) if overlap else (CORE_EP if ep else CORE_DQ)
    if tail:
        assert overlap
        profile=TAIL_EP if ep else TAIL_DQ
        for row in rows:
            if row['kind']=='timing':
                assert len(row['hbm'])==n
                for x in row['hbm']:
                    assert 0 < x['allocated'] <= x['peak'] <= x['peak_reserved'] <= x['total']
                    assert x['allocated'] <= x['reserved'] <= x['peak_reserved']
                    assert 0 < x['free'] <= x['total']
    digests,_ = read(p,n,profile,'meta910,engram910,scan910,dynamic910',reject=True)
    counts = [x['counters'] for x in rows if x['kind']=='timing']
    assert len(counts)==6 and len(digests)==7 and (digests,counts)==original
    for row in rows:
        if row['kind']=='timing' and row['seed']==77:
            for hooks in row['hooks']:
                plan = hooks['expert_grid']
                assert plan['physical']==plan['effective']==[24,48] and plan['grid']==grid
                assert plan['request']==('20' if grid==20 else 'auto')
                assert not hooks['wo8_layers']['rejected']
    trace(name,n,grid,ep,overlap,data=data,tail=tail)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    verify_static()
    screens()
    ep_worker()
    engine('grid20a',1,20)
    engine('grid24a',1,24)
    engine('coreFull2a',2,24)
    engine('coreFull20b',2,20)
    engine('epGrid20a',1,20,True)
    engine('epGrid24a',1,24,True)
    engine('epGrid20b',2,20,True)
    engine('epGrid24b',2,24,True)
    engine('eaGrid20a',1,20,True,True)
    engine('eaGrid24a',1,24,True,True)
    engine('eaGrid20b',2,20,True,True)
    engine('eaGrid24b',2,24,True,True)
    for grid in (20,24):
        engine(f'gs{grid}a',1,grid,True,True)
        engine(f'gs{grid}b',2,grid,True,True)
    engine('gst24b',2,24)
