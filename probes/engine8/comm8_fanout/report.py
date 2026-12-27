"""Repeated checks of paired rank results. No device access."""
import json,sys,statistics as st,math,collections,hashlib
from pathlib import Path
if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")

def pct(v,q):
    v=sorted(v);t=q*(len(v)-1);a=int(t);b=min(a+1,len(v)-1)
    return v[a]+(v[b]-v[a])*(t-a)
def stats(v):return dict(mean=st.mean(v),p50=st.median(v),p95=pct(v,.95))
def report(root,times='results',fault='fault1'):
    cases=collections.defaultdict(list)
    records=[]
    for file in sorted((root/times).glob('g*_r0.json')):
        twin=file.with_name(file.name.replace('_r0','_r1'));assert twin.exists()
        x=json.loads(file.read_text())
        y=json.loads(twin.read_text());assert x==y,(file.name,'ranks disagree')
        assert x['modes']==['whole','tile','aligned']
        n=x['slots']*x['reps'];loops=x.get('loops',1);w=x['world']
        assert len(x['records'])==x['batch']+x['warm']
        assert len(set(r['hash'] for r in x['records']))==len(x['records'])
        assert x['checked_rows']==n*(1+len(x['records']))
        alltimes=[]
        for i,r in enumerate(x['records']):
            assert sorted(r['order'])==[0,1,2]
            assert r['epoch']==x['reps']*(1+2*loops*(i+1))
            assert len(r['elapsed'])==2
            values=[max(pair) for pair in zip(*r['elapsed'])]
            assert len(values)==3 and all(math.isfinite(v) and v>0 for v in values)
            if i>=x['warm']:alltimes.append(values)
        if w==8:assert x['non_associative']>=6*n
        for i,m in enumerate(x['modes']):
            assert abs(x['summary'][m]['mean']-st.mean(v[i] for v in alltimes))<1e-6
        key=x['grid'],w,x['delay_ticks']
        cases[key].append((x['seed'],alltimes))
        records.append(dict(grid=x['grid'],world=w,delay_ticks=x['delay_ticks'],seed=x['seed'],
           slots=x['slots'],reps=x['reps'],loops=loops,nsamples=x['batch'],warm=x['warm'],
           graph_calls=n*loops,verified_outputs_per_mode_per_logical_dest=x['checked_rows'],
           last_epoch=x['records'][-1]['epoch'],challenge_mismatch=x['non_associative'],
           output_summaries_sha256=hashlib.sha256(''.join(r['hash'] for r in x['records']).encode()).hexdigest(),
           means_us=[st.mean(c) for c in zip(*alltimes)]))
    rows=[]
    for key,group in sorted(cases.items()):
        vals=[v for seed,l in group for v in l]
        a,b,c=map(list,zip(*vals))
        delta=[v-u for v,u in zip(a,b)]
        rows.append(dict(grid=key[0],world=key[1],delay_ticks=key[2],seeds=[p[0] for p in group],
            samples=len(vals),whole_us=stats(a),tile_us=stats(b),aligned_us=stats(c),
            whole_minus_tile_us=stats(delta),wins=sum(t>0 for t in delta),
            aligned_minus_tile_us=st.mean(c)-st.mean(b)))
        print(root.name,*key,len(vals),*[round(st.mean(v),4) for v in (a,b,c,delta)],sum(t>0 for t in delta),flush=True)
    assert rows
    assert len(list((root/times).glob("g*_r1.json")))==len(records)
    faults=[]
    if (root/fault).exists():
        pair=[json.loads((root/fault/f'fault{i}.json').read_text()) for i in (0,1)]
        assert len(pair[0])==len(pair[1])
        for x,y in zip(*pair):
            assert all(x[k]==y[k] for k in ('grid','world','late','mode','skipped'))
            for i,u in enumerate((x,y)):
                assert u['rank']==i and u['frozen']==2 and u['delayed_ok']==6
                a=u['after']
                assert a['err']==-1 and a['ack']==a['epoch']==6
                if i!=u['late']:assert a['lo']==6
            faults.append({k:x[k] for k in ('grid','world','late','mode','skipped','frozen','delayed_ok')})
    credit=[]
    if (root/'credit1').exists():
        pair=[json.loads((root/'credit1'/f'credit{i}.json').read_text()) for i in (0,1)]
        assert len(pair[0])==len(pair[1])
        for x,y in zip(*pair):
            assert all(x[k]==y[k] for k in ('grid','world','mode','stale_rank'))
            for i,u in enumerate((x,y)):
                assert u['rank']==i and u['extra']==2
                a=u['after']
                assert a['err']==-1 and a['ack']==a['epoch']==2
            credit.append({k:x[k] for k in ('grid','world','mode','stale_rank','extra')})
    for series,attr in [(faults,'late'),(credit,'stale_rank')]:
        if not series:continue
        required={(g,w,m,r) for g,w,d in cases for m in range(3) for r in (0,1)}
        assert required <= {(a['grid'],a['world'],a['mode'],a[attr]) for a in series}
    data=dict(config='T6 x 5120; two physical A3 SIO peers; BF16 inputs; ordered FP32 sum; BF16 round-to-nearest-even',case='fanout',
       window_mode='directed logical all-to-all',
       timings=rows,runs=records,faults=faults,stale_credits=credit)
    return data
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    times=sys.argv[2] if len(sys.argv)>2 else 'results'
    data=report(root,times)
    (root/(times+'.summary.json')).write_text(json.dumps(data,indent=2))
