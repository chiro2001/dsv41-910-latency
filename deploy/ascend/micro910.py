"""Standalone single-device graph tests. Host-side audit needs only Python."""
import argparse
import json
from math import ceil, isfinite
import os
from pathlib import Path
import random
import re
from statistics import mean, median
import subprocess
import sys
from time import monotonic

from weights import require

SUITES=('tail','shared','ep','tp')
DEPTHS=(4,40)
SAMPLES=(16,32,64,96)
OWNERS=('busy',*map(str,range(8)))
SCHEMA='dsv41-910-micro-v1'
PROMOTION={'routed':'routed_vs_cann','serial':'serial_vs_cann_shared','overlap':'overlap_vs_serial'}


def select_routes(path,length,count):
    """Only copy canonical integer tables for the selected public test length."""
    from feedback import SCHEMA as FEEDBACK_SCHEMA
    from report import PROFILES
    from route_data import validate
    require(path.is_file() and 0<path.stat().st_size<16*1024*1024,'Expected a small local route packet')
    data=json.loads(path.read_text())
    require(data.get('schema')==FEEDBACK_SCHEMA and data.get('kind')=='routes' and
            data.get('world')==8 and data.get('profile') in PROFILES and
            data['settings'].get('record_routes') is True and
            str(length) in data['samples'],'Expected an exported eight-rank route packet for this length')
    sample=validate(data['samples'][str(length)])
    require(sample['steps']>=count,'Not enough route steps for this comparison')
    return {k:sample[k][:count] for k in ('target','draft')}


def quantiles(values):
    require(all(type(v) in (float,int) and isfinite(v) and v>0 for v in values),
            'Nonpositive or invalid microbenchmark duration')
    return dict(mean_us=mean(values),p50_us=median(values),
                p95_us=sorted(values)[ceil(.95*len(values))-1])


def compare(us,base,trial):
    a,b=us[base],us[trial]
    x,y=quantiles(a),quantiles(b)
    require(len(a)==len(b) and len(a)>=16,'Missing paired samples')
    wins=sum(p<q for p,q in zip(b,a))
    delta=[p-q for p,q in zip(a,b)]
    # Pair by the same activations and expert IDs, independent of execution order.
    # Bootstrap the mean of differences with a fixed seed for offline rechecking.
    rng=random.Random(910)
    estimates=sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(500))
    lo,hi=estimates[12],estimates[487]
    result=dict(wins=wins,samples=len(a),delta_us=mean(delta),paired_interval_us=[lo,hi],
                reduction_pct=(1-y['mean_us']/x['mean_us'])*100,
                p95_change_pct=(y['p95_us']/x['p95_us']-1)*100)
    result['promising']=lo>0 and wins*4>=3*len(a) and y['p95_us']<=1.02*x['p95_us']
    return result


def pack(us,pairs,count,checked):
    require(set(us)==set(k for pair in pairs for k in pair) and
            all(len(v)==count for v in us.values()),'Unexpected microbenchmark samples')
    return dict(checked_per_path=checked,
                metrics={k:quantiles(v) for k,v in us.items()},
                comparisons={b+'_vs_'+a:compare(us,a,b) for a,b in pairs})


def tail(rows):
    require([(r['tokens'],r['dtype']) for r in rows]==[
        (t,'torch.int'+bits) for t in (5,6) for bits in ('64','32')],'Incomplete position tests')
    out={}
    for r in rows:
        t=r['tokens']
        head=r['dtype']=='torch.int64'
        require(r['seed']==58123+t and r['replays']==64 and r['repeats']==32 and
                r['checked_head']==t*5120*64*head and r['checked_rope']==t*128*64,
                'Incomplete position or head equality check')
        us=r['us']
        require(r['median_us']=={k:median(v) for k,v in us.items()},'Inconsistent microbenchmark median')
        keys=['gather','head'] if head else ['gather']
        require(set(us)=={p+k for k in keys for p in ('native_','fused_')},'Unknown tail path')
        for k in keys:
            a,b='native_'+k,'fused_'+k
            out[f't{t}_{k}_{r["dtype"][-2:]}']=pack({a:us[a],b:us[b]},[(a,b)],64,
                                                    r['checked_rope' if k=='gather' else 'checked_head'])
    return out


def shared(rows):
    modes=[(0,0),(1,1),(15,7),(17,5)]
    require([(r['up'],r['down']) for r in rows]==modes,'Missing W8 modes')
    checked=40*6*32*(576+288+1+5120)
    us={}
    for r,key in zip(rows,('cann','full','limited2','limited6')):
        require(r['seed']==14929 and r['layers']==40 and r['checked']==checked and
                r['median_us']==median(r['us']),'Incomplete W8 check')
        us[key]=r['us']
    return {'t6_shared':pack(us,[('cann',k) for k in ('full','limited2','limited6')],32,checked)}


def moe_bytes(t):
    # The logical W2 channels are still 288 at this point in TP8.
    return (48 if t==6 else 16)*5120*2304*3//2


def qualify(summary,criterion):
    group=summary['config']
    require(criterion in PROMOTION and group['suite'] in ('ep','tp') and group['layers']==4,
            'First-stage expert result required')
    return summary['results']['t6']['comparisons'][PROMOTION[criterion]]['promising']


def experts(rows,config):
    ep=config['suite']=='ep'
    require([r['tokens'] for r in rows]==[6,5],'Missing target or draft expert result')
    owner=config['owner']
    count=config['samples']
    require(config['layers'] in DEPTHS and count in SAMPLES and config['length'] in (128,2048) and
            (owner in OWNERS if ep else owner=='all'),'Unexpected routed setup')
    out={}
    for r in rows:
        t=r['tokens']
        layers=config['layers'] if t==6 else 3
        expected=dict(validated=layers,captured=layers)
        if ep:
            expected.update(seen=layers,owners=[1 if owner=='busy' else int(owner)])
        else:
            expected.update(widths=[320],**{f't{t}':layers})
        calls=(40 if t==6 else 3) if config.get('all_layers') else layers
        require(r.get('calls',layers)==calls,'Incorrect logical replay length')
        checked=t*calls*count*5120
        require(r['grid']==config['grid'] and r['layers']==layers and r['samples']==count and
                r['seed']==(5492 if t==6 else 4186) and r['checked_per_path']==checked and
                r['coverage']==expected and type(r['peak_bytes']) is int and r['peak_bytes']>0,
                'Incomplete W4 coverage or equality check')
        if config.get('packing_check'):
            expected_bytes=moe_bytes(t)
            require(r.get('packing_checked_bytes')==expected_bytes,'Missing first-layer INT4 packing check')
        pairs=[('cann','routed'),('cann_shared','serial'),('cann_shared','overlap'),('serial','overlap')]
        out[f't{t}']=dict(layers=layers,peak_bytes=r['peak_bytes'],**pack(r['us'],pairs,count,checked))
        if config.get('all_layers'):
            out[f't{t}']['calls']=calls
    return out


def summarize(raw):
    require(raw['schema']==SCHEMA,'Unknown microbenchmark schema')
    c=raw['config']
    require(c['suite'] in SUITES and c['soc'] in ('a2','a3') and
            re.fullmatch(r'[0-9a-f]{7,40}(-dirty)?',c['revision']) and
            c['grid'] in (20,24) and c['request'] in ('auto','20','24'),
            'Invalid microbenchmark identity')
    for k in ('physical','effective'):
        require(len(c[k])==2 and all(type(v) is int and 0<v<=256 for v in c[k]),
                'Invalid device resources')
    require(all(x<=m for x,m in zip(c['effective'],c['physical'])),'Inconsistent resources')
    grid=24 if c['effective'][0]>=24 and c['effective'][1]>=48 else 20
    require(c['grid']==(grid if c['request']=='auto' else int(c['request'])),
            'Grid selection differs from recorded resources')
    fields=['suite','soc','revision','physical','effective','grid','request']
    if c['suite']=='tail':
        summary=tail(raw['rows'])
    elif c['suite']=='shared':
        summary=shared(raw['rows'])
    else:
        fields+=['owner','length','layers','samples']
        summary=experts(raw['rows'],c)
    if 'route_source' in c:
        require(c['route_source'] in ('builtin','bench8') and c['suite'] in ('ep','tp'),'Invalid route source')
        fields.append('route_source')
    if 'all_layers' in c:
        require(c['all_layers'] is True and c['suite'] in ('ep','tp'),'Invalid layer replay')
        fields.append('all_layers')
    if 'packing_check' in c:
        require(c['packing_check'] is True and c['suite'] in ('ep','tp'),'Invalid packing check')
        fields.append('packing_check')
        for t in (5,6):
            summary[f't{t}']['packing_checked_bytes']=moe_bytes(t)
    if 'reused_draft' in c:
        require(type(c['reused_draft']) is bool and c['layers']==40 and raw['elapsed_s']['build']==0,
                'Unexpected first-stage reuse')
        fields.append('reused_draft')
    duration=raw['elapsed_s']
    require(set(duration)=={'build','test'} and
            all(type(v) in (float,int) and isfinite(v) and v>=0 for v in duration.values()),
            'Invalid build/test time')
    return dict(config={k:c[k] for k in fields},elapsed_s=duration,results=summary)


def read(path):
    raw=json.loads(path.read_text())
    out=summarize(raw)
    require(raw['summary']==out,'Microbenchmark summary disagrees with raw samples')
    return out


def build_jobs(suite,grid):
    jobs=[]
    if suite in ('ep','tp','shared'):
        jobs.append(['qkv/build_share8.sh'])
    if suite=='ep':
        jobs+=[['probes/w4a8/ep8build.sh',str(grid)],
               ['probes/w4a8/nz8worker.sh','ep20' if grid==20 else 'ep8']]
    if suite=='tp':
        jobs+=[['probes/w4a8/nz8build.sh'],['probes/w4a8/core20build.sh'],
               ['probes/w4a8/nz8worker.sh','core20' if grid==20 else 'side6'],
               ['probes/w4a8/nz5build.sh'],['probes/w4a8/nz8worker.sh','draft']]
    return jobs


def compile_ops(suite,grid,parallel):
    from concurrent.futures import ThreadPoolExecutor
    def execute(jobs):
        for job in jobs:
            print('Compiling '+' '.join(job),flush=True)
            subprocess.run(['bash',*job],check=True,env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0'))
    jobs=build_jobs(suite,grid)
    if not parallel or suite not in ('ep','tp'):
        execute(jobs)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        shared=pool.submit(execute,jobs[:1])
        if suite=='tp':
            # nz5build regenerates the T6 sources. Finish nz8build before that.
            # The core20 generator and both binding files have disjoint outputs.
            pool.submit(execute,jobs[1:2]).result()
            main=pool.submit(execute,jobs[2:4])
            draft=pool.submit(execute,jobs[4:])
            main.result()
            draft.result()
        else:
            pool.submit(execute,jobs[1:]).result()
        shared.result()


def capture(args):
    records=[]
    # Parse only the structured final records, never copy runtime logs into the packet.
    with subprocess.Popen([sys.executable,'-u',*args],stdout=subprocess.PIPE,text=True) as child:
        for line in child.stdout:
            if line.startswith('{"'):
                data=json.loads(line)
                if isinstance(data,dict) and 'us' in data:
                    records.append(data)
                    continue
            print(line.rstrip(),flush=True)
        require(child.wait()==0,'Operator validation failed, see the preceding error')
    return records


def run(a):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    import torch
    import torch_npu  # noqa: F401
    from board import classify
    from cores910 import device_topology
    require(torch.npu.device_count()==1,'The microbenchmark expects one visible device')
    torch.npu.set_device(0)
    device=classify(torch.npu.get_device_name(0))
    require(device==a.soc,'Device does not match selected base image')
    res=device_topology(0)
    grid=res['grid'] if a.grid=='auto' else int(a.grid)
    c=dict(soc=device,suite=a.suite,revision=a.revision,request=a.grid,**res)
    c['grid']=grid
    if a.suite in ('ep','tp'):
        c.update(layers=a.layers,length=a.length,owner=a.owner if a.suite=='ep' else 'all',
                 samples=a.samples,packing_check=True,all_layers=True,
                 route_source='bench8' if a.routes else 'builtin')
    print('MICRO_CONFIG',json.dumps(c),flush=True)
    begin=monotonic()
    compile_ops(a.suite,grid,a.jobs==2)
    built=monotonic()
    for k in list(os.environ):
        if k.startswith('LX_'):
            del os.environ[k]
    os.environ.update(TASK_QUEUE_ENABLE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if a.suite=='tail':
        rows=capture(['probes/engine8/tail_check.py'])
    elif a.suite=='shared':
        rows=capture(['probes/w4a8/share_limited.py'])
    else:
        os.environ.update(LX_KERNEL_CORES=a.grid,MICRO_OWNER=c['owner'],MICRO_LENGTH=str(a.length),
                          MICRO_ROUTE_SOURCE=c['route_source'])
        rows=[]
        for t,n in ((6,a.layers),(5,3)):
            rows.extend(capture(['probes/w4a8/micro_experts.py',a.suite,str(t),str(n),str(a.samples)]))
    result=store(a.output,c,rows,built-begin,monotonic()-built)
    if a.promote:
        selected=qualify(result,a.promote)
        print('MICRO_PROMOTE',PROMOTION[a.promote],selected,flush=True)
        if selected:
            start=monotonic()
            n=max(64,a.samples)
            second=capture(['probes/w4a8/micro_experts.py',a.suite,'6','40',str(n)])
            reuse=n==a.samples
            if reuse:
                second.append(rows[1])
            else:
                second.extend(capture(['probes/w4a8/micro_experts.py',a.suite,'5','3',str(n)]))
            config=dict(c,layers=40,samples=n,reused_draft=reuse)
            store(a.output.with_name('micro40.json'),config,second,0.,monotonic()-start)


def store(path,config,rows,build_s,test_s):
    raw=dict(schema=SCHEMA,config=config,rows=rows,elapsed_s=dict(build=build_s,test=test_s))
    raw['summary']=summarize(raw)
    with path.open('x') as f:
        json.dump(raw,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print('MICRO_SECONDS',raw['elapsed_s'],flush=True)
    for name,r in raw['summary']['results'].items():
        print('MICRO_US',name,{k:round(v['mean_us'],3) for k,v in r['metrics'].items()},flush=True)
    return raw['summary']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=SUITES,required=True)
    p.add_argument('--grid',choices=['20','24','auto'],default='auto')
    p.add_argument('--owner',choices=OWNERS,default='busy')
    p.add_argument('--length',type=int,choices=[128,2048],default=128)
    p.add_argument('--layers',type=int,choices=DEPTHS,default=4)
    p.add_argument('--samples',type=int,choices=SAMPLES,default=32)
    p.add_argument('--routes',action='store_true')
    p.add_argument('--promote',choices=PROMOTION)
    p.add_argument('--jobs',type=int,choices=[1,2],default=2)
    p.add_argument('--soc',choices=['a2','a3'],required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--output',type=Path,default=Path('/results/micro.json'))
    args=p.parse_args()
    if args.promote and (args.layers!=4 or args.suite not in ('ep','tp') or args.output.name!='micro.json'):
        p.error('--promote requires an EP or TP four-layer run writing micro.json')
    run(args)
