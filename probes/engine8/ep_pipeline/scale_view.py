"""Sanitized comparison of separately timed vLLM requests and diagnostic replays."""
from collections import Counter
from pathlib import Path
from statistics import mean
import argparse
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'deploy/ascend'))
import diagnostics
from weights import require

WORLDS=(1,2,4,8)
LENGTHS=(128,2048)


def read(folder, world, fixed):
    def load(name):
        return json.loads((folder/(name+'.json')).read_text())

    def lines(name):
        return [json.loads(line) for line in (folder/(name+'.jsonl')).read_text().splitlines()]

    t=load('prepare')
    require(t.get('physical',8)==world and t.get('logical',8)==8 and t['weights']=='dummy'
            and t['candidate']=='compare' and t['profile']=='fast-qb-wo-tail-ep','Wrong scaling arm')
    for checks in (t,t['fused_audit']):
        for prefix in ('','long_'):
            require(checks[prefix+'greedy_match'] and checks[prefix+'checked_steps']==[63]*world,
                    'Prepare greedy mismatch or incomplete capture')
    covered=0
    records=lines('prepare')
    keys=Counter((row['prompt'],row['seed'],row['mode']) for row in records if row['temperature']==1 and row['tokens']==256)
    require(keys==Counter((l,s,m) for l in LENGTHS for s in range(77,81) for m in ('single','off','fused')),
            'Expected four matched 256-token seeds at each length')
    for row in records:
        if row['mode']=='off':
            continue
        require(len(row['coverage'])==world,'Missing prepare rank')
        for c in row['coverage']:
            require(c['eligible']==c['joined']>0 and c['fallback']==0,'Incomplete input preparation')
            if row['mode']=='single':
                require(c['single']==c['replays']==c['joined']-1 and c['warmed']==1 and c['captures']==0,'Missing single-input replay')
                covered+=c['single']
    traces=lines('prepare-events')
    hooks=0
    routes=[]
    for r in [load('canary')]+lines('requests')+traces:
        require(sorted(d['rank'] for d in r['details'])==list(range(world)),'Missing rank')
        for item in r['details']:
            hooks+=1
            a=item['hooks']
            peer=a['peer8']
            require((peer['merged'],peer['t6'],peer['t5'],peer['errors'],peer['diff'],peer['calls'])
                    ==(120,243,7,0,0,0) and peer['groups']==[7,7],'Wrong transport or reference work in timed run')
            require(a['bitmap910']['captures']==dict(produce=120,consume=120) and a['bitmap910']['layers']==40
                    and a['bitmap910']['w1_grid']==24 and a['gate8']['captures']==dict(launch=120,take=120)
                    and a['wo8_layers']['rejected']=={},'Different engine configuration')
            require(a['ix95']['used']=={'3':3,'1':2,'2':8} and not a['ix1']['audit']
                    and not a['gate8']['audit'] and not a['pipeline']['audit'], 'Unexpected reference work')
            if world<8:
                u=a['transport99']
                require(u['world']==world and u['ipc']==(world>1) and u['audit']==[0,0] and
                        sorted(u['gathers'].values())==[1,1,6],'Unexpected sharded communication')
            require(('fixed_routes' in a)==fixed,'Unexpected route mode')
            if fixed:
                sig=a['fixed_routes']
                require(sig['world']==world and sig['kind']=='folded','Invalid control')
                routes.append(sig)
    require(hooks==13*world and (not fixed or all(s==routes[0] for s in routes)),'Incomplete or inconsistent hooks')
    results={}
    for length in LENGTHS:
        row=t['lengths'][str(length)]
        for key in ('same_output','same_counters'):
            require(row[key]==[True]*4,'Prepare outputs or acceptance counts disagree')
        runs=[r for r in traces if r['mode']=='single' and r['prompt']==length]
        require(len(runs)==1,'Missing diagnostic replay')
        e=diagnostics.stages(runs[0]['details'],'graph',physical=world)
        parts={k:mean(r[k+'_ms'] for r in e['ranks']) for k in
               ('before_target','target_graph','between','draft_graph','after_draft')}
        value={k:row['single'][k] for k in ('mean','p95','accept','n','decode_tps')}
        require(all(math.isfinite(x) and x>0 for x in value.values()),'Missing timing or acceptance')
        results[length]=dict(**value,**parts,samples=e['samples'])
    return dict(world=world,coverage=covered,hooks=hooks,results=results),routes[0] if fixed else None


def generate(natural,folded,out,balanced=None):
    data={}
    for name,folders in [('natural',natural),('folded',folded)]:
        if not folders:
            continue
        rows,sigs=zip(*(read(f,n,name=='folded') for n,f in zip(WORLDS,folders,strict=True)))
        if name=='folded':
            require(len(sigs)==4 and sigs[-1]['world']==8, 'Missing full control')
            require(len({(s['global_sha'],s['peak']) for s in sigs})==1,'Changed original routes or peak')
        data[name]=rows
    if balanced:
        require(folded, 'Balanced replay needs its original fixed control')
        candidate,b=read(balanced,8,True)
        require(sum(b['layers'])==sum(sigs[-1]['layers']) and b['peak']<=sigs[-1]['peak']
                and b['global_sha']!=sigs[-1]['global_sha'], 'Unexpected balanced workload')
        data['balance']=[candidate]
    payload=json.dumps(data,allow_nan=False,separators=(',',':'))
    template=Path(__file__).with_name('scale.template.html').read_text()
    out.write_text(template.replace('__DATA__',payload))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--natural',required=True,type=Path,nargs=4)
    p.add_argument('--folded',type=Path,nargs=4)
    p.add_argument('--balanced',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    generate(args.natural,args.folded,args.out,args.balanced)
