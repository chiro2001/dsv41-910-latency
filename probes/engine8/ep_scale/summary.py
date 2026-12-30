"""Summarize within-world results without matching outputs across different worlds."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'deploy/ascend'))
from diagnostics import stages
from weights import require
from report import TAIL_EP


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def host_maxima(folder,n):
    rows=[r for r in lines(folder/'prepare-cpu.jsonl') if r['mode']=='single']
    require([r['repeat'] for r in rows]==[0,1] and all(
            r['greedy_match'] and sorted(i['rank'] for i in r['ranks'])==list(range(n))
            for r in rows),'Missing or unmatched CPU probe')
    return {k:round(max(i['stats'][k]['wall_us'] for r in rows for i in r['ranks']),2)
            for k in ('inputs','metadata','lookup')}


def collect(folder,n):
    p=read(folder/'prepare.json')
    require(p['profile']==TAIL_EP and p['weights']=='dummy' and p['candidate']=='compare'
            and p.get('physical',8)==n and p.get('logical',8)==8,'Expected EP8 comparison')
    for audit in (p,p['fused_audit']):
        for prefix in ('','long_'):
            require(audit[prefix+'greedy_match'] and audit[prefix+'checked_steps']==[63]*n,
                    'Within-world greedy mismatch')
    for d in [read(folder/'canary.json'),*lines(folder/'requests.jsonl')]:
        require(sorted(r['rank'] for r in d['details'])==list(range(n)), 'Missing ranks')
        for row in d['details']:
            hooks=row['hooks']
            paged=hooks['paged910']
            require(hooks['share8']['d84_t6']==40 and not paged.get('rejected')
                    and paged['gathers']==8 and paged['reused']==30, 'Incomplete coverage')
    if n<8:
        proof=read(folder/'shard.json')
        require(proof['soc']=='a3' and str(proof['kernel_cores'])=='24' and
                proof['hccl_env']['HCCL_DETERMINISTIC']=='true','Mismatched grid or HCCL')
        for r in proof['shards']:
            require(r['target']['local']==48 and r['draft']['local']==16
                    and r['target']['owner']==r['rank'] and r['draft']['owner']==r['rank']
                    and all(g['physical']==n and g['logical']==8 for g in r['groups'].values()),
                    'Invalid partial EP8')
    ev=lines(folder/'prepare-events.jsonl')
    timing=lines(folder/'prepare.jsonl')
    out={}
    for length in (128,2048):
        entry=p['lengths'][str(length)]
        for pair in (entry,entry['vs_fused'],entry['fused_vs_off']):
            require(pair['same_output']==pair['same_counters']==[True,True],'Different prepare outputs')
        single=entry['single']
        rows=[r for r in timing if r['mode']=='single' and r['prompt']==length and 'step_ms' in r]
        require([(r['seed'],r['tokens']) for r in rows]==[(77,128),(78,128)],'Expected two 128-output requests')
        ms=[x for r in rows for x in r['step_ms']]
        require(len(ms)==single['n'] and abs(mean(ms)-single['mean'])<1e-4,'Mean mismatch')
        event,=[v for v in ev if v['mode']=='single' and v['prompt']==length]
        diag=stages(event['details'],'graph',physical=n)
        r=diag['ranks'][0]
        out[length]=dict(n=len(ms),mean=round(mean(ms),4),p95=round(single['p95'],4),
                         accept=round(single['accept'],4),off=round(entry['off']['mean'],4),
                         seeds=[round(mean(r['step_ms']),4) for r in rows],
                         events={k:round(v,4) for k,v in r.items() if k.endswith('_ms')},
                         samples=diag['samples'],worker=diag['worker'])
    return out


def engines(root):
    plan=read(root/'e8/plan.json')
    ep=plan['ep_prefetch']
    require(plan['soc']=='a3' and plan['hccl_mode']=='deterministic'
            and plan['sum_method']=='native' and plan['a3_ep_allgather']
            and str(plan['kernel_cores'])=='24' and ep['plan']=='stagger'
            and ep['sparse6_sha256'] and ep['d84_libraries'],'Unexpected eight-rank baseline')
    for n in (1,2,4,8):
        folder=root/f'e{n}'
        if n==8:
            folder=folder/TAIL_EP
        else:
            require(read(folder/'shard.json')['snapshot']==plan['checkpoint'],
                    'Model metadata changed')
        yield n,dict(lengths=collect(folder,n),cpu_max_mean_us=host_maxima(folder,n))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='folder with e1, e2, e4 and e8 results')
    args=p.parse_args()
    print(json.dumps(dict(engines(args.root)),allow_nan=False,indent=2))
