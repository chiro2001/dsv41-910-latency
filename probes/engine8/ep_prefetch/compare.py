"""Cross-check two existing A3 EP8 compare runs without printing their input data."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'deploy/ascend'))
from b3_compare import summary, read  # noqa: E402
from host import verify_d84  # noqa: E402
from report import TAIL_EP  # noqa: E402
from weights import require  # noqa: E402


def collect(root):
    plan = read(root/'plan.json')
    require(plan['soc']=='a3' and plan['weights']=='dummy' and plan['a3_ep_allgather']
            and plan['profiles']==[TAIL_EP] and plan['hccl_mode']=='deterministic'
            and plan['sum_method']=='native' and plan['prepare_t6']=='compare'
            and len(set(plan['devices']))==8 and int(plan['kernel_cores'])==24,
            'Expected an A3 8-rank dummy AllGather run')
    folder = root/TAIL_EP
    require((folder/'done.json').is_file(),'Missing engine completion')
    data = summary(folder,8,TAIL_EP)
    for checks in data['audit'].values():
        for prefix in ('','long_'):
            require(checks[prefix+'greedy_match'] and checks[prefix+'checked_steps']==[63]*8,
                    'Incomplete or mismatched T6 audit')
    for group in data['lengths'].values():
        for m in ('single','fused'):
            require(group[m]['same_output']==group[m]['same_counters']==[True]*4,
                    'Prepare input changed outputs or acceptance')
    workers=read(folder/'inspection.json')
    require(sorted(w['rank'] for w in workers)==list(range(8)),'Missing ranks')
    for w in workers:
        require(w['moe_policy']=='ALLGATHER','Wrong policy')
        for stage,n in (('target',40),('draft',3)):
            stats=w['stream_ep'][stage]
            require(stats['validated']==stats['seen']==stats['captured']==n
                    and stats['owners']==[w['rank']],'EP8 coverage incomplete')

    fingerprints=[]
    for suffix,count in [('canary.json',1),('requests.jsonl',8),('prepare.jsonl',28)]:
        rows=([read(folder/suffix)] if count==1 else
              [json.loads(s) for s in (folder/suffix).read_text().splitlines()])
        require(len(rows)==count,'Unexpected request count')
        for r in rows:
            digest=r.get('sha256',r.get('output_sha256'))
            require(isinstance(digest,str) and re.fullmatch('[0-9a-f]{64}',digest),'Missing output digest')
            if suffix=='prepare.jsonl':
                steps=len(r.get('step_ms',[]))
            else:
                details=sorted(r['details'],key=lambda t:t['rank'])
                require([d['rank'] for d in details]==list(range(8)) and all(
                    d['hooks']['share8']['overlap']==43 for d in details),'Missing shared coverage')
                exp=plan.get('ep_prefetch',{})
                if exp.get('d84_sources') or exp.get('sparse6_sha256'):
                    verify_d84(details,sparse6=bool(exp.get('sparse6_sha256')))
                steps=[len(d['rows']) for d in details]
            fingerprints.append((r.get('mode'),r['prompt'],r.get('prompt_sha256'),r['seed'],
                                 r['temperature'],r['tokens'],digest,r['counters'],steps))
    return plan,data['lengths'],fingerprints


def compare(control,trial):
    ref,a,x=collect(control)
    plan,b,y=collect(trial)
    # Kernel plan and launcher revision may change. Image, Python preparation,
    # device order, checkpoint metadata and all workload settings must match.
    ignored={'ep_prefetch','revision'}
    require({k:v for k,v in ref.items() if k not in ignored}==
            {k:v for k,v in plan.items() if k not in ignored},'Incompatible plans')
    require(x==y,'Cross-process outputs, counters, workload or step counts changed')
    result={'matched':len(x),'single':{}}
    for n in ('128','2048'):
        old,new=a[n]['single'],b[n]['single']
        result['single'][n]=dict(
            mean_ms=[old['mean'],new['mean']],p95_ms=[old['p95'],new['p95']],
            norm4661=[old['norm4661'],new['norm4661']],
            step_saved_pct=100*(1-new['mean']/old['mean']),
            paired_us_saved=[(p-q)*1000 for p,q in zip(old['seed_means'],new['seed_means'])])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('control',type=Path)
    p.add_argument('trial',type=Path)
    args=p.parse_args()
    print(json.dumps(compare(args.control,args.trial),indent=2,allow_nan=False))
