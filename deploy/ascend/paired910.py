"""A3 eight-rank topology and dummy crossovers. Always finalize on one idle group."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
from time import sleep

import feedback
import host
from report import OVERLAP_EP, TAIL_EP
from weights import require


def topology(first, second):
    # Adjacent entries in the supplied lists must be verified physical pairs.
    a, b = host.devices(first), host.devices(second)
    require(set(a).isdisjoint(b), 'Overlapping groups')
    return {'compact-a': first, 'compact-b': second,
            'spread-a': ','.join((a+b)[::2]), 'spread-b': ','.join((a+b)[1::2])}


def probes(root, chain=False):
    tags = (['compact-a', 'spread-a', 'spread-b', 'compact-b'] if chain else
            ['solo-a', 'solo-b', 'pair-a', 'pair-b'])
    raw = feedback.quick([root/tag for tag in tags])
    require(raw['soc']=='a3' and raw['world']==8 and not raw.get('host_path') and
            raw.get('ep_chain')==('inherit' if chain else None), 'Wrong A3 probe protocol')
    table = {}
    for tag, cases in zip(tags, raw['passes']):
        table[tag] = {k: dict(slow_rank=v['slowest_p50'], max_p50_us=max(v['p50_us']),
                              max_p95_us=max(v['p95_us']), skew=v['max_over_median'])
                      for k, v in cases.items()}
    out = dict(revision=raw['revision'], observations=table)
    if chain:
        # Same routed work before and after the even-load cases.
        out['route_mean_of_max_p50_us'] = {
            tag: mean(row[k]['max_p50_us'] for k in ('route_reduce','route_reduce2'))
            for tag, row in table.items()}
    else:
        out['concurrent_launch_change_pct'] = {
            g: {k: 100*(v['max_p50_us']/table['solo-'+g][k]['max_p50_us']-1)
                for k, v in table['pair-'+g].items()} for g in 'ab'}
    return out


def schedule(a, lanes):
    base = ['--soc','a3','--version','0.35','--offline']
    if a.base_image:
        base += ['--base-image', a.base_image]
    def job(tag, group, args):
        return tag, [str(host.ROOT/'bench8.sh'), *args, *base, '--devices',lanes[group],
                     '--output',str(a.root/tag)]
    if a.stage=='topology':
        return [[job(k, k, ['quick-check','--ep-chain','inherit','--timeout','900'])]
                for k in ('compact-a','spread-a','spread-b','compact-b')]
    require(a.image and a.model, 'Provide a built A3 --image and --model metadata directory')
    common = ['run','--image',a.image,'--model',str(a.model),'--weights','dummy',
              '--lengths','128,2048','--tokens','256','--repeat','2','--context','8192',
              '--temperature','1','--seed','77','--draft','graph','--memory','0.90']
    require(not (a.parallel and a.compare=='comm'), 'AIV comparisons run on one group at a time')
    if a.parallel:
        common.append('--paired-dummy')
    variants = {
        'profiles': [(OVERLAP_EP,'auto'),(TAIL_EP,'auto')],
        'grid': [(a.candidate,'24'),(a.candidate,'20')],
        'comm': [(a.candidate,a.grid)]*2,
    }[a.compare]
    def run(side, variant):
        profile, grid = variants[variant]
        mode, method = ('aiv','gather') if (a.compare=='comm' and variant) else ('inherit','native')
        return job(side+str(variant), a.layout+'-'+side, common+[
            '--profiles',profile,'--kernel-cores',grid,'--hccl-mode',mode,'--sum-method',method])
    return [[run('a',0),run('b',1)], [run('a',1),run('b',0)]]


def result_dirs(batch):
    return [Path(cmd[cmd.index('--output')+1])/cmd[cmd.index('--profiles')+1] for tag,cmd in batch]


def match_requests(folders, futures):
    # Containers share no writable path. The host releases both after warmup
    # and before each measurement. A failed peer never releases a singleton.
    for length in (128,2048):
        for repeat in range(2):
            stem = f'pair-{length}-{repeat}'
            while not all((d/(stem+'.ready')).exists() for d in folders):
                if any(f.done() for f in futures):
                    for d in folders:
                        if d.is_dir():
                            (d/'pair.abort').touch()
                    return
                sleep(.02)
            for d in folders:
                (d/(stem+'.go')).touch(exist_ok=False)


def overlap(folders):
    # Same-host monotonic intervals around generate(), including fetch and RPC.
    result = {}
    for length in (128,2048):
        for repeat in range(2):
            stem = f'pair-{length}-{repeat}'
            spans = [json.loads((d/(stem+'.json')).read_text()) for d in folders]
            require(len(spans)==2 and all(type(b) is int and type(e) is int and b<e
                                         for b,e in spans), 'Invalid request windows')
            shared = max(0, min(e for b,e in spans)-max(b for b,e in spans))
            result[stem] = [shared/(e-b) for b,e in spans]
    return result


def run_batch(batch, task, parallel):
    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            # Drain both independent containers before a swap, including on failure.
            futures = [pool.submit(task, job) for job in batch]
            match_requests(result_dirs(batch),futures)
            for future in futures:
                future.result()
    else:
        for job in batch:
            task(job)


def observed(rows):
    # Positive means variant 1 was faster. Does not qualify any speedup.
    result = {}
    for g in 'ab':
        by_variant = [rows[g+str(i)] for i in (0,1)]
        means = [[row[n]['mean_ms'] for n in ('128','2048')] for row in by_variant]
        require(all(math.isfinite(x) and x>0 for pair in means for x in pair), 'Invalid latency')
        result[g] = {n: 100*(1-y/x) for n,x,y in zip(('128','2048'),*means)}
        result[g]['equal_length'] = 100*(1-mean(means[1])/mean(means[0]))
    return result


def crossover(root, batches):
    rows, configs, failures = {}, {}, {}
    reference = None
    for batch in batches:
        for tag, cmd in batch:
            path = root/tag
            plan = json.loads((path/'plan.json').read_text())
            def opt(key):
                return cmd[cmd.index('--'+key)+1]
            require(plan['soc']=='a3' and plan['weights']=='dummy' and
                    plan.get('paired_dummy',False)==('--paired-dummy' in cmd) and
                    plan['devices']==host.devices(opt('devices')) and
                    plan['lengths']==[128,2048] and plan['tokens']==256 and plan['repeat']==2 and
                    plan['profiles']==[opt('profiles')] and plan['kernel_cores']==opt('kernel-cores') and
                    plan['hccl_mode']==opt('hccl-mode') and plan['sum_method']==opt('sum-method'),
                    'Saved run does not match requested group or configuration')
            key = {k:v for k,v in plan.items() if k not in
                   ('devices','profiles','kernel_cores','hccl_mode','sum_method')}
            require(plan['image_id'] and plan['image_revision'] and
                    (reference is None or reference==key), 'Image, checkpoint or settings changed')
            reference = key
            packet = feedback.brief(feedback.benchmark(path))
            failures[tag] = packet['failed_comparisons']
            configs[tag[-1]] = dict(profile=opt('profiles'), grid=opt('kernel-cores'),
                                     hccl=opt('hccl-mode'), method=opt('sum-method'))
            rows[tag] = {n: {k:v[k] for k in ('mean_ms','p50_ms','p95_ms')}
                         for n,v in packet['profiles'][opt('profiles')]['metrics'].items()}
    return dict(performance_only=True, revision=packet['revision'], variants=configs, metrics=rows,
                failed_comparisons=failures, observed_reduction_pct=observed(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('interference','topology','screen'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--group-a',default=os.getenv('GROUP_A'))
    p.add_argument('--group-b',default=os.getenv('GROUP_B'))
    p.add_argument('--base-image',default=os.getenv('BASE_A3'))
    p.add_argument('--image',default=os.getenv('IMAGE_A3'))
    p.add_argument('--model',default=os.getenv('MODEL_DIR'))
    p.add_argument('--layout',choices=('compact','spread'),default='compact')
    p.add_argument('--compare',choices=('profiles','grid','comm'),default='profiles')
    p.add_argument('--candidate',choices=(OVERLAP_EP,TAIL_EP),default=OVERLAP_EP)
    p.add_argument('--grid',choices=('auto','24','20'),default='auto')
    p.add_argument('--parallel',action='store_true',help='screen only, otherwise serial')
    action = p.add_mutually_exclusive_group()
    action.add_argument('--execute',action='store_true',help='launch in a new output directory')
    action.add_argument('--analyze',action='store_true',help='recheck existing evidence only')
    a = p.parse_args()
    os.umask(0o077)
    if a.parallel and a.stage!='screen':
        p.error('Only dummy screens may be launched in parallel here')
    if a.stage=='interference':
        if a.execute:
            p.error('Use the four existing 05A directories')
        print(json.dumps(probes(a.root),indent=2))
        return
    if not (a.group_a and a.group_b):
        p.error('Supply two verified groups of four adjacent physical pairs each')
    lanes = topology(a.group_a,a.group_b)
    screen = a.stage=='screen'
    batches = schedule(a,lanes)
    if not a.execute and not a.analyze:
        for i,batch in enumerate(batches,1):
            for tag,cmd in batch:
                print(i,tag,shlex.join(cmd))
        return
    if a.execute:
        if screen:
            model = Path(a.model).resolve(strict=True)
            require(model!=a.root.resolve() and model not in a.root.resolve().parents,
                    'Choose an output directory outside the model')
        a.root.mkdir(parents=True,exist_ok=False)
        env = os.environ.copy()
        for key in ('MODEL_DIR','IMAGE','BASE_IMAGE','DEVICES'):
            env.pop(key,None)
        manifest = dict(groups=[a.group_a,a.group_b],parallel=a.parallel,
                        revision=host.revision(),layout=a.layout if screen else None)
        (a.root/'local.json').write_text(json.dumps(manifest))
        def run(job):
            tag,cmd = job
            print('Starting',tag,flush=True)
            with (a.root/(tag+'.log')).open('x') as log:
                result = subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            require(result.returncode==0, 'Failed '+tag+', inspect its log before continuing')
        for batch in batches:
            run_batch(batch,run,a.parallel)
    manifest = json.loads((a.root/'local.json').read_text())
    require(manifest['groups']==[a.group_a,a.group_b], 'Different device order')
    summary = crossover(a.root,batches) if screen else probes(a.root,True)
    summary['parallel_launch'] = manifest['parallel']
    if screen:
        summary['layout'] = manifest['layout']
        if manifest['parallel']:
            summary['request_overlap_fraction_ab'] = [overlap(result_dirs(batch)) for batch in batches]
    data = json.dumps(summary,allow_nan=False,indent=2)
    if a.execute:
        (a.root/'observations.json').write_text(data+'\n')
    print(data)


if __name__=='__main__':
    main()
