"""Bounded CPU build graph shared by the micro and image entry points."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
from time import monotonic

DEFAULT_JOBS=6
JOBS=range(1,17)
W4='probes/w4a8/'


@dataclass(frozen=True)
class Job:
    command: tuple
    needs: tuple=()


def graph(*, kernels=False, nz8=False, nz5=False, stream_ep=False, share8=False,
          boundary=False, paged=False, dual=False, reuse=False, core=False, micro=None, grid=24):
    """Keep each generated file single-writer. Preserve the original device link commands."""
    jobs={}
    def add(name,*command,needs=()):
        if name in jobs:
            raise ValueError('Duplicate build job '+name)
        jobs[name]=Job(command,needs)

    def binding(target,*libs):
        # g++ need not wait for device compilation until the final link.
        script=W4+'nz8worker.sh'
        obj='host-'+target
        add(obj,script,target,'compile')
        add('link-'+target,script,target,'link',needs=(obj,*libs))

    if micro is not None:
        if micro not in ('tail','shared','sharepair','tp','ep','eppair') or grid not in (20,24):
            raise ValueError('Invalid micro build selection')
        share8=micro!='tail'
        nz8=nz5=micro=='tp'
        stream_ep=micro in ('ep','eppair')
    if kernels:
        add('exact','mhc/exact/fast/build.sh')
        add('wo','qkv/build_wo8.sh')
        if boundary:
            add('boundary','qkv/build_boundary.sh',str(int(dual)),str(int(reuse)),needs=('exact',))
        if paged:
            add('paged','qkv/build_paged.sh')
    if nz8:
        # T5 derives its own inputs from the generated T6 files. Never rewrite
        # those files while the other compiler is reading them.
        add('generate',W4+'nz8build.sh','generate')
        add('nz8',W4+'nz8build.sh','prepared',needs=('generate',))
        if nz5:
            add('nz5',W4+'nz5build.sh','prepared',needs=('generate',))
        if micro=='tp' or (reuse and dual and core):
            add('core20',W4+'core20build.sh')
        if reuse and dual:
            add('resident',W4+'nz_resident_build.sh')
    if share8:
        add('shared','qkv/build_share8.sh')
    if micro in ('sharepair','eppair'):
        source='probes/engine8/shared_down/pair_build.sh'
        for part in ('up','down','binding'):
            add('pair-'+part,source,part)
        add('pair-link',source,'link',needs=('pair-up','pair-down','pair-binding'))
    if stream_ep:
        grids=(grid,) if micro else ((24,20) if core else (24,))
        for g in grids:
            add('ep'+str(g),W4+'ep8build.sh',str(g))
        for g in grids:
            binding('ep20' if g==20 else 'ep8','ep'+str(g))
    if kernels:
        add('mhc','mhc/build.sh')
        add('query','qkv/build.sh')
    if nz8:
        if not micro:
            binding('main','nz8')
        if reuse and dual:
            binding('resident','nz8','resident')
        if 'core20' in jobs:
            for g in ((grid,) if micro else (20,24)):
                binding('core20' if g==20 else 'side6','nz8','core20')
        if nz5:
            binding('draft','nz5')
    return jobs


def execute(jobs,limit):
    if limit not in JOBS or type(limit) is not int:
        raise ValueError('Expected 1..16 build jobs')
    if not jobs:
        return
    start=monotonic()
    pending=dict(jobs)
    done=set()
    active={}
    times={}
    messages=Lock()
    def log(*args):
        with messages:
            print(*args,flush=True)

    def launch(name,job):
        t=monotonic()
        log('BUILD_START',name,*job.command)
        try:
            subprocess.run(['bash',*job.command],env=env,check=True)
        except subprocess.CalledProcessError:
            log('BUILD_FAILED',name,*job.command)
            raise
        seconds=round(monotonic()-t,3)
        log('BUILD_DONE',name,seconds)
        return seconds

    with tempfile.TemporaryDirectory(prefix='dsv41-obj-') as tmp, ThreadPoolExecutor(max_workers=limit) as pool:
        env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',DSV41_HOST_OBJECTS=str(Path(tmp).resolve()))
        while pending or active:
            for name,job in list(pending.items()):
                if len(active)==limit:
                    break
                if done.issuperset(job.needs):
                    active[pool.submit(launch,name,job)]=name
                    del pending[name]
            if not active:
                raise ValueError('Unresolved build dependencies '+str(sorted(pending)))
            for future in wait(active,return_when=FIRST_COMPLETED).done:
                name=active.pop(future)
                times[name]=future.result()
                done.add(name)
    print('BUILD_SUMMARY',json.dumps(dict(jobs=limit,elapsed_s=round(monotonic()-start,3),
                                           task_s=times),sort_keys=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('kernels','nz8','nz5','stream_ep','share8','boundary','paged','dual','reuse','core'):
        p.add_argument(key,type=int,choices=(0,1),nargs='?',default=0)
    p.add_argument('--jobs',type=int,choices=JOBS,default=DEFAULT_JOBS)
    args=vars(p.parse_args())
    limit=args.pop('jobs')
    execute(graph(**args),limit)
