"""Model-free graph replay for T6/T5 reductions and rank consistency checks."""
import argparse
from datetime import timedelta
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile

WORLDS = (2,4,8)
SHAPES = ((81,6,5120),(7,5,5120))
ELEMENTS = sum(n*t*w for n,t,w in SHAPES)
REDUCES = sum(n for n,_,_ in SHAPES)
PRECISION = ('aiv','aiv-fp32','aiv-gather')
METHOD = {'aiv-fp32':'fp32','aiv-gather':'gather'}
PROBES = ('bf16',*METHOD.values())



def settings(env):
    return {k:env.get(k) for k in ('HCCL_OP_EXPANSION_MODE','HCCL_DETERMINISTIC','HCCL_BUFFSIZE')}


def configured(mode):
    env=os.environ.copy()
    if mode=='default':
        env.pop('HCCL_OP_EXPANSION_MODE',None)
    elif mode in PRECISION:
        env['HCCL_OP_EXPANSION_MODE']='AIV'
    elif mode=='deterministic':
        env['HCCL_DETERMINISTIC']='true'
    elif mode!='inherit':
        raise ValueError('Unknown HCCL selection')
    return env


def apply_mode(mode):
    """Called before torch and HCCL are imported in an isolated engine process."""
    env=configured(mode)
    for key in ('HCCL_OP_EXPANSION_MODE','HCCL_DETERMINISTIC'):
        if key in env:os.environ[key]=env[key]
        else:os.environ.pop(key,None)
    return settings(os.environ)


def worker(out, world, repeats, methods):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist

    rank=int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    stream=torch.npu.Stream()
    dist.init_process_group(backend='hccl',timeout=timedelta(minutes=5))
    try:
        assert dist.get_world_size()==world and dist.get_rank()==rank
        torch.set_num_threads(1)
        # All partial sums in the first case are integers in [-120,120] so
        # BF16 represents them exactly, in any reduction order.
        def sample(integral):
            ref=torch.zeros(ELEMENTS,dtype=torch.float32)
            for r in range(world):
                g=torch.Generator().manual_seed(9017+17*r+integral)
                v=(torch.randint(-15,16,(ELEMENTS,),generator=g) if integral else
                   torch.randn((ELEMENTS,),generator=g)).bfloat16()
                if r==rank:local=v
                ref.add_(v)
            return local,ref

        integer,expected=sample(True)
        floating,fp32=sample(False)
        with torch.inference_mode(),torch.npu.stream(stream):
            inputs=[v.to('npu') for v in (integer,-integer,floating)]
            buf=inputs[0].clone()
            views=[]
            off=0
            for n,t,w in SHAPES:
                views.extend(buf[off:off+n*t*w].view(n,t,w).unbind(0))
                off+=n*t*w
            assert off==ELEMENTS and len(views)==REDUCES

            # Two identity projections between reductions approximate a
            # compute gap with data dependencies and an exact BF16 oracle.
            eye=torch.eye(5120).bfloat16().to('npu')
            scratch=torch.empty_like(views[0])

            # Each sweep uses one process group, one seed set and one stream.
            # A separate torchrun reverses the order for the second sweep.
            for method in methods:
                # Allocate once. Each local consumer completes before the same
                # stream reuses these buffers for the following collective.
                if method=='fp32':
                    acc=torch.empty_like(views[0],dtype=torch.float32)
                if method=='gather':
                    from ranksum910 import combine
                    gather=dist.all_gather_single if hasattr(dist,'all_gather_single') else dist.all_gather_into_tensor
                    stack=torch.empty((world*6,5120),device=buf.device,dtype=buf.dtype)

                def collective(x):
                    if method=='bf16':
                        dist.all_reduce(x,op=dist.ReduceOp.SUM)
                        return
                    t=x.size(0)
                    if method=='fp32':
                        dst=acc[:t]
                        dst.copy_(x)
                        dist.all_reduce(dst,op=dist.ReduceOp.SUM)
                        x.copy_(dst)
                    else:
                        gathered=stack[:world*t]
                        gather(gathered,x)
                        combine(gathered,x,world)

                def measure(spaced,reduce):
                    def chain():
                        for x in views:
                            if spaced:
                                tmp=scratch[:x.size(0)]
                                torch.mm(x,eye,out=tmp)
                                torch.mm(tmp,eye,out=x)
                            if reduce:
                                collective(x)

                    ref=expected.bfloat16() if reduce else integer
                    def check(i):
                        assert torch.equal(buf.cpu(),-ref if i%2 else ref)

                    for i in range(3):
                        buf.copy_(inputs[i%2])
                        chain()
                        check(i)
                    buf.copy_(inputs[0])
                    stream.synchronize()
                    graph=torch.npu.NPUGraph()
                    with torch.npu.graph(graph,stream=stream):
                        chain()
                    stream.synchronize()
                    for i in range(3):
                        buf.copy_(inputs[i%2])
                        graph.replay()
                        check(i)
                    # A continuous batch keeps CPU scheduling skew out of rank waits.
                    events=[]
                    for i in range(-8,repeats):
                        buf.copy_(inputs[i%2])
                        a=torch.npu.Event(enable_timing=True)
                        b=torch.npu.Event(enable_timing=True)
                        a.record()
                        graph.replay()
                        b.record()
                        if i>=0:events.append((a,b))
                    stream.synchronize()
                    check(repeats-1)
                    ms=[round(a.elapsed_time(b),6) for a,b in events]
                    buf.copy_(inputs[repeats%2])
                    graph.replay()
                    check(repeats)
                    return graph,ms

                graph,ms=measure(False,True)
                control,compute_ms=measure(True,False)
                spaced,combined_ms=measure(True,True)
                rounded=fp32.bfloat16()
                def floating_check(g):
                    hashes=[]
                    errors=[]
                    mismatches=[]
                    for _ in range(6):
                        buf.copy_(inputs[2])
                        g.replay()
                        result=buf.cpu()
                        assert result.isfinite().all()
                        hashes.append(hashlib.sha256(result.view(torch.int16).numpy().tobytes()).hexdigest())
                        errors.append((result.float()-fp32).abs().max().item())
                        mismatches.append(int((result!=rounded).sum()))
                    return hashes,max(errors),max(mismatches)

                hashes,err,mismatch=floating_check(graph)
                spaced_hashes,spaced_err,spaced_mismatch=floating_check(spaced)
                row=dict(rank=rank,compute_ms=compute_ms,combined_ms=combined_ms,
                         device=torch.npu.get_device_name(rank),env=settings(os.environ),
                         exact_elements=15*ELEMENTS,ms=ms,fp_hashes=hashes,fp_max_abs=err,method=method,
                         fp_ref_mismatches=mismatch,spaced_fp_hashes=spaced_hashes,
                         spaced_fp_max_abs=spaced_err,spaced_fp_ref_mismatches=spaced_mismatch)
                (out/f'{rank}-{method}.json').write_text(json.dumps(row,allow_nan=False))
    finally:
        dist.destroy_process_group()


def summarize(rows, world, repeats, mode):
    if [r['rank'] for r in rows]!=list(range(world)):
        raise ValueError('Missing communication rank')
    for row in rows:
        if (row['env']!=rows[0]['env'] or row['exact_elements']!=15*ELEMENTS or
                not all(len(row[k])==repeats and all(isfinite(v) and v>0 for v in row[k])
                        for k in ('ms','compute_ms','combined_ms')) or
                len(row['fp_hashes'])!=6 or not all(row['fp_hashes'])):
            raise ValueError('Invalid graph replay evidence')
    def slowest(k):
        return [max(v) for v in zip(*(r[k] for r in rows))]
    worst=slowest('ms')
    control=mean(slowest('compute_ms'))
    combined=mean(slowest('combined_ms'))
    hashes=[r['fp_hashes'] for r in rows]
    extra={}
    if any('method' in r for r in rows) or mode in PRECISION[1:]:
        method=METHOD.get(mode,'bf16')
        for r in rows:
            if (r.get('method')!=method or len(r.get('spaced_fp_hashes',[]))!=6 or
                    not all(r['spaced_fp_hashes']) or
                    not all(type(r.get(k)) is int and 0<=r[k]<=ELEMENTS for k in
                            ('fp_ref_mismatches','spaced_fp_ref_mismatches')) or
                    not all(isfinite(r[k]) and r[k]>=0 for k in ('fp_max_abs','spaced_fp_max_abs'))):
                raise ValueError('Invalid precision evidence')
        spaced=[r['spaced_fp_hashes'] for r in rows]
        extra=dict(spaced_fp_replay_stable=all(len(set(v))==1 for v in spaced),
                   spaced_fp_ranks_equal=all(len(set(v))==1 for v in zip(*spaced)),
                   same_result_with_compute=hashes==spaced,
                   fp_ref_mismatches=max(r['fp_ref_mismatches'] for r in rows),
                   spaced_fp_ref_mismatches=max(r['spaced_fp_ref_mismatches'] for r in rows),
                   spaced_fp_max_abs=max(r['spaced_fp_max_abs'] for r in rows))
    return dict(mode=mode,env=rows[0]['env'],world=world,repeats=repeats,reduces=REDUCES,
                compute_ms=control,combined_ms=combined,added_ms=combined-control,
                mean_ms=mean(worst),p50_ms=median(worst),p95_ms=sorted(worst)[ceil(.95*repeats)-1],
                us_per_call=mean(worst)*1000/REDUCES,exact_elements=sum(r['exact_elements'] for r in rows),
                fp_replay_stable=all(len(set(v))==1 for v in hashes),
                fp_ranks_equal=all(len(set(v))==1 for v in zip(*hashes)),
                fp_max_abs=max(r['fp_max_abs'] for r in rows),ranks=rows,**extra)


def check_precision(rows,world=8,repeats=64):
    """Verify both directions of the three-method comparison before use."""
    if tuple(r['mode'] for r in rows)!=PRECISION+PRECISION[::-1]:
        raise ValueError('Expected both directions of the precision comparison')
    ref=rows[0]['env']
    if (ref.get('HCCL_OP_EXPANSION_MODE')!='AIV' or
            str(ref.get('HCCL_DETERMINISTIC')).lower()=='true'):
        raise ValueError('Expected AIV without deterministic HCCL override')
    for r in rows:
        if (r['env']!=ref or 'spaced_fp_ranks_equal' not in r or
                summarize(r['ranks'],world,repeats,r['mode'])!=r):
            raise ValueError('Invalid precision comparison')
    # Each pass starts a new set of workers. Never infer repeatability just
    # from one worker lifetime, or compare hashes from different methods.
    return [len({h for row in (r,peer) for rank in row['ranks']
                 for k in ('fp_hashes','spaced_fp_hashes') for h in rank[k]})==1
            for r,peer in zip(rows,reversed(rows))]


def main():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world',type=int,choices=WORLDS,default=8)
    p.add_argument('--repeats',type=int,default=64)
    p.add_argument('--passes',type=int,choices=(1,2),default=2)
    p.add_argument('--compare',choices=('expansion','deterministic','precision'),default='expansion')
    p.add_argument('--methods',choices=PROBES,nargs='+')
    p.add_argument('--worker',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.world==4 and (a.compare!='expansion' or a.methods not in (None,['bf16'])):
        p.error('Four ranks support the BF16 expansion probe only')
    if not 16<=a.repeats<=512:p.error('Choose 16..512 replays')
    if a.worker is not None:
        return worker(a.worker,a.world,a.repeats,a.methods or ['bf16'])
    if a.methods:p.error('--methods is set by the parent')
    if a.output and a.output.exists():p.error('Choose a new output file')
    modes=['inherit','default' if os.getenv('HCCL_OP_EXPANSION_MODE')=='AIV' else 'aiv']
    if a.compare=='deterministic':
        modes=['inherit','deterministic']
        if settings(configured(modes[0]))==settings(configured(modes[1])):
            raise ValueError('HCCL_DETERMINISTIC is already true. No distinct baseline to measure.')
    if a.compare=='precision':
        modes=list(PRECISION)
        if os.getenv('HCCL_DETERMINISTIC','').lower()=='true':
            raise ValueError('Use the precision probe without HCCL_DETERMINISTIC=true')
    sweeps=[modes] if a.compare=='precision' else [[m] for m in modes]
    if a.passes==2:sweeps+=[seq[::-1] for seq in sweeps[::-1]]
    results=[]
    for sweep in sweeps:
        env=configured(sweep[0])
        methods=[METHOD.get(m,'bf16') for m in sweep]
        print('Starting BF16 graph test',sweep,settings(env),flush=True)
        with tempfile.TemporaryDirectory(prefix='dsv41-comm-') as tmp:
            cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
                 f'--nproc-per-node={a.world}',str(Path(__file__).resolve()),'--world',str(a.world),
                 '--repeats',str(a.repeats),'--worker',tmp,'--methods',*methods]
            subprocess.run(cmd,check=True,env=env)
            for mode,method in zip(sweep,methods):
                rows=[json.loads((Path(tmp)/f'{r}-{method}.json').read_text()) for r in range(a.world)]
                result=summarize(rows,a.world,a.repeats,mode)
                if result['env']!=settings(configured(mode)):
                    raise ValueError('Effective worker settings differ from the requested environment')
                print('HCCL_GRAPH',json.dumps({k:v for k,v in result.items() if k!='ranks'}),flush=True)
                results.append(result)
    if a.compare=='precision' and a.passes==2:
        check_precision(results,a.world,a.repeats)
    if a.output:
        with a.output.open('x') as f:json.dump(results,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
