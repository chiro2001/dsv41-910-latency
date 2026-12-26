"""Standalone, model-free BF16 graph replay for the T6/T5 AllReduce sizes."""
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

SHAPES = ((81,6,5120),(7,5,5120))
ELEMENTS = sum(n*t*w for n,t,w in SHAPES)
REDUCES = sum(n for n,_,_ in SHAPES)


def settings(env):
    return {k:env.get(k) for k in ('HCCL_OP_EXPANSION_MODE','HCCL_DETERMINISTIC','HCCL_BUFFSIZE')}


def configured(mode):
    env=os.environ.copy()
    if mode=='default':
        env.pop('HCCL_OP_EXPANSION_MODE',None)
    elif mode=='aiv':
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


def worker(out, world, repeats):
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

            def measure(spaced,reduce):
                def chain():
                    for x in views:
                        if spaced:
                            tmp=scratch[:x.size(0)]
                            torch.mm(x,eye,out=tmp)
                            torch.mm(tmp,eye,out=x)
                        if reduce:
                            dist.all_reduce(x,op=dist.ReduceOp.SUM)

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
            hashes=[]
            errors=[]
            for _ in range(6):
                buf.copy_(inputs[2])
                graph.replay()
                result=buf.cpu()
                assert result.isfinite().all()
                hashes.append(hashlib.sha256(result.view(torch.int16).numpy().tobytes()).hexdigest())
                errors.append((result.float()-fp32).abs().max().item())
            control,compute_ms=measure(True,False)
            spaced,combined_ms=measure(True,True)
        row=dict(rank=rank,compute_ms=compute_ms,combined_ms=combined_ms,device=torch.npu.get_device_name(rank),env=settings(os.environ),
                 exact_elements=15*ELEMENTS,ms=ms,fp_hashes=hashes,fp_max_abs=max(errors))
        (out/f'{rank}.json').write_text(json.dumps(row,allow_nan=False))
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
    return dict(mode=mode,env=rows[0]['env'],world=world,repeats=repeats,reduces=REDUCES,
                compute_ms=control,combined_ms=combined,added_ms=combined-control,
                mean_ms=mean(worst),p50_ms=median(worst),p95_ms=sorted(worst)[ceil(.95*repeats)-1],
                us_per_call=mean(worst)*1000/REDUCES,exact_elements=sum(r['exact_elements'] for r in rows),
                fp_replay_stable=all(len(set(v))==1 for v in hashes),
                fp_ranks_equal=all(len(set(v))==1 for v in zip(*hashes)),
                fp_max_abs=max(r['fp_max_abs'] for r in rows),ranks=rows)


def main():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world',type=int,choices=(2,8),default=8)
    p.add_argument('--repeats',type=int,default=64)
    p.add_argument('--passes',type=int,choices=(1,2),default=2)
    p.add_argument('--compare',choices=('expansion','deterministic'),default='expansion')
    p.add_argument('--worker',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not 16<=a.repeats<=512:p.error('Choose 16..512 replays')
    if a.worker is not None:
        return worker(a.worker,a.world,a.repeats)
    if a.output and a.output.exists():p.error('Choose a new output file')
    modes=['inherit','default' if os.getenv('HCCL_OP_EXPANSION_MODE')=='AIV' else 'aiv']
    if a.compare=='deterministic':
        modes=['inherit','deterministic']
        if settings(configured(modes[0]))==settings(configured(modes[1])):
            raise ValueError('HCCL_DETERMINISTIC is already true. No distinct baseline to measure.')
    if a.passes==2:modes+=modes[::-1]
    results=[]
    for mode in modes:
        print('Starting BF16 graph test',mode,settings(configured(mode)),flush=True)
        with tempfile.TemporaryDirectory(prefix='dsv41-comm-') as tmp:
            cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
                 f'--nproc-per-node={a.world}',str(Path(__file__).resolve()),'--world',str(a.world),
                 '--repeats',str(a.repeats),'--worker',tmp]
            subprocess.run(cmd,check=True,env=configured(mode))
            rows=[json.loads((Path(tmp)/f'{r}.json').read_text()) for r in range(a.world)]
        result=summarize(rows,a.world,a.repeats,mode)
        if result['env']!=settings(configured(mode)):
            raise ValueError('Effective worker settings differ from the requested environment')
        print('HCCL_GRAPH',json.dumps({k:v for k,v in result.items() if k!='ranks'}),flush=True)
        results.append(result)
    if a.output:
        with a.output.open('x') as f:json.dump(results,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
