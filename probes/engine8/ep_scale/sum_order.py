"""Check which BF16 reduction orders reproduce eight-way HCCL on T6 and T5."""
import argparse
from datetime import timedelta
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


def candidates(x):
    a, b, c, d, e, f, g, h = x
    return {
        'adjacent': ((a+b)+(c+d))+((e+f)+(g+h)),
        'halves': ((a+e)+(c+g))+((b+f)+(d+h)),
        'even_odd': ((a+c)+(e+g))+((b+d)+(f+h)),
        'linear': sum(x),
        'fp32': x.float().sum(0).bfloat16(),
    }


def inputs(torch, t):
    # A lone 1 survives if the large terms cancel before meeting it.
    # At 4096, even the smaller adjacent BF16 spacing exceeds 1.
    triples = [(i,j,k) for i,j in combinations(range(8),2)
               for k in range(8) if k not in (i,j)]
    for scale in (4096, 2**26):
        coded = torch.tensor([[scale if r==i else -scale if r==j else int(r==k)
                              for i,j,k in triples] for r in range(8)], dtype=torch.bfloat16)
        yield str(scale), coded.repeat(1, t*5120//len(triples)+1)[:, :t*5120].reshape(8,t,5120)
    for seed in (707, 1711, 3723):
        x = torch.randn(8,t,5120,generator=torch.Generator().manual_seed(seed+t))
        yield f'random{seed}', x.bfloat16()


def worker(out):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    r = int(os.environ['LOCAL_RANK'])
    if (torch.npu.device_count()!=8 or os.environ.get('HCCL_DETERMINISTIC')!='true'
            or os.environ.get('HCCL_OP_EXPANSION_MODE')):
        raise RuntimeError('Expected eight devices, deterministic native sum')
    torch.npu.set_device(r)
    torch.set_num_threads(1)
    dist.init_process_group('hccl', timeout=timedelta(seconds=80))
    try:
        if dist.get_rank()!=r or dist.get_world_size()!=8:
            raise RuntimeError('Unexpected group')
        s = torch.npu.Stream()
        torch.npu.set_stream(s)
        data = {}
        for t in (6,5):
            a = torch.zeros((t,5120), dtype=torch.bfloat16, device='npu')
            for _ in range(3):
                dist.all_reduce(a)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=s):
                dist.all_reduce(a)
            row = {}
            for key, x in inputs(torch,t):
                a.copy_(x[r])
                graph.replay()
                ref = a.cpu().view(torch.int16)
                a.copy_(x[r])
                graph.replay()
                repeat = a.cpu().view(torch.int16)
                row[key] = dict(sha=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
                    replay=int((ref!=repeat).sum()),
                    diff={k:int((ref!=v.view(torch.int16)).sum()) for k,v in candidates(x).items()})
            data[str(t)] = row
        (out/f'rank{r}.json').write_text(json.dumps(data))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def summarize(rows):
    if len(rows)!=8:
        raise ValueError('Expected eight ranks')
    result = {}
    for t in ('6','5'):
        keys = ['4096','67108864','random707','random1711','random3723']
        if any(set(row[t])!=set(keys) for row in rows):
            raise ValueError('Missing input')
        result[t] = dict(
            equal=all(row[t]==rows[0][t] for row in rows),
            replay_max=max(row[t][k]['replay'] for row in rows for k in keys),
            worst_rank_diff={k:{name:max(row[t][k]['diff'][name] for row in rows)
                                for name in ('adjacent','halves','even_odd','linear','fp32')}
                             for k in keys})
    return result


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'deploy/ascend'))
    import host
    from weights import require
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--devices',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--docker',default='docker')
    p.add_argument('--runtime',choices=['manual','ascend','auto'],default='auto')
    a=p.parse_args()
    plan=json.loads((a.reference/'plan.json').read_text())
    image=plan['image_id']
    require(subprocess.check_output([a.docker,'image','inspect','--format','{{.Id}}',image],
                                    text=True).strip()==image,'Image missing')
    ids=host.devices(a.devices,8)
    flags=host.runtime_flags(a,ids)
    name='ep-order-'+uuid.uuid4().hex[:12]
    dest=a.output.resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    cmd=[a.docker,'run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
         '--ulimit','memlock=-1:-1','--init',*flags,'-e','OMP_NUM_THREADS=1',
         '-e','HCCL_BUFFSIZE=256','-e','HCCL_DETERMINISTIC=true','-e','TASK_QUEUE_ENABLE=0',
         '-v',str(Path(__file__).resolve())+':/test/sum_order.py:ro',
         '-v',str(dest)+':/out:rw',image,'python3','-B','-u','-m','torch.distributed.run',
         '--standalone','--nnodes=1','--nproc-per-node=8','/test/sum_order.py','--worker']
    with (dest/'engine.log').open('x') as log:
        try:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=480)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
            raise
    report = summarize([json.loads((dest/f'rank{i}.json').read_text()) for i in range(8)])
    (dest/'order.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:
        worker(Path('/out'))
    else:
        main()
