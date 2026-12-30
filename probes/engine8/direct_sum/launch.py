"""One isolated eight-rank BF16 push/reduce microbenchmark, no model or weights."""
from pathlib import Path
import argparse
import json
import math
import statistics
import subprocess
import sys
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'deploy/ascend'))
import host
from weights import require


def report(rows):
    shapes = [(p,t) for p in (16,20) for t in (6,5)]
    require(len(rows)==8 and all([(x['parts'],x['rows']) for x in rank]==shapes
                                  for rank in rows), 'Need all ranks and shapes')
    results = []
    for i,(parts,t) in enumerate(shapes):
        values = []
        for rank in rows:
            samples = rank[i]['us']
            require(rank[i]['kind']==1 and len(samples)==32 and
                    all(math.isfinite(x) and x>0 for x in samples), 'Invalid device timing')
            values.append(statistics.median(samples))
        results.append(dict(lanes=parts,tokens=t,rank_median_us=round(statistics.median(values),4),
                            slowest_median_us=round(max(values),4)))
    return dict(checked_replays=8,sums_per_graph=88,results=results)


def main():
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
    name='ep-sum-'+uuid.uuid4().hex[:12]
    dest=a.output.resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    cmd=[a.docker,'run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
         '--ulimit','memlock=-1:-1','--init',*flags,'-e','OMP_NUM_THREADS=1',
         '-e','HCCL_BUFFSIZE=256','-e','HCCL_DETERMINISTIC=true','-e','TASK_QUEUE_ENABLE=0',
         '-v',str(Path(__file__).resolve().parent)+':/test:ro',
         '-v',str(dest)+':/out:rw',image,'bash','/test/build.sh']
    with (dest/'engine.log').open('x') as log:
        try:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=480)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
            raise
    result = report([json.loads((dest/'samples'/f'r{i}.json').read_text()) for i in range(8)])
    (dest/'direct.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
