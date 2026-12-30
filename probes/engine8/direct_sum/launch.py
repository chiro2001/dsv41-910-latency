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


def report(rows, sweep=False, isolate=None):
    shapes = [(p,t) for p in (16,20) for t in (6,5)]
    if isolate is not None:
        require(isolate in (5,6) and not sweep, 'Invalid single shape')
        shapes = [(16,isolate)]
    batches = (1, 7, 4, 2) if sweep else (1,)
    if sweep:
        shapes.append((24,6))
    expected = [k for k in batches for _ in shapes]
    shapes *= len(batches)
    require(len(rows)==8 and all([(x['parts'],x['rows']) for x in rank]==shapes
                                  for rank in rows), 'Need all ranks and shapes')
    results = []
    for i,(parts,t) in enumerate(shapes):
        values = []
        for rank in rows:
            samples = rank[i]['us']
            require(rank[i]['kind']==expected[i] and len(samples)==32 and
                    all(math.isfinite(x) and x>0 for x in samples), 'Invalid device timing')
            values.append(statistics.median(samples))
        results.append(dict(lanes=parts,tokens=t,rank_median_us=round(statistics.median(values),4),
                            slowest_median_us=round(max(values),4)))
        if sweep:
            results[-1]["batch"] = expected[i]
    return dict(checked_replays=8,sums_per_graph=88,results=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--devices',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--docker',default='docker')
    p.add_argument('--runtime',choices=['manual','ascend','auto'],default='auto')
    p.add_argument('--sweep-groups', action='store_true',
                   help='A3 only. Compare notification group sizes with no model load')
    p.add_argument('--prime-entry', action='store_true',
                   help='Prime the local kernel entry and inspect first-round markers on timeout')
    p.add_argument('--graph-poll', action='store_true',
                   help='Use the bounded engine poll limit with --prime-entry')
    p.add_argument('--isolate', type=int, choices=(5,6),
                   help='Run only one 16-lane token shape and report stage progress')
    a=p.parse_args()
    require(not a.isolate or a.prime_entry, '--isolate requires --prime-entry')
    require(not a.graph_poll or a.prime_entry, '--graph-poll requires --prime-entry')
    require(not (a.prime_entry and a.sweep_groups), 'Use a single diagnostic at a time')
    plan=json.loads((a.reference/'plan.json').read_text())
    require(not a.sweep_groups or plan.get('soc')=='a3', 'Group sweep requires A3')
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
         '-e',f'LX_DIRECT_ISOLATE={a.isolate or 0}',
         '-e',f'LX_GRAPH_POLL={int(a.graph_poll)}',
         '-e',f'LX_PRIME_ENTRY={int(a.prime_entry)}',
         '-e',f'LX_SWEEP_GROUPS={int(a.sweep_groups)}',
         '-v',str(Path(__file__).resolve().parent)+':/test:ro',
         '-v',str(dest)+':/out:rw',image,'bash','/test/build.sh']
    with (dest/'engine.log').open('x') as log:
        try:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=480)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
            raise
    result = report([json.loads((dest/'samples'/f'r{i}.json').read_text()) for i in range(8)], sweep=a.sweep_groups, isolate=a.isolate)
    if a.prime_entry:
        result.update(primed=True, poll_limit=1200000 if a.graph_poll else 60000)
    (dest/'direct.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
