"""Measure rank-distinct BF16 reductions with deterministic mode kept on."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'deploy/ascend'))
import host
from comm910 import summarize
from weights import require


def report(rows):
    require([x['mode'] for x in rows]==['inherit','aiv','aiv','inherit'],'Invalid sweep')
    for row in rows:
        require(summarize(row['ranks'],8,64,row['mode'])==row,'Invalid rank evidence')
        require(row['env']['HCCL_DETERMINISTIC']=='true' and
                row['env']['HCCL_OP_EXPANSION_MODE']==('AIV' if row['mode']=='aiv' else None),
                'Unexpected HCCL environment')
    def digests(indices):
        return {h for i in indices for r in rows[i]['ranks']
                for k in ('fp_hashes','spaced_fp_hashes') for h in r[k]}
    ref,trial=digests((0,3)),digests((1,2))
    keys=('mode','mean_ms','added_ms','fp_replay_stable','fp_ranks_equal',
          'spaced_fp_replay_stable','spaced_fp_ranks_equal','same_result_with_compute',
          'fp_ref_mismatches','spaced_fp_ref_mismatches','fp_max_abs','spaced_fp_max_abs')
    return dict(arms=[{k:row[k] for k in keys} for row in rows],
                unique_reference=len(ref),unique_aiv=len(trial),identical=len(ref)==1 and ref==trial)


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
    name='ep-precision-'+uuid.uuid4().hex[:12]
    dest=a.output.resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    cmd=[a.docker,'run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
         '--ulimit','memlock=-1:-1','--init',*flags,'-e','OMP_NUM_THREADS=1',
         '-e','HCCL_BUFFSIZE=256','-e','HCCL_DETERMINISTIC=true','-e','TASK_QUEUE_ENABLE=0',
         '-v',str(host.ROOT/'deploy/ascend/comm910.py')+':/test/comm910.py:ro',
         '-v',str(dest)+':/out:rw',image,'python3','-B','-u','/test/comm910.py',
         '--compare','expansion','--world','8','--output','/out/comm.json']
    with (dest/'engine.log').open('x') as log:
        try:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=480)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
            raise
    result=report(json.loads((dest/'comm.json').read_text()))
    (dest/'precision.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
