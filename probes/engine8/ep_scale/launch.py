"""Offline replay on one group, from a completed stagger/stagger20 benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
from statistics import median
from math import isfinite

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'deploy/ascend'))
import host
from weights import require


def summarize(folder):
    ranks=[json.loads(path.read_text()) for path in sorted(folder.glob('r[0-9]*.json'))]
    n=len(ranks)
    require(n in (1,2,4,8) and [r['rank'] for r in ranks]==list(range(n)),'Incomplete ranks')
    require(all(r['world']==n and r['step']==ranks[0]['step'] and r.get('grid',24)==ranks[0].get('grid',24)
                for r in ranks),'Incompatible replay configuration')
    cases=[r['cases'] for r in ranks]
    keys=['clone','fixed','owners','even']
    if n>1:keys += [k+'_ar' for k in keys]
    required=set(keys)|{k+'2' for k in keys if k=='fixed' or k.endswith('_ar')}
    count=len(cases[0]['fixed']['ms'])
    require(count>0 and all(set(row)==required and all(len(v['ms'])==count
            and all(isfinite(x) and x>0 for x in v['ms']) for v in row.values()) for row in cases),
            'Incomplete samples')
    result={'world':n,'grid':ranks[0].get('grid',24),'step':ranks[0]['step'],'samples_per_pass':count}
    for k in keys:
        samples=[row[k]['ms']+row.get(k+'2',{'ms':[]})['ms'] for row in cases]
        medians=[median(x) for x in samples]
        result[k]={'rank0_ms':round(medians[0],4),'slowest_median_ms':round(max(medians),4)}
        if k in ('owners','even','fixed'):
            layer_counts=[row[k]['active'] for row in cases]
            require(all(len(row)==43 for row in layer_counts),'Missing layer counts')
            result[k].update(active=sum(map(sum,layer_counts)),layer_max_sum=sum(map(max,zip(*layer_counts))))
    require(result['owners']['active']==result['even']['active'],'Expert count changed')
    return result


def run(a):
    plan=json.loads((a.reference/'plan.json').read_text())
    ep=plan['ep_prefetch']
    grid=int(plan['kernel_cores'])
    require((plan['soc'],grid,ep['plan']) in (('a2',20,'stagger20'),('a3',24,'stagger'))
            and plan['weights']=='dummy' and plan['hccl_mode']=='deterministic'
            and plan['profiles']==[host.TAIL_EP],'Expected a deterministic stagger run')
    image=plan['image_id']
    require(subprocess.check_output([a.docker,'image','inspect','--format','{{.Id}}',image],
                                    text=True).strip()==image,'Incorrect image')
    lib=a.reference/'ep-prefetch/libep8_cross.so'
    require(not lib.is_symlink() and hashlib.sha256(lib.read_bytes()).hexdigest()==ep['library_sha256'],
            'W4A8 library changed')
    n=len(a.devices.split(','))
    require(n in (1,2,4,8),'Expected 1/2/4/8 DIEs')
    ids=host.devices(a.devices,n)
    flags=host.runtime_flags(a,ids)
    if a.aiv:
        require(n>1,'AIV control requires multiple ranks')
        flags+=['-e','HCCL_OP_EXPANSION_MODE=AIV']
    target='ep20' if grid==20 else 'ep8'
    folder='/opt/dsv41/probes/w4a8/'
    name='ep-scale-'+uuid.uuid4().hex[:12]
    dest=a.output
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    cmd=[a.docker,'run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
         '--ulimit','memlock=-1:-1','--init',*flags,'-e','OMP_NUM_THREADS=1',
         '-e','HCCL_BUFFSIZE=256','-e','HCCL_DETERMINISTIC=true','-e','TASK_QUEUE_ENABLE=0',
         '-v',str(HERE/'replay.py')+':/test/replay.py:ro',
         '-v',str(HERE.parents[1]/'w4a8/routes.npz')+':/test/routes.npz:ro',
         '-v',str(lib)+':'+folder+'lib'+target+'.so:ro','-v',str(dest)+':/out:rw',image,
         'python3','-B','-m','torch.distributed.run','--standalone','--nproc-per-node='+str(n),
         '/test/replay.py','--routes','/test/routes.npz','--binding',folder+target+'_op.so',
         '--out','/out','--grid',str(grid),'--step',str(a.step)]
    with (dest/'engine.log').open('x') as log:
        try:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
            raise
    data=summarize(dest)
    data['requested_expansion']='AIV' if a.aiv else 'inherit'
    (dest/'scale.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--devices',required=True)
    p.add_argument('--step',type=int,default=0)
    p.add_argument('--aiv',action='store_true',help='Request AIV expansion, keep deterministic flag')
    p.add_argument('--docker',default='docker')
    p.add_argument('--runtime',choices=['manual','ascend','auto'],default='auto')
    args=p.parse_args()
    args.reference=args.reference.resolve()
    args.output=args.output.resolve()
    run(args)
