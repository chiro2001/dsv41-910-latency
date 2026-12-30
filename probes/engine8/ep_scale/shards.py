"""Replay a checked A3 stagger+D84+sparse6 configuration on 1, 2 or 4 DIEs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'deploy/ascend'))
import host
from b3_compare import EXTRA
from weights import dummy_snapshot,require


def mounts(a):
    # Use the same five libraries as the full engine. Check their bytes before launch.
    plan=json.loads((a.reference/'plan.json').read_text())
    ep=plan['ep_prefetch']
    require(plan['soc']=='a3' and plan['weights']=='dummy' and plan['a3_ep_allgather']
            and plan['hccl_mode']=='deterministic' and plan['sum_method']=='native'
            and plan['profiles']==[host.TAIL_EP] and ep['plan']=='stagger',
            'Expected A3 EP8 dummy baseline with stagger')
    libs={'libep8_cross.so':('probes/w4a8/libep8.so',ep['library_sha256']),
          'libprefix.so':('qkv/build/libprefix.so',ep['sparse6_sha256'])}
    for name in host.SHARED_D84_LIBS:
        libs[name]=('d84/'+name,ep['d84_libraries'][name])
    args=['-e','DSV41_EP_SHARED_D84=1','-e','DSV41_SCALE_A3=1']
    for name,(target,sha) in libs.items():
        lib=a.reference/'ep-prefetch'/name
        require(not lib.is_symlink() and hashlib.sha256(lib.read_bytes()).hexdigest()==sha,
                'Missing or mismatched candidate '+name)
        args+=['-v',str(lib)+':/opt/dsv41/'+target+':ro']
    for f in (*EXTRA,'runner/share8.py'):
        args+=['-v',str(ROOT/f)+':/opt/dsv41/'+f+':ro']
    return plan,args


def run(a):
    ids=a.devices.split(',')
    n=len(ids)
    require(n in (1,2,4) and len(set(ids))==n and all(i.isdecimal() for i in ids),'Select 1, 2 or 4 distinct DIEs')
    plan,extras=mounts(a)
    image=plan['image_id']
    require(subprocess.check_output([a.docker,'image','inspect','--format','{{.Id}}',image],
                                    text=True).strip()==image,'Image missing')
    volume=host.triton_volume('a3',image)
    flags=host.runtime_flags(a,ids)+host.prepare_overlay()
    name='ep-scale-'+uuid.uuid4().hex[:12]
    dest=a.output
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as td:
        require(dummy_snapshot(a.model,Path(td))==plan['checkpoint'],'Metadata differs')
        options=['--profile',host.TAIL_EP,'--kernel-cores','24','--tokens',str(a.tokens),
                 '--repeat',str(a.repeat),'--hccl-mode','deterministic','--prepare-t6','compare',
                 '--prepare-cpu','--prepare-events']
        cmd=[a.docker,'run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
             '--ulimit','memlock=-1:-1','--init',*flags,*extras,
             '-v',td+':/weights:ro','-v',str(dest)+':/results:rw',
             '-v',volume+':/opt/dsv41/cache/triton:rw','-e','DSV41_TRITON_VOLUME=1',
             image,'bash','/opt/dsv41/deploy/ascend/inside.sh','shard-prepare',str(n),*options]
        with (dest/'engine.log').open('x') as log:
            try:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
            except (KeyboardInterrupt,subprocess.TimeoutExpired):
                subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
                raise
    details=json.loads((dest/'canary.json').read_text())['details']
    require(sorted(t['rank'] for t in details)==list(range(n)),'Missing ranks')
    for t in details:
        hooks=t['hooks']
        require(hooks['share8'].get('d84_t6')==40 and not hooks['paged910'].get('rejected')
                and hooks['paged910']['gathers']==8 and hooks['paged910']['reused']==30,
                'Missing D84 or sparse coverage')
    print('SHARD_READY',n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('output','reference','model'):
        p.add_argument('--'+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--devices',required=True)
    p.add_argument('--docker',default='docker')
    p.add_argument('--runtime',choices=['manual','ascend','auto'],default='auto')
    p.add_argument('--tokens',type=int,default=128)
    p.add_argument('--repeat',type=int,default=2)
    run(p.parse_args())
