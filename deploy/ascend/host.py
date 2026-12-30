"""Eight-rank checkpoint validation and dummy performance screens. Python 3.9+."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid

import build910
from comm910 import WORLDS
import micro910
from quick910 import CHAIN_MODES
from placement910 import node_plan, engram_plan
from weights import dummy_snapshot, validate
from report import (PROFILES, NZ_PROFILES, NZ_DRAFT, STREAM_PROFILES, AUX_PROFILES, ADD_TP, ADD_DQ, ADD_EP,
                    REUSE_DQ, CORE_DQ, CORE_EP, OVERLAP_EP, OVERLAP_DQ, TAIL_EP, TAIL_DQ, TAIL_PROFILES,
                    TP_OVERLAP, EP_OVERLAP, EP_GRIDS, CORE_PROFILES, REUSE_PROFILES,
                    W8_PROFILES, WKV_PROFILES, BOUNDARY_PROFILES, PAGED_PROFILES, DUAL_PROFILES, SPARSE_PROFILES, INVERSE_PROFILES, ADD_PROFILES)
from board import classify, detect

ROOT=Path(__file__).resolve().parents[2]
VERSION='v0.35.0rc1'


SUITES = ('ep8','tp8','both','core','core-ep','adaptive','overlap-ep','overlap-tp','tail','tail-ep','tail-tp','layout','first-ep')


def suite_profiles(suite, k=None):
    """Build with dual quantization available, then select by the real W2 probe."""
    if k not in (None, 288, 320) or suite not in SUITES:
        raise ValueError('Invalid suite or W2 width')
    if suite=='first-ep':
        return [OVERLAP_EP,'native-ep']
    if suite=='layout':
        # Two observations only. K288 cannot run the K320 dual-quant kernels.
        return [ADD_TP if k==288 else TAIL_DQ,TAIL_EP]
    if suite=='tail':
        return suite_profiles('tail-ep', k) + suite_profiles('tail-tp', k)
    if suite=='tail-tp':
        return ['native','fast-qb',ADD_TP] if k==288 else ['native',OVERLAP_DQ,TAIL_DQ]
    if suite=='tail-ep':
        return ['native-ep',OVERLAP_EP,TAIL_EP]
    if suite=='overlap-tp':
        return ['native','fast-qb',ADD_TP] if k==288 else ['native','fast-qb',CORE_DQ,OVERLAP_DQ]
    if suite=='overlap-ep':
        return ['native-ep','fast-qb-ep',CORE_EP,OVERLAP_EP]
    if suite=='core-ep':
        return ['native-ep','fast-qb-ep',ADD_EP,CORE_EP]
    if suite=='adaptive':
        return ['native-ep','fast-qb-ep',CORE_EP,'native','fast-qb',ADD_TP if k==288 else CORE_DQ]
    if suite=='core':
        return ['native','fast-qb',ADD_TP] if k==288 else ['native','fast-qb',REUSE_DQ,CORE_DQ]
    groups=[]
    if suite in ('ep8','both'):
        groups.extend(('native-ep','fast-qb-ep',ADD_EP))
    if suite in ('tp8','both'):
        groups.extend(('native','fast-qb',ADD_TP if k==288 else ADD_DQ))
    return groups


def capture(cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()


def choose_base(soc,custom,version):
    if custom:
        if custom.startswith('-') or any(c.isspace() for c in custom):raise ValueError('Invalid base image')
        if 'nightly' in custom.lower():raise ValueError('Use a tagged 0.35 release image')
        if re.search(r'/vllm-ascend:v[0-9]',custom):
            tag=custom.rsplit('/',1)[-1]
            got='a3' if '-a3' in tag else 'a2'
            if got!=soc or '-a5' in tag or '-310p' in tag:
                raise ValueError('Wrong base image for '+soc)
        return custom
    if version in ('0.35','v0.35'):version=VERSION
    if version and version[0].isdigit():version='v'+version
    if not re.fullmatch(r'v\d+\.\d+\.\d+(?:rc\d+|\.post\d+)?',version):
        raise ValueError('Use a tagged release, e.g. v0.35.0rc1')
    return 'quay.io/ascend/vllm-ascend:'+version+('-a3' if soc=='a3' else '')+'-openeuler'


def devices(value, count=8):
    ids=value.split(',')
    if len(ids)!=count or len(set(ids))!=count or not all(re.fullmatch(r'0|[1-9][0-9]*',x) for x in ids):
        raise ValueError(f'Expected exactly {count} distinct nonnegative device IDs')
    return ids


def context(dst, nz8=False, stream_ep=False, share8=False, boundary=False, paged=False, dual=False, reuse=False, core=False, micro=None, chain=False):
    # Do not send weights, unrelated untracked files, logs or credentials to Docker.
    files=['LICENSE','env/base.sh','moe/vendor.sh','runner/trace910.py','runner/slot910.py',
           'runner/kv910.py','runner/qkv910.py','runner/wo910.py','runner/w2pad910.py','runner/cores910.py',
           'runner/meta910.py','runner/engram910.py','runner/scan910.py','runner/dynamic910.py','runner/short910.py',
           'probes/w4a8/wogen.py','attention/woa910.asc','deploy/ascend/Dockerfile','deploy/ascend/inside.sh','deploy/ascend/build910.py',
           'deploy/ascend/board.py','deploy/ascend/engine.py','deploy/ascend/hccl.py','deploy/ascend/weights.py','deploy/ascend/report.py','deploy/ascend/diagnostics.py',
           'deploy/ascend/operators.py','deploy/ascend/rank_trace.py','deploy/ascend/route_data.py','runner/routes910.py','deploy/ascend/stages910.py','deploy/ascend/comm910.py','deploy/ascend/quick910.py','runner/ranksum910.py','runner/reduce910.py']
    files.extend(['runner/prepare910.py','runner/prepare_input910.py','runner/prepare_graph910.py','runner/prepare_fused910.py','runner/prepare_joined910.py','runner/prepare_single910.py',
                 'runner/prepare_lookup910.py','runner/compile910.py','deploy/ascend/prepare_pair.py',
                 'deploy/ascend/ep_skew.py'])
    files.append('deploy/ascend/hostpath910.py')
    files.append('deploy/ascend/placement910.py')
    files.append('deploy/ascend/cross910.py')
    if chain:
        files.extend(['probes/w4a8/routes.npz','deploy/ascend/chain910.py'])
    for directory,names in (
        ('mhc','__init__.py adapter.py mhc910.py build.sh csrc/binding.cpp csrc/mhc910.asc'),
        ('mhc/exact','__init__.py prepare.py binding.cpp build.sh experiment.asc cube.h vector.h'),
        ('mhc/exact/fast','__init__.py adapter.py build.sh kernel.asc vector.h'),
        ('qkv','__init__.py build.sh binding.cpp packed.asc qb8.asc check_query.py build_wo8.sh wo8_binding.cpp check_wo8.py'),
    ):
        files.extend(directory+'/'+name for name in names.split())
    if nz8:
        files.extend(['runner/nz8910.py', 'probes/pypto910/s4.hpp',
                      'moe/a3_stream.asc', 'moe/a3_vector.asc', 'moe/a3_nibbles.h'])
        files.extend('probes/w4a8/'+x for x in (
            'nz8gen.py nz8build.sh nz8worker.sh nz8_binding.cpp nz5gen.py nz5build.sh p1vec.py flatend.asc '
            'gate_split.h token_down.asc s4tiles.hpp').split())
    if stream_ep:
        files.extend(['runner/ep8910.py','moe/a3_kernels.asc','moe/a3_stream.asc',
                      'moe/a3_vector.asc','moe/a3_nibbles.h'])
        files.extend('probes/w4a8/'+x for x in
                     ('ep8gen.py','ep8build.sh','ep8end.asc','ep8_binding.cpp','nz8worker.sh'))
    if share8:
        files.extend(['runner/share8.py','runner/engram_tp8.py','runner/wkv_layout.py',
                      'qkv/share8_binding.cpp','qkv/build_share8.sh',
                      'probes/w4a8/sharebuild.sh','probes/w4a8/sharegen.py'])
    if boundary:
        files.extend(['runner/boundary910.py','qkv/boundary_binding.cpp','qkv/build_boundary.sh',
                      'mhc/quant/quant.h','probes/w4a8/mix.asc','probes/w4a8/gate.asc'])
    if paged:
        files.extend(['runner/paged910.py','runner/paged_reference.py','deploy/ascend/paged_check.py',
                      'qkv/paged_binding.cpp','qkv/build_paged.sh',
                      'probes/w4a8/shortkv.asc','probes/w4a8/paged_prefix.h','probes/w4a8/prefix_gather.h'])
    if dual:
        files.extend('probes/w4a8/'+x for x in
                     ('dualgen.py','dualbuild.sh','splitgen.py','gate_split.h'))
    if reuse:
        if not (paged and boundary and share8 and (stream_ep or (dual and nz8))):
            raise ValueError('Reuse requires the EP8 stream or the TP8 dual graph and NZ experts')
        files.extend(['runner/c2meta910.py','runner/bias910.py','probes/w4a8/rollgen.py'])
        if dual and nz8:
            files.extend(['probes/w4a8/nz_resident.asc','probes/w4a8/nz_resident_build.sh'])
    if core:
        if not reuse:raise ValueError('Core grid requires the reuse profile')
        files.append('runner/tail910.py')
        if dual and nz8:
            files.extend(['probes/w4a8/core20gen.py','probes/w4a8/core20build.sh'])
    if micro:
        if micro not in micro910.SUITES:
            raise ValueError('Unknown single-device test suite')
        files.append('deploy/ascend/micro910.py')
        if micro=='tail':
            files.extend(['runner/tail910.py','probes/engine8/tail_check.py'])
        else:
            files.extend(['moe/__init__.py','moe/fast_moe.py'])
        if micro=='shared':
            files.append('probes/w4a8/share_limited.py')
        if micro in ('sharepair','eppair'):
            files.extend('probes/engine8/shared_down/'+name for name in
                         ('pair.py','up.asc','down.asc','binding.cpp','pair_build.sh'))
        if micro in micro910.ROUTED:
            files.extend(['probes/w4a8/micro_experts.py','probes/w4a8/routes.npz'])
            if micro in micro910.EP_SUITES:
                files.extend(['probes/w4a8/check_epworker.py','probes/w4a8/ep_rank.py'])
            else:
                files.extend('probes/w4a8/'+name for name in
                             ('check_nzworker.py','nzcheck.py','core20build.sh','core20gen.py','nz_resident.asc'))
    files=list(dict.fromkeys(files))
    for name in files:
        src=ROOT/name
        if src.is_symlink() or not src.resolve().is_relative_to(ROOT):raise ValueError(name)
        (dst/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst/name)
    return sorted(files)


def revision():
    try:
        sha=capture(['git','-C',str(ROOT),'rev-parse','HEAD'])
        return sha+('-dirty' if capture(['git','-C',str(ROOT),'status','--porcelain']) else '')
    except (OSError,subprocess.CalledProcessError):return 'unversioned'


def build(a,base,rev):
    with tempfile.TemporaryDirectory(prefix='dsv41-build-') as d:
        context(Path(d), a.nz8, a.stream_ep, a.share8, a.boundary, a.paged, a.dual, a.reuse, a.core)
        cmd=[a.docker,'build','-f',d+'/deploy/ascend/Dockerfile','-t',a.image,
             '--build-arg','BASE_IMAGE='+base,'--build-arg','SOC='+a.soc,'--build-arg','REVISION='+rev,
             '--build-arg','BUILD_JOBS='+str(a.build_jobs),
             '--build-arg','KERNELS='+str(int(a.build_fast)),'--build-arg','NZ8='+str(int(a.nz8)),
             '--build-arg','NZ5='+str(int(a.nz5)),'--build-arg','STREAM_EP='+str(int(a.stream_ep)),
             '--build-arg','SHARE8='+str(int(a.share8)),'--build-arg','BOUNDARY='+str(int(a.boundary)),
             '--build-arg','PAGED='+str(int(a.paged)),'--build-arg','DUAL='+str(int(a.dual)),
             '--build-arg','REUSE='+str(int(a.reuse)),'--build-arg','CORE='+str(int(a.core))]
        if a.offline:
            subprocess.run([a.docker,'image','inspect',base],stdout=subprocess.DEVNULL,check=True)
            cmd+=['--pull=false','--network=none']
        else:cmd.append('--pull')
        subprocess.run(cmd+[d],check=True)


def runtime_flags(a,ids):
    mode=a.runtime
    if mode=='auto':
        info=json.loads(capture([a.docker,'info','--format','{{json .Runtimes}}']))
        mode='ascend' if 'ascend' in info else 'manual'
    flags=[]
    if mode=='ascend':
        flags+=['--runtime=ascend','-e','ASCEND_VISIBLE_DEVICES='+','.join(ids)]
    else:
        paths=['/dev/davinci'+i for i in ids]+['/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']
        for p in paths:
            if not Path(p).is_char_device():raise ValueError('Missing device '+p)
            flags+=['--device',p]
        for p in ['/usr/local/Ascend/driver','/usr/local/dcmi','/usr/local/bin/npu-smi',
                  '/etc/ascend_install.info','/etc/hccn.conf']:
            if Path(p).exists():flags+=['-v',p+':'+p+':ro']
        flags+=['-e','ASCEND_RT_VISIBLE_DEVICES='+','.join(ids)]
    return flags


def standalone(a, base):
    """Single-device probes are offline. Only paged-check can read a checkpoint."""
    name = 'dsv41-' + a.action + '-' + uuid.uuid4().hex[:12]
    micro=a.micro_suite if a.action=='micro' else None
    parameters=[]
    labels=None
    if micro and a.micro_routes:
        samples=max(64,a.micro_samples) if a.micro_promote else a.micro_samples
        labels=micro910.select_routes(a.micro_routes,a.micro_length,samples)
        parameters+=['--routes']
    if a.action in ('wo-check','paged-check','micro'):
        ids=[a.devices] if ',' not in a.devices else devices(a.devices)[:1]
        if not re.fullmatch(r'0|[1-9][0-9]*', ids[0]):
            raise ValueError('Choose one nonnegative device ID for '+a.action)
        extra=['--network=none','--shm-size=1g']
        if a.action=='paged-check' and a.model:
            model=a.model.resolve(strict=True)
            if ':' in str(model) or not model.is_dir() or not any(
                    (model/p).is_file() for p in ('quant_model_weights.safetensors.index.json',
                                                 'model.safetensors.index.json')):
                raise ValueError('Expected a local indexed checkpoint for paged-check')
            extra+=['-v',str(model)+':/weights:ro','-e','PAGED_CHECK_MODEL=/weights']
    else:
        ids=devices(a.devices,a.comm_world)
        if a.action=='quick-check':
            parameters+=[str(a.comm_world),a.soc]
            if a.host_path:parameters.append('--host-path')
            if a.launch_probe:parameters.append('--launch-probe')
            if a.host_nodes is not None:parameters+=['--host-nodes',a.host_nodes]
            if a.host_cross is not None:parameters+=['--host-cross',a.host_cross]
            if a.host_register:parameters.append('--host-register')
            if a.ep_chain:parameters+=['--ep-chain',a.ep_chain]
        elif a.comm_world!=8:
            parameters.append(str(a.comm_world))
        extra=['--network=host','--ipc=host']
    if micro or a.action in ('comm-check','quick-check'):
        dest=(a.output or ROOT/'runs'/name).resolve()
        if ':' in str(dest) or (a.model and (dest==a.model.resolve() or a.model.resolve() in dest.parents)):
            raise ValueError('Choose a new output path outside the checkpoint')
        dest.mkdir(mode=0o700,parents=True,exist_ok=False)
        print('Output',dest,flush=True)
        extra+=['-v',str(dest)+':/results:rw']
        if micro:
            rev=revision()
            if not re.fullmatch(r'[0-9a-f]{7,40}(-dirty)?',rev):
                raise ValueError('Run the microbenchmark from a Git checkout')
            parameters+=['--suite',micro,'--revision',rev,'--soc',a.soc,'--grid',a.kernel_cores,
                        '--owner',a.micro_owner,'--layers',str(a.micro_layers),'--length',str(a.micro_length),
                        '--samples',str(a.micro_samples),'--jobs',str(a.micro_jobs)]
            if a.micro_promote:
                parameters+=['--promote',a.micro_promote]
        if a.comm_precision:
            extra+=['-e','DSV41_COMM_COMPARE=precision']
        elif a.hccl_mode=='deterministic':
            extra+=['-e','DSV41_COMM_COMPARE=deterministic']
    with tempfile.TemporaryDirectory(prefix='dsv41-probe-') as tmp:
        context(Path(tmp),paged=a.action=='paged-check',micro=micro,chain=bool(a.ep_chain),
                share8=micro in ('shared','sharepair',*micro910.ROUTED),stream_ep=micro in micro910.EP_SUITES,nz8=micro=='tp')
        if labels is not None:
            (Path(tmp)/'probes/w4a8/replay.json').write_text(json.dumps(labels,separators=(',',':')))
        cmd = [a.docker, 'run', '--rm', '--name', name, *extra, '--init',
               '--pull=never' if a.offline else '--pull=missing',
               '--ulimit', 'memlock=-1:-1', *runtime_flags(a,ids), '-v', tmp + ':/source:ro',
               '--entrypoint', 'bash', base, '-ec',
               'd=$(mktemp -d) && cp -R /source/. "$d" && exec bash "$d"/deploy/ascend/inside.sh '+shlex.join([a.action,*parameters])]
        print('Running',a.action,'on',a.soc,ids,'using',base,flush=True)
        try:
            subprocess.run(cmd, check=True, timeout=a.timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            subprocess.run([a.docker, 'stop', '--time', '20', name], check=False, timeout=60)
            raise
    if micro:
        summary=micro910.read(dest/'micro.json')
        c=summary['config']
        if c.get('build_jobs',a.micro_jobs)!=a.micro_jobs:
            raise ValueError('Microbenchmark build concurrency differs from request')
        if (c['soc'],c['suite'],c['revision'],c['request'])!=(a.soc,micro,rev,a.kernel_cores):
            raise ValueError('Microbenchmark differs from the requested plan')
        if micro in micro910.ROUTED and c.get('route_source','builtin')!=('bench8' if labels else 'builtin'):
            raise ValueError('Unexpected route source')
        if micro in micro910.ROUTED and (c['layers'],c['samples'],c['length'],c['owner'])!=(
                a.micro_layers,a.micro_samples,a.micro_length,a.micro_owner if micro in micro910.EP_SUITES else 'all'):
            raise ValueError('Unexpected routed expert sample')
        print('Verified',dest/'micro.json')
        deeper=dest/'micro40.json'
        selected=bool(a.micro_promote and micro910.qualify(summary,a.micro_promote))
        if selected!=deeper.is_file():
            raise ValueError('Missing or unexpected second-stage microbenchmark')
        if selected:
            more=micro910.read(deeper)
            reusable=a.micro_samples>=64
            if more['config']!=dict(c,layers=40,samples=max(64,a.micro_samples),reused_draft=reusable):
                raise ValueError('Unexpected second-stage configuration')
            if reusable and more['results']['t5']!=summary['results']['t5']:
                raise ValueError('Reused T5 data changed')
            print('Verified',deeper)
    if a.action=='quick-check':
        from quick910 import collect
        out=collect(dest,a.comm_world,a.soc,a.host_path,a.ep_chain)
        if a.launch_probe:
            from quick910 import launch_summary
            data=launch_summary(dest,a.comm_world)
            (dest/'launch.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
            print('Launch wall/enqueue/drain/thread_cpu [P50,P95] us',json.dumps(data))
        if out.get('cross_nodes')!=(node_plan(a.host_cross,a.comm_world) if a.host_cross else None):
            raise ValueError('Worker crossover differs from requested plan')
        if out.get('host_register',False)!=a.host_register:
            raise ValueError('Missing host registration result')
        if a.host_path and (a.host_nodes is not None or 'host_nodes' in out):
            if out.get('host_nodes')!=node_plan(a.host_nodes,a.comm_world):
                raise ValueError('Worker placement differs from requested plan')
        out['revision']=revision()
        with (dest/'quick.json').open('x') as f:
            json.dump(out,f,indent=2,allow_nan=False)
        for key,row in out['cases'].items():
            print(key,'p50 us by rank',[round(x,2) for x in row['p50_us']],
                  'max/median',round(row['max_over_median'],3))
        print('Verified',dest/'quick.json')
    if a.action=='comm-check':
        from comm910 import check_precision, summarize
        rows=json.loads((dest/'comm.json').read_text())
        if a.comm_precision:
            stable=check_precision(rows)
            for row,ok in zip(rows,stable):
                print('COMM_PRECISION',row['mode'],'consistent',ok,
                      'added_ms',round(row['added_ms'],4),'fp_ref_mismatches',row['fp_ref_mismatches'])
            return
        alternatives=('deterministic',) if a.hccl_mode=='deterministic' else ('aiv','default')
        if len(rows)!=4 or [r['mode'] for r in rows] not in (['inherit',k,k,'inherit'] for k in alternatives):
            raise ValueError('Incomplete HCCL comparison')
        if a.hccl_mode=='deterministic':
            ref=rows[0]['env']
            if (ref.get('HCCL_DETERMINISTIC')=='true' or rows[3]['env']!=ref or
                    any(r['env']!=dict(ref,HCCL_DETERMINISTIC='true') for r in rows[1:3])):
                raise ValueError('Expected only HCCL_DETERMINISTIC to change')
        for row in rows:
            if summarize(row['ranks'],a.comm_world,64,row['mode'])!=row:
                raise ValueError('Communication summary differs from rank data')


PREPARE_FILES = ('runner/trace910.py', 'runner/prepare910.py','runner/prepare_input910.py','runner/prepare_graph910.py','runner/prepare_fused910.py','runner/prepare_joined910.py','runner/prepare_single910.py',
                 'runner/prepare_lookup910.py','runner/compile910.py',
                 'deploy/ascend/engine.py', 'deploy/ascend/prepare_pair.py', 'deploy/ascend/operators.py',
                 'deploy/ascend/ep_skew.py')


def prepare_overlay():
    flags = []
    for name in PREPARE_FILES:
        src = ROOT / name
        if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(ROOT) or ':' in str(src):
            raise ValueError('Invalid T6 probe source '+name)
        flags.extend(['-v', str(src)+':/opt/dsv41/'+name+':ro'])
    return flags


BITMAP_DIR = 'probes/engine8/ep_bitmap'
BITMAP_LIBS = ('rfhost.so','top_reg.so','up_reg.so','act_reg.so')


FAST8_DIR = 'probes/engine8/fast8'
FAST8_PY = ('__init__.py', 'attention.py', 'route.py', 'peer.py')
FAST8_LIBS = ('gate/entry.so', 'gate/gate_q.so', 'join/entry.so', 'join/joined.so',
              'reduce/entry.so', 'reduce/hop.so')


PIPELINE_PY = ('pipeline.py','ixproject.py','ixc2pair.py','ixpool6.py','ixcache6.py')
PIPELINE_OPS = {'ixop':'ixq', 'ixc2':'ixc2', 'ixcache':'ixcache', 'ixpool':'ixpool'}


def fast8_libs(schedule):
    extra = tuple(f'{folder}/{name}.so' for folder,kernel in PIPELINE_OPS.items()
                  for name in ('entry',kernel)) if schedule in ('pipeline','gather') else ()
    if schedule=='gather':
        extra += ('gather/entry.so','gather/wire.so')
    return FAST8_LIBS + extra + (('index/entry.so','index/ixsort.so') if schedule in ('index','both','grouped','pipeline','gather') else ())


def fast8_sources(schedule='base'):
    files = [FAST8_DIR+'/'+f for f in (*FAST8_PY, 'build.sh', 'gate/binding.cpp',
             'gate/gate.asc', 'join/p8.cpp', 'join/p8.asc', 'join/basic.h',
             'join/projection.h', 'join/qa.h', 'join/quant.h', 'join/stages.h',
             'join/vector.h', 'reduce/op.cpp')]
    if schedule in ('index', 'both','grouped','pipeline','gather'):
        files.extend(FAST8_DIR+'/'+f for f in ('fastix.py','index/ixli.asc','index/binding.cpp'))
    if schedule in ('merge', 'both','grouped','pipeline','gather'):
        files.extend(FAST8_DIR+'/'+f for f in ('reduce/merged.cpp','reduce/merge.asc'))
    if schedule in ('pipeline','gather'):
        files.extend(FAST8_DIR+'/'+f for f in PIPELINE_PY)
        files.extend(f'{FAST8_DIR}/{folder}/{file}' for folder,kernel in PIPELINE_OPS.items()
                     for file in ('binding.cpp',kernel+'.asc'))
    if schedule=='gather':
        files.extend(FAST8_DIR+'/'+f for f in ('wire.py','gather/binding.cpp','gather/wire.asc'))
    files += ['probes/engine8/direct_sum/'+f for f in ('basic.h', 'transfer.h', 'hop.asc')]
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}


def bitmap_sources():
    files = ['moe/a3_nibbles.h'] + [BITMAP_DIR+'/'+f for f in (
        'build.sh','compile.sh','rfhost.cpp','top.asc','up.asc','act.asc','bitmap910.py')]
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}


PREFETCH_DIR = 'probes/engine8/ep_prefetch'
SHARED_D84_FILES = ('runner/share8.py',) + tuple('probes/engine8/shared_down/'+f
                                           for f in ('pair_build.sh','binding.cpp','up.asc','down.asc'))
SHARED_D84_LIBS = ('op.so','down.so','up.so')
SPARSE6_FILES = ('probes/engine8/attention6/emit.py','probes/engine8/attention6/paged_prefix.h',
                 'probes/engine8/attention6/prefix_gather.h','qkv/paged_binding.cpp',
                 'probes/w4a8/shortkv.asc','probes/w4a8/paged_prefix.h','probes/w4a8/prefix_gather.h')


def prefetch_sources():
    return {name: hashlib.sha256((ROOT/PREFETCH_DIR/name).read_bytes()).hexdigest()
            for name in ('build.sh', 'emit.py')}


def shared_d84_sources():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in SHARED_D84_FILES}


def sparse6_sources():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in SPARSE6_FILES}


def build_prefetch(a, plan, dest):
    """Build the selected kernel libraries in the inspected image, without devices."""
    record = plan['ep_prefetch']
    if record['plan'] not in ('split','full','stagger','stagger20') or record['sources'] != prefetch_sources():
        raise ValueError('EP prefetch plan or source changed')
    shared = getattr(a, 'ep_shared_d84',False)
    if shared and (record['plan']=='full' or record.get('d84_sources')!=shared_d84_sources()):
        raise ValueError('D84 requires 18 W1 blocks and matching sources')
    sparse6=getattr(a,'ep_sparse6',False)
    if sparse6 and (not shared or record['plan']!='stagger' or record.get('sparse6_sources')!=sparse6_sources()):
        raise ValueError('Sparse6 requires stagger, D84 and matching sources')
    bitmap = getattr(a,'ep_bitmap',None)
    if bitmap and (not sparse6 or bitmap not in ('check','on') or record.get('bitmap')!=bitmap
                   or record.get('bitmap_sources')!=bitmap_sources()):
        raise ValueError('Bitmap requires sparse6 and matching sources')
    fast8 = getattr(a,'ep_fast8',None)
    schedule = getattr(a,'ep_fast8_schedule','base')
    if (schedule not in ('base','merge','index','both','grouped','pipeline','gather') or schedule!=record.get('fast8_schedule','base')
            or (schedule!='base' and not fast8)):
        raise ValueError('Unexpected fast8 schedule')
    if fast8 != record.get('fast8') or (fast8 and (
            bitmap!='on' or fast8 not in ('check','on') or record.get('fast8_sources')!=fast8_sources(schedule))):
        raise ValueError('fast8 requires active bitmap and matching sources')
    folder = dest/'ep-prefetch'
    folder.mkdir()
    inside = '/opt/dsv41/'+PREFETCH_DIR
    name = 'dsv41-ep-'+uuid.uuid4().hex[:12]
    cmd = [a.docker, 'run', '--pull=never', '--rm', '--name', name, '--network=none']
    paths = [PREFETCH_DIR+'/'+file for file in record['sources']]
    if sparse6:
        paths.extend(SPARSE6_FILES)
    if bitmap:
        paths.extend(record['bitmap_sources'])
    if fast8:
        paths.extend(record['fast8_sources'])
    for file in (paths + (list(SHARED_D84_FILES) if shared else [])):
        src = ROOT/file
        if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(ROOT) or ':' in str(src):
            raise ValueError('Invalid EP prefetch source '+file)
        if file!='runner/share8.py':
            cmd += ['-v', str(src)+':/opt/dsv41/'+file+':ro']
    cmd += ['-v', str(folder)+':/candidate:rw', a.image_id, 'bash', inside+'/build.sh',
            '/candidate', record['plan']]
    if shared:
        cmd.append('d84')
    if sparse6:
        cmd.append('sparse6')
    if bitmap:
        cmd.append('bitmap')
    if fast8:
        cmd.extend(['fast8', schedule])
    with (folder/'build.log').open('w') as log:
        try:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300 if bitmap else 180)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','10',name],check=False,timeout=30)
            raise
    lib = folder/'libep8_cross.so'
    if not lib.is_file() or lib.is_symlink() or not lib.stat().st_size:
        raise RuntimeError('Missing compiled EP prefetch library')
    record['library_sha256'] = hashlib.sha256(lib.read_bytes()).hexdigest()
    if shared:
        record['d84_libraries'] = {}
        for name in SHARED_D84_LIBS:
            item=folder/name
            if not item.is_file() or item.is_symlink() or not item.stat().st_size:
                raise RuntimeError('Missing D84 library '+name)
            record['d84_libraries'][name]=hashlib.sha256(item.read_bytes()).hexdigest()
    if sparse6:
        prefix=folder/'libprefix.so'
        if not prefix.is_file() or prefix.is_symlink() or not prefix.stat().st_size:
            raise RuntimeError('Missing sparse attention library')
        record['sparse6_sha256']=hashlib.sha256(prefix.read_bytes()).hexdigest()
    if bitmap:
        record['bitmap_libraries'] = {}
        for name in BITMAP_LIBS:
            item = folder/'bitmap'/name
            if not item.is_file() or item.is_symlink() or not item.stat().st_size:
                raise RuntimeError('Missing bitmap library '+name)
            record['bitmap_libraries'][name] = hashlib.sha256(item.read_bytes()).hexdigest()
    if fast8:
        record['fast8_libraries'] = {}
        for name in fast8_libs(schedule):
            item = folder/'fast8'/name
            if not item.is_file() or item.is_symlink() or not item.stat().st_size:
                raise RuntimeError('Missing fast8 library '+name)
            record['fast8_libraries'][name] = hashlib.sha256(item.read_bytes()).hexdigest()
    (dest/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    return lib


def triton_volume(soc, image_id):
    # Docker removes anonymous volumes with --rm. Keep this one local to the
    # exact compiled image and SoC, independently of the Python probe overlay.
    if soc not in ('a2','a3') or not re.fullmatch(r'sha256:[a-f0-9]{64}', image_id):
        raise ValueError('Triton cache requires the inspected image ID and SoC')
    return 'dsv41-triton-' + soc + '-' + image_id.split(':')[1]


def run_one(a,flags,path,profile):
    name='dsv41-'+uuid.uuid4().hex[:12]
    cmd=[a.docker,'run','--pull=never','--rm','--name',name,'--network=host','--ipc=host',
         '--ulimit','memlock=-1:-1','--init',*flags,
         '-v',str(a.model)+':/weights:ro','-v',str(path)+':/results:rw',
         a.image_id,'bash','/opt/dsv41/deploy/ascend/inside.sh',profile,'--soc',a.soc,
         '--lengths',a.lengths,'--tokens',str(a.tokens),'--repeat',str(a.repeat),
         '--context',str(a.context),'--memory',str(a.memory),'--draft',a.draft,
         '--temperature',str(a.temperature),'--seed',str(a.seed)]
    if getattr(a,'ep_aiv',False):
        # The check and all workers must see the same HCCL environment before import.
        pos=cmd.index(a.image_id)
        cmd[pos:pos]=['-e','HCCL_OP_EXPANSION_MODE=AIV','-e','HCCL_DETERMINISTIC=true']
    if getattr(a,'ep_prefetch',None) and profile!='check':
        b3=a.ep_prefetch=='stagger20'
        if (profile!=TAIL_EP or b3==a.a3_ep_allgather or
                (a.soc,a.kernel_cores)!= (('a2','20') if b3 else ('a3','24'))):
            raise ValueError('Unexpected EP prefetch profile')
        pos = cmd.index(a.image_id)
        target='libep20.so' if b3 else 'libep8.so'
        cmd[pos:pos] = ['-v', str(a.ep_library)+':/opt/dsv41/probes/w4a8/'+target+':ro']
        if getattr(a,'ep_sparse6',False):
            if a.ep_prefetch!='stagger' or not a.ep_shared_d84:
                raise ValueError('Unexpected sparse attention configuration')
            cmd[pos:pos]=['-v',str(a.ep_library.parent/'libprefix.so')+':/opt/dsv41/qkv/build/libprefix.so:ro']
        if getattr(a,'ep_bitmap',None):
            cmd[pos:pos] = ['-e','DSV41_EP_BITMAP='+a.ep_bitmap, '-v',
                            str(ROOT/BITMAP_DIR/'bitmap910.py')+':/opt/dsv41/runner/bitmap910.py:ro',
                            '-v',str(a.ep_library.parent/'bitmap')+':/opt/dsv41/runner/bitmap:ro']
        if getattr(a,'ep_fast8',None):
            if b3 or not a.ep_sparse6 or a.ep_bitmap!='on' or a.ep_fast8 not in ('check','on'):
                raise ValueError('Unexpected fast8 profile')
            target='/opt/dsv41/runner/fast8/'
            overlay=['-e','DSV41_FAST8='+a.ep_fast8]
            schedule = getattr(a,'ep_fast8_schedule','base')
            overlay.extend(['-e','DSV41_FAST8_SCHEDULE='+schedule])
            extra = ('fastix.py',) if schedule in ('index','both','grouped','pipeline','gather') else ()
            if schedule in ('pipeline','gather'):
                extra += PIPELINE_PY
            if schedule=='gather':
                extra += ('wire.py',)
            for filename in (*FAST8_PY, *extra):
                overlay.extend(['-v',str(ROOT/FAST8_DIR/filename)+':'+target+filename+':ro'])
            for filename in fast8_libs(schedule):
                overlay.extend(['-v',str(a.ep_library.parent/'fast8'/filename)+':'+target+filename+':ro'])
            cmd[pos:pos]=overlay
        if getattr(a,'ep_shared_d84',False):
            cmd[pos:pos] = ['-e','DSV41_EP_SHARED_D84=1','-v',
                            str(ROOT/'runner/share8.py')+':/opt/dsv41/runner/share8.py:ro']
            for lib in SHARED_D84_LIBS:
                cmd[pos:pos]=['-v',str(a.ep_library.parent/lib)+':/opt/dsv41/d84/'+lib+':ro']
    if getattr(a, 'triton_cache', False) and profile != 'check':
        volume = triton_volume(a.soc, a.image_id)
        pos = cmd.index(a.image_id)
        cmd[pos:pos] = ['-v', volume + ':/opt/dsv41/cache/triton:rw',
                        '-e', 'DSV41_TRITON_VOLUME=1']
    if (getattr(a,'prepare_t6',None) or getattr(a,'compile_probe',None)) and profile!='check':
        pos=cmd.index(a.image_id)
        if getattr(a,'compile_probe',None):
            cmd[pos:pos]=['-e','DSV41_COMPILE_PROBE='+a.compile_probe]
            pos=cmd.index(a.image_id)
        cmd[pos:pos]=prepare_overlay()
        if a.prepare_t6:cmd+=['--prepare-t6',a.prepare_t6]
        if getattr(a,'a3_ep_allgather',False):cmd.append('--a3-ep-allgather')
        if getattr(a,'prepare_cpu',False):cmd+=['--prepare-cpu']
        if getattr(a,'worker_launch',False):
            src=ROOT/'deploy/ascend/quick910.py'
            if src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(ROOT):
                raise ValueError('Invalid launch probe source')
            pos=cmd.index(a.image_id)
            cmd[pos:pos]=['-v',str(src)+':/opt/dsv41/deploy/ascend/quick910.py:ro']
            cmd.append('--worker-launch')
        if getattr(a,'prepare_events',False):cmd+=['--prepare-events']
        if getattr(a,'prepare_trace',False):cmd+=['--prepare-trace']
    if getattr(a, 'real_scenes', False) and profile!='check':
        overlay=prepare_overlay()
        for name in ('real_scenes.py','report.py','weights.py'):
            src=ROOT/'deploy/ascend'/name
            if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(ROOT) or ':' in str(src):
                raise ValueError('Invalid scene source '+name)
            overlay.extend(['-v',str(src)+':/opt/dsv41/deploy/ascend/'+name+':ro'])
        pos=cmd.index(a.image_id)
        cmd[pos:pos]=overlay
        cmd+=['--real-scenes']
    if a.weights=='dummy':cmd+=['--weights','dummy']
    if getattr(a,'engram_nodes',None) and profile!='check':cmd+=['--engram-nodes',a.engram_nodes]
    if getattr(a,'paired_dummy',False) and profile!='check':cmd+=['--paired-dummy']
    if a.eval_prompts and profile!='check':
        pos=cmd.index(a.image_id)
        cmd[pos:pos]=['-v',str(a.eval_prompts)+':/eval-prompts.jsonl:ro']
        cmd+=['--eval-prompts']
        if getattr(a, 'eval_prepare_t6', None):
            cmd+=['--eval-prepare-t6', a.eval_prepare_t6]
    width=2304 if profile.endswith('-ep') else a.tp8_w2_k
    if width is not None:cmd+=['--w2-k',str(width)]
    if a.sum_method!='native':cmd+=['--sum-method',a.sum_method]
    if a.hccl_mode!='inherit':cmd+=['--hccl-mode',a.hccl_mode]
    if profile in CORE_PROFILES:cmd+=['--kernel-cores',a.kernel_cores]
    if a.trust_remote_code:cmd+=['--trust-remote-code']
    if a.diagnose:cmd+=['--diagnose']
    if a.operators and profile!='check':cmd+=['--operators']
    if a.rank_trace and profile!='check':cmd+=['--rank-trace']
    if a.record_routes and profile!='check':cmd+=['--record-routes']
    (path/'command.txt').write_text(shlex.join(cmd)+'\n')
    print('Running',name,profile,'log',path/'engine.log',flush=True)
    with (path/'engine.log').open('w') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            status=proc.wait(timeout=a.timeout)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            subprocess.run([a.docker,'stop','--time','20',name],check=False,timeout=60)
            raise
    if status or not (path/'done.json').is_file():
        raise RuntimeError(f'{profile} failed (code {status}). Inspect {path}/engine.log')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','build','wo-check','paged-check','micro','comm-check','quick-check','check','run','all','report','audit'],nargs='?',default='all')
    p.add_argument('--soc',type=str.lower,choices=['auto','a2','a3'],default=os.getenv('SOC','auto'))
    p.add_argument('--base-image',default=os.getenv('BASE_IMAGE'))
    p.add_argument('--version',default=VERSION,help='vLLM-Ascend openEuler version (default 0.35)')
    p.add_argument('--image',default=os.getenv('IMAGE'))
    p.add_argument('--model',type=Path,default=os.getenv('MODEL_DIR'))
    p.add_argument('--weights',choices=('real','dummy'),default='real',
                   help='dummy mounts only text-model metadata and uses small host Engram tables')
    p.add_argument('--real-scenes',action='store_true',help='真权重 EP8 固定长度及自然结束任务')
    p.add_argument('--eval-prepare-t6',choices=('single','fused'),
                   help='also evaluate this audited compare arm on the same real-weight engine')
    p.add_argument('--eval-prompts',type=Path,
                   help='JSONL of pretokenized evaluation prompts to run after real-weight timing')
    p.add_argument('--devices',default=os.getenv('DEVICES','0,1,2,3,4,5,6,7'))
    p.add_argument('--paired-dummy',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--a3-ep-allgather',action='store_true',
                   help='A3 dummy tail-ep only: use the AllGather MoE policy on eight real ranks')
    p.add_argument('--ep-prefetch',choices=('split','full','stagger','stagger20'),
                   help='T6 EP8 cross-expert reads on A3 dummy AllGather or A2 stagger20')
    p.add_argument('--ep-aiv',action='store_true',
                   help='A2 stagger20 dummy only, request AIV expansion and keep deterministic HCCL')
    p.add_argument('--ep-shared-d84',action='store_true',
                   help='Pair 18-block EP8 W1 with a limited shared up and a resident two-block down')
    p.add_argument('--ep-fast8-schedule',choices=('base','merge','index','both','grouped','pipeline','gather'),default='base',
                   help='A3 fast8 only. Fuse W2 combine and peer sum, replace T6 indexing, combine grouped peer writes, pipeline index projection and cache updates, or gather directly into TP layouts')
    p.add_argument('--ep-fast8', choices=('check','on'),
                   help='A3 dummy only, gate routing, eight-rank sum and residual to attention fusion')
    p.add_argument('--ep-bitmap',choices=('check','on'),
                   help='A3 dummy stagger + D84 + sparse6 only: audit or time T6 route masks and W1')
    p.add_argument('--ep-sparse6',action='store_true',
                   help='A3 stagger + D84 only: use six Vector workers in sparse T6 attention')
    p.add_argument('--runtime',choices=['auto','ascend','manual'],default='auto')
    p.add_argument('--docker',default='docker')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--triton-cache', action=argparse.BooleanOptionalAction, default=None,
                   help='reuse an image-scoped Triton cache (default for dummy T6, opt-in for real T6)')
    p.add_argument('--micro-suite',choices=micro910.SUITES,help='one offline single-device test, default tail')
    p.add_argument('--micro-layers',type=int,choices=micro910.DEPTHS,help='independent target W4 layers, default 4')
    p.add_argument('--micro-samples',type=int,choices=micro910.SAMPLES,help='measured W4 graph replays, default 32')
    p.add_argument('--micro-length',type=int,choices=(128,2048),help='source prompt for W4 routes, default 128')
    p.add_argument('--micro-routes',type=Path,help='optional local exported eight-rank route JSON for the fixed benchmark')
    p.add_argument('--micro-promote',choices=micro910.PROMOTION,help='if this T6 comparison passes, also run 40 layers in the same container')
    p.add_argument('--build-jobs',type=int,choices=build910.JOBS,
                   help='maximum concurrent CPU build tasks for micro, build and all (default 6)')
    p.add_argument('--micro-jobs',type=int,choices=build910.JOBS,help='micro alias of --build-jobs')
    p.add_argument('--micro-owner',choices=micro910.OWNERS,help='EP8 local owner, default busiest at each layer')
    p.add_argument('--native-only',action='store_true',help='omit local extensions and test only the native engine')
    p.add_argument('--sum-method',choices=('native','gather','fp32'),default='native',
                   help='optional T5/T6 TP sum replacement in a model run')
    p.add_argument('--ep-chain',choices=CHAIN_MODES,
                   help='quick-check only: W4A8 projection and reduction chain on two or eight ranks')
    p.add_argument('--host-path',action='store_true',
                   help='quick-check only: compare pinned copies and the two T6 Engram lookups on UVA and HBM')
    p.add_argument('--launch-probe',action='store_true',
                   help='after --host-path, compare 24 local tasks with one graph replay')
    p.add_argument('--engram-nodes',help='Model runs: CPU node only during each Engram allocation, x keeps a rank unchanged')
    p.add_argument('--host-nodes',help='--host-path only: CPU NUMA node per logical rank, comma-separated')
    p.add_argument('--host-cross',help='--host-path with --host-nodes: second CPU node plan for a fixed-graph crossover')
    p.add_argument('--host-register',action='store_true',
                   help='--host-path only: compare explicitly registered ordinary CPU pages')
    p.add_argument('--comm-world',type=int,choices=WORLDS,
                   help='comm-check and quick-check: match the number of assigned devices (default 8)')
    p.add_argument('--comm-precision',action='store_true',
                   help='comm-check only: AIV BF16, FP32 AllReduce and fixed-order AllGather')
    p.add_argument('--hccl-mode',choices=('inherit','default','aiv','deterministic'),default='inherit',
                   help='inherit the image, reset expansion, request AIV, or set HCCL_DETERMINISTIC=true')
    select=p.add_mutually_exclusive_group()
    select.add_argument('--profiles',default=None,help='comma-separated '+','.join(PROFILES))
    select.add_argument('--suite',choices=SUITES,
                        help='same-layout controls and candidates, with automatic TP8 W2 selection')
    p.add_argument('--output',type=Path)
    p.add_argument('--kernel-cores',choices=['auto','20','24'],default='auto',
                   help='W1/W2 and shared expert block selection for core and overlap profiles. Keeps NPU device limits')
    p.add_argument('--lengths',default='128,2048')
    p.add_argument('--tokens',type=int,default=512)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--context',type=int,default=8192)
    p.add_argument('--seed',type=int,default=77)
    p.add_argument('--memory',type=float,default=.90)
    p.add_argument('--draft',choices=['graph','eager'],default='graph')
    p.add_argument('--temperature',type=float,default=1.)
    p.add_argument('--timeout',type=int,default=7200,help='wall time limit per container in seconds')
    p.add_argument('--trust-remote-code',action='store_true')
    p.add_argument('--diagnose',action='store_true',help='after timing, repeat greedy requests and measure graph stages')
    p.add_argument('--prepare-events',action='store_true',help='post-run candidate T6/T5 device events')
    p.add_argument('--prepare-cpu',action='store_true',help='post-run thread CPU, page faults and scheduling during T6')
    p.add_argument('--worker-launch',action='store_true',
                   help='after dummy single tail-ep, time 24 local tasks in each loaded worker')
    p.add_argument('--prepare-trace', action='store_true',
                   help='profile the audited candidate as well as the off control, after timing')
    p.add_argument('--compile-probe',choices=('observe','static','control','one'),
                   help='dummy only, control/one for ordinary requests without listeners, observe/static for detailed logs')
    p.add_argument('--prepare-t6',choices=('slots','front','graph','fused','joined','single','lookup','compare'),help='append independent same-engine T6 off/on requests, without rebuilding the image')
    p.add_argument('--operators',action='store_true',help='after timing, capture and summarize separate rank-zero Level0 NPU traces')
    p.add_argument('--rank-trace',action='store_true',help='extend the separate operator trace to all eight ranks')
    p.add_argument('--record-routes',action='store_true',help='take untimed Top-K load samples after the benchmark')
    a=p.parse_args()
    short_probe = a.compile_probe in ('control','one')
    if a.real_scenes and not (a.action in ('plan','run') and a.weights=='real' and a.soc=='a3'
            and a.draft=='graph' and a.context>=1024 and a.profiles
            and set(a.profiles.split(',')) <= {'native-ep','fast-qb-wo-ep'}):
        p.error('--real-scenes requires A3 real EP8 graph run or plan')
    if a.compile_probe and (a.action not in ('plan','run') or a.weights!='dummy'
                            or a.prepare_t6!=(None if short_probe else 'compare') or a.profiles!=OVERLAP_EP
                            or a.suite or a.paired_dummy or a.draft!='graph' or a.context!=8192
                            or a.triton_cache is False
                            or a.repeat!=2 or a.lengths!='128,2048' or a.tokens!=256
                            or a.operators or a.rank_trace or a.diagnose or a.record_routes
                            or a.prepare_trace or a.prepare_cpu or not 1<=a.timeout<=600):
        p.error('--compile-probe requires dummy overlap-ep 128,2048 x 256 x 2, graph, cache, no traces, timeout <=600, --prepare-t6 compare only with observe/static')
    if a.ep_fast8_schedule!='base' and not a.ep_fast8:
        p.error('--ep-fast8-schedule requires --ep-fast8')
    if a.ep_fast8_schedule in ('index','both','grouped','pipeline','gather') and a.context!=8192:
        p.error('fast8 T6 indexing needs context 8192')
    if a.ep_fast8 and (a.ep_bitmap!='on' or a.rank_trace or a.prepare_trace
                       or (a.operators and a.ep_fast8!='on')):
        p.error('--ep-fast8 requires --ep-bitmap on; only on supports rank-zero --operators')
    if a.ep_bitmap and (not a.ep_sparse6 or a.record_routes):
        p.error('--ep-bitmap requires --ep-sparse6 without route recording')
    if a.ep_sparse6 and not (a.ep_shared_d84 and a.ep_prefetch=='stagger'):
        p.error('--ep-sparse6 requires --ep-prefetch stagger --ep-shared-d84')
    if a.ep_shared_d84 and a.ep_prefetch not in ('split','stagger','stagger20'):
        p.error('--ep-shared-d84 requires --ep-prefetch split, stagger or stagger20')
    if a.ep_aiv and a.ep_prefetch!='stagger20':
        p.error('--ep-aiv requires the A2 stagger20 diagnostic')
    if a.ep_prefetch=='stagger20':
        if not (a.action in ('plan','run') and a.soc=='a2' and a.weights=='dummy'
                and a.profiles==TAIL_EP and a.kernel_cores=='20' and a.prepare_t6=='single'
                and a.hccl_mode=='deterministic' and a.sum_method=='native' and a.worker_launch
                and not a.a3_ep_allgather and not a.paired_dummy and a.ep_shared_d84):
            p.error('stagger20 requires A2 dummy tail-ep, grid 20, deterministic native, single, worker launch and D84')
    elif a.ep_prefetch and not a.a3_ep_allgather:
        p.error('--ep-prefetch requires --a3-ep-allgather')
    if a.a3_ep_allgather and not (
            a.action in ('plan','run') and a.soc=='a3' and a.weights=='dummy'
            and a.profiles==TAIL_EP and not a.suite and not a.paired_dummy
            and a.kernel_cores=='24' and a.prepare_t6=='compare' and a.draft=='graph'
            and a.sum_method=='native' and a.hccl_mode=='deterministic'):
        p.error('--a3-ep-allgather requires A3 dummy tail-ep, 24 cores, deterministic native sum and T6 compare')
    if a.triton_cache is None:
        a.triton_cache = bool((a.prepare_t6 or a.compile_probe) and a.weights == 'dummy')
    if a.triton_cache and (a.action not in ('run','all','plan') or a.paired_dummy
                           or (a.weights != 'dummy' and not a.prepare_t6)):
        p.error('--triton-cache requires an independent dummy or T6 run')
    if a.prepare_events and (a.prepare_t6!='compare' or not a.prepare_cpu or a.weights!='dummy'):
        p.error('--prepare-events requires --weights dummy --prepare-t6 compare --prepare-cpu')
    if a.eval_prepare_t6 and (a.weights != 'real' or not a.eval_prompts or a.prepare_t6 != 'compare'):
        p.error('--eval-prepare-t6 requires --weights real --eval-prompts and --prepare-t6 compare')
    if a.prepare_trace and (not a.prepare_t6 or not (a.operators or a.rank_trace)):
        p.error('--prepare-trace requires --prepare-t6 and either --operators or --rank-trace')
    if a.prepare_cpu and not a.prepare_t6:
        p.error('--prepare-cpu requires --prepare-t6')
    if a.worker_launch and (a.action not in ('plan','run') or a.weights!='dummy' or not a.prepare_cpu
                            or a.prepare_t6!='single' or a.profiles!=TAIL_EP or a.operators or a.rank_trace
                            or a.diagnose or a.record_routes or a.compile_probe):
        p.error('--worker-launch requires a standalone dummy single tail-ep with CPU diagnostics only')
    if a.prepare_t6 and (a.action not in ('plan','run','all') or a.paired_dummy or a.suite
                         or a.profiles not in (*EP_OVERLAP,*TP_OVERLAP) or a.draft!='graph'
                         or a.repeat<2 or a.context!=8192):
        p.error('--prepare-t6 requires one overlap/tail profile, graph, context 8192 and repeat >= 2')
    if a.engram_nodes is not None:
        if a.action not in ('plan','run','all') or a.paired_dummy:
            p.error('Use --engram-nodes for a standalone eight-rank model run')
        try:engram_plan(a.engram_nodes)
        except ValueError as e:p.error(str(e))
    if a.paired_dummy and not (a.action in ('plan','run') and a.weights=='dummy' and a.soc=='a3'
                               and a.profiles in (OVERLAP_EP,TAIL_EP)):
        p.error('Rendezvous is only for a paired A3 dummy screen')
    if a.weights=='dummy':
        if a.action not in ('plan','check','all','run','build') or a.trust_remote_code:
            p.error('Dummy is a model performance run using only local metadata, without remote code')
        if a.eval_prompts:p.error('Accuracy requires real weights')
    if a.eval_prompts:
        if a.action not in ('all','run','plan'):p.error('--eval-prompts requires plan, all or run')
        a.eval_prompts=a.eval_prompts.resolve(strict=True)
        if not a.eval_prompts.is_file() or ':' in str(a.eval_prompts):
            p.error('Invalid evaluation file')
        from engine import eval_inputs
        _,a.eval_spec=eval_inputs(a.eval_prompts,a.context)
    if a.record_routes and (a.action not in ('build','plan','run','all') or a.draft!='graph'):
        p.error('--record-routes requires a real model graph run')
    if a.rank_trace:
        if a.action not in ('build','plan','run','all'):
            p.error('--rank-trace is for a real model run')
        a.operators=True
    expert_options=(a.micro_layers,a.micro_samples,a.micro_length,a.micro_owner,a.micro_promote,a.micro_routes)
    if a.sum_method!='native' and (a.action not in ('plan','check','build','all','run')
            or a.draft!='graph' or a.native_only):
        p.error('--sum-method requires a graph model benchmark with extensions enabled')
    if a.launch_probe and (not a.host_path or a.host_cross is not None or a.host_register):
        p.error('--launch-probe requires --host-path without cross or registration')
    if a.host_path and a.action!='quick-check':
        p.error('--host-path requires quick-check')
    if a.comm_world is not None and a.action not in ('comm-check','quick-check'):
        p.error('--comm-world is only valid for comm-check or quick-check')
    a.comm_world=a.comm_world or 8
    if a.host_register and not a.host_path:p.error('--host-register requires quick-check --host-path')
    if a.host_nodes is not None:
        if not a.host_path:p.error('--host-nodes requires quick-check --host-path')
        try:node_plan(a.host_nodes,a.comm_world)
        except ValueError as e:p.error(str(e))
    if a.host_cross is not None:
        if a.host_nodes is None or a.host_register:
            p.error('--host-cross needs --host-path --host-nodes and includes its own registration')
        try:
            if node_plan(a.host_cross,a.comm_world)==node_plan(a.host_nodes,a.comm_world):
                p.error('Use two different CPU node plans')
        except ValueError as e:p.error(str(e))
    if a.ep_chain and (a.action!='quick-check' or a.host_path or a.comm_world not in (2,8)):
        p.error('--ep-chain requires quick-check on two or eight devices without --host-path')
    if a.comm_world!=8 and (a.comm_precision or a.hccl_mode!='inherit'):
        p.error('Partial groups support the BF16 expansion probe only')
    if a.comm_precision and (a.action!='comm-check' or a.hccl_mode!='inherit'):
        p.error('Use --comm-precision only with comm-check and no HCCL override')
    if a.build_jobs is not None and (a.action not in ('micro','build','all') or a.micro_jobs is not None):
        p.error('Use --build-jobs with micro, build or all, without --micro-jobs')
    a.build_jobs=a.build_jobs or build910.DEFAULT_JOBS
    if a.action!='micro' and any(x is not None for x in (a.micro_suite,a.micro_jobs,*expert_options)):
        p.error('Use --micro-* only with the micro action')
    if a.action=='micro':
        a.micro_suite=a.micro_suite or 'tail'
        if a.micro_suite not in micro910.ROUTED and (any(x is not None for x in expert_options) or a.kernel_cores!='auto'):
            p.error('Only ep, eppair and tp support expert grid, layer and sample options')
        if a.micro_owner is not None and a.micro_suite not in micro910.EP_SUITES:
            p.error('--micro-owner requires --micro-suite ep or eppair')
        if a.micro_suite=='eppair' and a.micro_promote:
            p.error('eppair tests T6 only. Select four or forty banks explicitly')
        if a.diagnose or a.operators:
            p.error('The micro action collects its own timings')
        a.micro_owner=a.micro_owner or 'busy'
        a.micro_layers=a.micro_layers or 4
        a.micro_length=a.micro_length or 128
        if a.micro_promote and a.micro_layers!=4:
            p.error('--micro-promote requires a four-layer first stage')
        a.micro_jobs=a.micro_jobs or a.build_jobs
        a.micro_samples=a.micro_samples or (64 if a.micro_promote else 32)
    if a.action in ('wo-check','paged-check','comm-check','quick-check','micro'):
        valid_modes=('inherit','deterministic') if a.action=='comm-check' else ('inherit',)
        if a.suite or a.profiles or a.native_only or a.timeout < 1 or a.hccl_mode not in valid_modes:
            p.error('Standalone probes choose their own profiles and HCCL modes and require a positive timeout')
        if a.soc=='auto':a.soc=detect()
        return standalone(a,choose_base(a.soc,a.base_image,a.version))
    if a.suite and (a.native_only or a.action in ('report','audit')):
        p.error('Use --suite only for plan, build, check, run or all with extensions enabled. Audit uses plan.json.')
    if a.action in ('report','audit'):
        if not a.output:p.error(a.action+' requires --output')
        from report import report
        report(a.output,a.profiles.split(',') if a.profiles else None, audit=a.action=='audit')
        return
    profiles=suite_profiles(a.suite) if a.suite else (a.profiles or ('native' if a.native_only else 'native,fast')).split(',')
    if len(set(profiles))!=len(profiles) or not set(profiles)<=set(PROFILES):p.error('invalid profiles')
    a.nz8=any(k in NZ_PROFILES for k in profiles)
    a.nz5=any(k in NZ_DRAFT for k in profiles)
    a.stream_ep=any(k in STREAM_PROFILES for k in profiles)
    a.aux=any(k in AUX_PROFILES for k in profiles)
    a.share8=any(k in W8_PROFILES for k in profiles)
    a.wkv=any(k in WKV_PROFILES for k in profiles)
    a.boundary=any(k in BOUNDARY_PROFILES for k in profiles)
    a.paged=any(k in PAGED_PROFILES for k in profiles)
    a.dual=any(k in DUAL_PROFILES for k in profiles)
    a.reuse=any(k in REUSE_PROFILES for k in profiles)
    a.core=any(k in CORE_PROFILES for k in profiles)
    if a.kernel_cores!='auto' and not a.core:p.error('--kernel-cores requires the core profile')
    a.sparse=any(k in SPARSE_PROFILES for k in profiles)
    a.inverse=any(k in INVERSE_PROFILES for k in profiles)
    a.shared_add=any(k in ADD_PROFILES for k in profiles)
    if a.aux and (a.draft!='graph' or not 1026<=a.context<=16384):
        p.error('aux requires --draft graph and --context from 1026 to 16384')
    needs_fast=any(k.startswith('fast') for k in profiles)
    if a.native_only and (a.nz8 or a.stream_ep or needs_fast):p.error('fast, nz and stream-ep require kernels')
    a.build_fast=needs_fast or (not a.nz8 and not a.stream_ep and not a.native_only)
    ids=devices(a.devices)
    lens=[int(i) for i in a.lengths.split(',')]
    if (len(lens)!=len(set(lens)) or min(lens)<16 or a.tokens<96 or a.repeat<1 or
        max(lens)+a.tokens+6>a.context or a.context<512 or not .1<a.memory<1 or
        not 0<=a.temperature<=2 or a.timeout<1):p.error('invalid lengths, temperature, memory, repeats or timeout')
    if a.soc=='auto':
        if a.action in ('build','plan') and a.base_image and not shutil.which('npu-smi') and re.search(r'/vllm-ascend:v[0-9]',a.base_image):
            a.soc='a3' if '-a3' in a.base_image.rsplit('/',1)[-1] else 'a2'
        else:a.soc=detect()
    base=choose_base(a.soc,a.base_image,a.version)
    suffix=('-full-nz' if a.build_fast else '-nz') if a.nz8 else ''
    if a.nz5:suffix+='-draft'
    if a.stream_ep:
        if a.build_fast and not suffix:suffix='-full'
        suffix+='-stream-ep'
    if a.share8:suffix+='-w8'
    if a.boundary:suffix+='-fused'
    if a.paged:suffix+='-paged'
    if a.dual:suffix+='-dq'
    if a.reuse:suffix+='-reuse'
    if a.core:suffix+='-core'
    a.image=a.image or 'dsv41-8rank:'+a.soc+'-openeuler'+suffix
    if base==a.image or a.image.startswith('-'):p.error('choose a distinct target image')
    rev=revision()
    plan=dict(soc=a.soc,base_image=base,image=a.image,revision=rev,devices=ids,profiles=profiles,
              lengths=lens,tokens=a.tokens,repeat=a.repeat,context=a.context,seed=a.seed,
              temperature=a.temperature,draft=a.draft,memory=a.memory,trust_remote_code=a.trust_remote_code,diagnose=a.diagnose,operators=a.operators)
    plan['weights']=a.weights
    if a.real_scenes:plan['real_scenes']=True
    if a.a3_ep_allgather:plan['a3_ep_allgather']=True
    if a.ep_prefetch:
        plan['ep_prefetch']=dict(plan=a.ep_prefetch,sources=prefetch_sources())
        if a.ep_aiv:
            plan['ep_prefetch']['requested_expansion']='AIV'
        if a.ep_shared_d84:
            plan['ep_prefetch']['d84_sources']=shared_d84_sources()
        if a.ep_sparse6:
            plan['ep_prefetch']['sparse6_sources']=sparse6_sources()
        if a.ep_bitmap:
            plan['ep_prefetch'].update(bitmap=a.ep_bitmap,bitmap_sources=bitmap_sources())
        if a.ep_fast8:
            plan['ep_prefetch'].update(fast8=a.ep_fast8,fast8_schedule=a.ep_fast8_schedule,
                                       fast8_sources=fast8_sources(a.ep_fast8_schedule))
    if a.prepare_t6 or a.compile_probe:
        if a.compile_probe:plan['compile_probe']=a.compile_probe
        if a.prepare_t6:plan['prepare_t6']=a.prepare_t6
        plan['prepare_cpu']=a.prepare_cpu
        if a.worker_launch:
            plan['worker_launch']=hashlib.sha256((ROOT/'deploy/ascend/quick910.py').read_bytes()).hexdigest()
        if a.prepare_events:plan['prepare_events']=True
        plan['prepare_trace']=a.prepare_trace
        plan['prepare_overlay']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in PREPARE_FILES}
    if a.triton_cache or a.prepare_t6:
        plan['triton_cache'] = a.triton_cache
    if a.engram_nodes:plan['engram_nodes']=engram_plan(a.engram_nodes)
    if a.paired_dummy:plan['paired_dummy']=True
    if a.eval_prompts:plan['evaluation']=a.eval_spec
    if a.eval_prepare_t6:plan['eval_prepare_t6']=a.eval_prepare_t6
    plan['hccl_mode']=a.hccl_mode
    plan['sum_method']=a.sum_method
    plan['rank_trace']=a.rank_trace
    plan['record_routes']=a.record_routes
    if a.core:plan['kernel_cores']=a.kernel_cores
    if a.suite:
        plan.update(suite=a.suite,build_profiles=profiles.copy())
        if a.dual:
            plan['profiles_if_k288']=suite_profiles(a.suite,288)
    if a.action!='build' and a.model is not None:
        a.model=a.model.resolve(strict=True)
        plan['checkpoint']=dummy_snapshot(a.model) if a.weights=='dummy' else validate(a.model)
    if a.action=='plan':
        print(json.dumps(plan,indent=2))
        return
    if a.action!='build' and a.model is None:p.error('--model or MODEL_DIR required')
    if a.action in ('all','build'):
        print('Building',a.image,'from',base,flush=True)
        build(a,base,rev)
        if a.action=='build':return
    image=json.loads(capture([a.docker,'image','inspect',a.image]))[0]
    labels=image['Config']['Labels'] or {}
    if labels.get('io.dsv41.soc')!=a.soc:raise ValueError('image SoC mismatch, rebuild for this node')
    if (a.weights=='dummy' or a.eval_prompts) and labels.get('io.dsv41.weights-v2')!='1':
        raise ValueError('Rebuild the image for --weights dummy or --eval-prompts')
    if a.sum_method!='native' and labels.get('io.dsv41.hidden-sum')!='1':
        raise ValueError('Rebuild the image for hidden sum probes')
    if a.hccl_mode=='deterministic' and labels.get('io.dsv41.hccl-deterministic')!='1':
        raise ValueError('Rebuild the image for deterministic reductions')
    if a.hccl_mode!='inherit' and labels.get('io.dsv41.hccl-mode')!='1':
        raise ValueError('Rebuild the image before using --hccl-mode')
    if a.action!='check' and a.aux and labels.get('io.dsv41.aux')!='1':
        raise ValueError('rebuild the image to include auxiliary patches')
    if a.action!='check' and a.share8 and labels.get('io.dsv41.share8')!='1':
        raise ValueError('rebuild the image with a W8A8 shared profile')
    if a.action!='check' and a.wkv and labels.get('io.dsv41.wkv')!='1':
        raise ValueError('rebuild the image with a WKV profile')
    if a.action!='check' and a.boundary and labels.get('io.dsv41.boundary')!='1':
        raise ValueError('rebuild the image with a fused profile')
    if a.action!='check' and a.paged and labels.get('io.dsv41.paged')!='1':
        raise ValueError('rebuild the image with paged attention')
    if a.action!='check' and a.sparse and labels.get('io.dsv41.sparse')!='1':
        raise ValueError('rebuild the image with sparse attention')
    if a.action!='check' and a.inverse and labels.get('io.dsv41.inverse')!='1':
        raise ValueError('rebuild the image with fused inverse RoPE')
    if a.action!='check' and a.shared_add and labels.get('io.dsv41.shared-add')!='1':
        raise ValueError('rebuild the image with fused shared add')
    if a.action!='check' and a.dual and labels.get('io.dsv41.dual')!='1':
        raise ValueError('rebuild the image with dual quantization')
    if a.action!='check' and a.reuse and labels.get('io.dsv41.reuse')!='1':
        raise ValueError('rebuild the image with the reuse profile')
    if a.action!='check' and a.core and labels.get('io.dsv41.core')!='1':
        raise ValueError('rebuild the image with the core profile')
    if a.action!='check' and any(k in EP_GRIDS for k in profiles) and labels.get('io.dsv41.ep-grid')!='1':
        raise ValueError('rebuild the image with the EP8 core profile')
    if a.action!='check' and any(k in TP_OVERLAP for k in profiles) and labels.get('io.dsv41.tp-overlap')!='1':
        raise ValueError('rebuild the image with TP8 overlap support')
    if a.action!='check' and any(k in EP_OVERLAP for k in profiles) and labels.get('io.dsv41.ep-overlap')!='1':
        raise ValueError('rebuild the image with EP8 overlap support')
    if a.action!='check' and any(k in TAIL_PROFILES for k in profiles) and labels.get('io.dsv41.tail')!='1':
        raise ValueError('rebuild the image with tail support')
    if a.record_routes and labels.get('io.dsv41.record-routes')!='1':
        raise ValueError('rebuild this image before using --record-routes')
    if a.rank_trace and labels.get('io.dsv41.rank-trace')!='1':
        raise ValueError('rebuild this image before using --rank-trace')
    if a.operators and labels.get('io.dsv41.operators')!='1':
        raise ValueError('rebuild this image before using --operators')
    if a.diagnose and labels.get('io.dsv41.diagnose')!='1':
        raise ValueError('rebuild this image before using --diagnose')
    if a.action!='check' and a.nz8 and labels.get('io.dsv41.nz8')!='1':
        raise ValueError('rebuild the image with --profiles including nz or fast-qb-wo-nz')
    if a.action!='check' and a.nz5 and labels.get('io.dsv41.nz5')!='1':
        raise ValueError('rebuild the image with --profiles including nz-draft or fast-qb-wo-nz-draft')
    if a.action!='check' and a.stream_ep and labels.get('io.dsv41.stream-ep')!='1':
        raise ValueError('rebuild the image with a stream-ep profile')
    if a.action!='check' and needs_fast and labels.get('io.dsv41.kernels')!='1':
        raise ValueError('image was built without kernels')
    a.image_id=image['Id']
    if a.triton_cache:
        plan['triton_volume'] = triton_volume(a.soc, a.image_id)
    plan.update(image_id=a.image_id,image_revision=labels['org.opencontainers.image.revision'])
    plan['base_image']=labels['io.dsv41.base']
    choose_base(a.soc,plan['base_image'],a.version)
    if a.base_image and a.base_image!=plan['base_image']:
        raise ValueError('Base image differs from the built image label. Rebuild or remove --base-image.')
    print(json.dumps(plan,indent=2),flush=True)
    dest=(a.output or ROOT/'runs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])).resolve()
    if dest==a.model or a.model in dest.parents or ':' in str(dest)+str(a.model):
        p.error('output must be outside model directory, paths cannot contain colons')
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    print('Output',dest,flush=True)
    (dest/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if a.weights=='dummy':
        with tempfile.TemporaryDirectory(prefix='dsv41-meta-') as folder:
            if dummy_snapshot(a.model,folder)!=plan['checkpoint']:
                raise ValueError('Model metadata changed since planning')
            a.model=Path(folder)
            run_profiles(a,ids,profiles,plan,dest)
    else:
        run_profiles(a,ids,profiles,plan,dest)


def run_profiles(a,ids,profiles,plan,dest):
    if getattr(a,'ep_prefetch',None):
        a.ep_library=build_prefetch(a,plan,dest)
    flags=runtime_flags(a,ids)
    needs_tp8=any(not p.endswith('-ep') for p in profiles)
    a.tp8_w2_k=None if needs_tp8 else 2304
    folder=dest/'check'
    folder.mkdir()
    run_one(a,flags,folder,'check')
    if needs_tp8:
        a.tp8_w2_k=json.loads((folder/'done.json').read_text()).get('tp8_w2_k')
        if a.tp8_w2_k not in (288,320):
            raise RuntimeError('Missing TP8 W4A8 W2 probe result. Rebuild the benchmark image.')
        print('TP8 W4A8 W2 physical K',a.tp8_w2_k,flush=True)
        if a.suite:
            profiles=suite_profiles(a.suite,a.tp8_w2_k)
            plan.update(profiles=profiles)
            (dest/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
            print('Selected profiles',','.join(profiles),flush=True)
        elif a.dual and a.tp8_w2_k!=320:
            raise ValueError('Dual quantization requires TP8 W2 physical K=320. Use fast-qb-wo-paged for K=288.')
    if a.action!='check':
        from report import report
        for profile in profiles:
            folder=dest/profile
            folder.mkdir()
            run_one(a,flags,folder,profile)
            if getattr(a,'ep_shared_d84',False):
                verify_d84(json.loads((folder/'canary.json').read_text())['details'],
                           sparse6=getattr(a,'ep_sparse6',False))
            if getattr(a,'prepare_t6',None):
                saved=json.loads((folder/'prepare.json').read_text())
                if saved['candidate']!=a.prepare_t6 or saved['profile']!=profile:
                    raise ValueError('Missing or incorrect T6 crossover result')
            if a.suite=='first-ep' and profile==OVERLAP_EP and not a.diagnose:
                # Retain a standalone result before the second checkpoint load.
                report(dest,[profile])
                print('FIRST_EP observation only. Native comparison pending.',flush=True)
        report(dest)


def verify_d84(rows, *, sparse6=False):
    if (sorted(r['rank'] for r in rows)!=list(range(8)) or
            any(r['hooks']['share8'].get('d84_t6')!=40 for r in rows)):
        raise RuntimeError('Missing captured T6 D84 coverage on 40 layers and eight ranks')
    if sparse6:
        from report import SPARSE_CHECKS
        for row in rows:
            stats=row['hooks'].get('paged910',{})
            if stats.get('rejected') or any(stats.get(k)!=v for k,v in (
                    ('sparse_c1',20),('sparse_c2',18),('sparse_checked',SPARSE_CHECKS),
                    ('gathers',8),('reused',30))):
                raise RuntimeError('Missing T6 sparse attention coverage on rank '+str(row['rank']))


if __name__=='__main__':
    try:main()
    except subprocess.CalledProcessError as e:
        sys.exit(e.output or str(e))
    except (ValueError,RuntimeError,OSError,subprocess.TimeoutExpired) as e:
        sys.exit(str(e))
