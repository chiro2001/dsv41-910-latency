"""Task 06: scale a fixed logical EP8 workload through 1, 2, 4 and 8 physical B3 ranks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
import uuid

import host
from weights import dummy_snapshot, require
from diagnostics import stages
from prepare_pair import describe
from b3_host import host_budget
from report import ACCEPTED, DRAFTS

STAGES = {'one':1,'two':2,'four':4,'eight':8}
PROFILE = 'fast-qb-wo-overlap-ep'
PROFILES = (PROFILE, 'fast-qb-wo-tail-ep')
MODES = ('off', 'fused', 'single')
CAPABILITIES = ('weights-v2','core','ep-grid','ep-overlap','kernels','stream-ep','reuse',
                'aux','share8','wkv','boundary','paged','sparse','inverse','shared-add','diagnose')
EXTRA = ('probes/engine8/run.py', 'probes/engine8/shard910.py',
         'deploy/ascend/report.py', 'deploy/ascend/placement910.py',
         'deploy/ascend/inside.sh')


SAMPLE_FILE = 'probes/engine8/draft_sample910.py'
SHARD_FILE = 'probes/engine8/shard910.py'


def extras(a):
    if not getattr(a,'draft_sample',False):
        return EXTRA
    require(a.stage in ('plan','one') and a.standalone and profile_of(a)==PROFILES[1]
            and a.hccl_mode=='inherit', 'Draft sampler requires standalone one, tail-ep and inherit')
    return (*EXTRA, SAMPLE_FILE)


def profile_of(a):
    prof = getattr(a, 'profile', PROFILE)
    require(prof in PROFILES, 'Unsupported profile: ' + str(prof))
    return prof


def workload(a):
    return ['--profile', profile_of(a), '--kernel-cores', '20', '--tokens', '256',
            '--repeat', '4', '--hccl-mode', getattr(a, 'hccl_mode', 'inherit'),
            '--prepare-t6', 'compare', '--prepare-cpu', '--prepare-events',
            '--engram-nodes', a.nodes]


def shard_command(a, image_id, ids, metadata, dest, name):
    flags = host.runtime_flags(a, ids) + host.prepare_overlay()
    if getattr(a,'draft_sample',False):
        require(len(ids)==1, 'Expected one physical B3 rank')
    for path in extras(a):
        src = host.ROOT / path
        require(src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(host.ROOT)
                and ':' not in str(src), 'Bad overlay file: '+path)
        target = path
        if getattr(a,'draft_sample',False):
            if path == SHARD_FILE:
                target = 'probes/engine8/base_shard910.py'
            elif path == SAMPLE_FILE:
                target = SHARD_FILE
                flags.extend(['-e','DSV41_DRAFT_SAMPLE=1'])
        flags.extend(['-v', f'{src}:/opt/dsv41/{target}:ro'])
    return [a.docker, 'run', '--pull=never', '--rm', '--name', name,
            '--network=host', '--ipc=host', '--ulimit', 'memlock=-1:-1', '--init',
            *flags, '-v', f'{metadata}:/weights:ro', '-v', f'{dest}:/results:rw',
            '-v', host.triton_volume('a2', image_id)+':/opt/dsv41/cache/triton:rw',
            '-e', 'DSV41_TRITON_VOLUME=1', image_id,
            'bash', '/opt/dsv41/deploy/ascend/inside.sh', 'shard-prepare', str(len(ids)), *workload(a)]


def eight_command(a, image_id, dest):
    require(not getattr(a,'draft_sample',False), 'No eight-rank sampler overlay')
    extra = workload(a)
    extra[0] = '--profiles'
    return [sys.executable, '-B', str(host.ROOT/'deploy/ascend/host.py'), 'run',
            '--soc', 'a2', '--version', '0.35', '--offline', '--runtime', a.runtime,
            '--docker', a.docker, '--image', image_id, '--model', str(a.model),
            '--weights', 'dummy', '--devices', a.devices, '--sum-method', 'native',
            '--context', '8192', '--draft', 'graph', '--memory', '0.90', '--seed', '77',
            '--temperature', '1', '--lengths', '128,2048', '--timeout', str(a.timeout),
            '--triton-cache', '--diagnose', '--output', str(dest), *extra]


def plan(a):
    overlay = extras(a)
    ids = host.devices(a.devices)
    require(a.timeout > 0, 'Invalid timeout')
    nodes = host.engram_plan(a.nodes)
    require(nodes is not None, 'Supply the same eight allocation nodes as the reference')
    require(a.image and not a.image.startswith('-'), 'Supply the assembled image via IMG_H or --image')
    image, = json.loads(host.capture([a.docker, 'image', 'inspect', a.image]))
    labels = image['Config']['Labels'] or {}
    require(labels.get('io.dsv41.soc')=='a2' and all(labels.get('io.dsv41.'+key)=='1'
            for key in CAPABILITIES),
            'Need an assembled A2 overlap-ep image with dummy support')
    base = labels['io.dsv41.base']
    require(base.split('/')[-1] in ('vllm-ascend:v0.35.0rc1-openeuler','vllm-ascend:v0.35.0-openeuler'),
            'Expected an A2 vLLM-Ascend 0.35 openEuler base')
    host.triton_volume('a2', image['Id'])
    return dict(image_id=image['Id'], base=base, revision=host.revision(), devices=ids,
                runtime=a.runtime, nodes=nodes, checkpoint=dummy_snapshot(a.model),
                workload=workload(a), files={p:hashlib.sha256((host.ROOT/p).read_bytes()).hexdigest()
                                            for p in (*host.PREPARE_FILES, *overlay)})


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def summary(folder, physical, profile=PROFILE):
    """Use only interleaved requests. Require both audit arms and the full request matrix."""
    result = read(folder/'prepare.json')
    require(result.get('physical', 8)==physical and result.get('logical',8)==8 and result['candidate']=='compare'
            and result['weights']=='dummy' and result['profile']==profile, 'Wrong crossover')
    out = dict(physical=physical, logical=8, observed_only=True, audit={}, lengths={})
    for mode, obj in [('single',result), ('fused',result['fused_audit'])]:
        out['audit'][mode] = {}
        for prefix in ('', 'long_'):
            counts = obj[prefix+'checked_steps']
            require(len(counts)==physical and min(counts)>0, 'Incomplete T6 audit')
            out['audit'][mode][prefix+'greedy_match'] = obj[prefix+'greedy_match']
            out['audit'][mode][prefix+'checked_steps'] = counts
    rows = [json.loads(s) for s in (folder/'prepare.jsonl').read_text().splitlines()]
    audits = [(n, mode) for n in (128,2048) for mode in ('single','fused')]
    for r,(n,mode) in zip(rows,audits):
        prefix = 'long_' if n==2048 else ''
        require((r['mode'],r['prompt'],r['seed'],r['temperature'],r['tokens'])==
                ('check-'+mode,n,77,0,64) and 'step_ms' not in r
                and [x['checked'] for x in r['coverage']]==out['audit'][mode][prefix+'checked_steps'],
                'Missing or mismatched T6 audit row')
    timed = rows[len(audits):]
    order = [(n, seed, mode) for n in (128,2048) for seed in range(77,81)
             for mode in (MODES if seed%2 else MODES[::-1])]
    require([(r['prompt'],r['seed'],r['mode']) for r in timed]==order, 'Missing or reordered request')
    for r in timed:
        require(r['tokens']==256 and r['temperature']==1 and len(r['rank_means'])==physical
                and len(r['coverage'])==(0 if r['mode']=='off' else physical)
                and all(x['fallback']==0 for x in r['coverage'])
                and all(math.isfinite(x) and x>0 for x in r['rank_means'])
                and math.isclose(mean(r['step_ms']),r['rank_means'][0]), 'Invalid timing or rank count')
    for n in ('128','2048'):
        rec = out['lengths'][n] = {}
        for m in MODES:
            xs = [r for r in timed if r['prompt']==int(n) and r['mode']==m]
            stats = describe([v for x in xs for v in x['step_ms']])
            data = result['lengths'][n][m]
            require(all(math.isclose(v,data[k]) for k,v in stats.items()), 'Timing summary mismatch')
            accept = 1+sum(r['counters'][ACCEPTED] for r in xs)/sum(r['counters'][DRAFTS] for r in xs)
            tps = mean(r['decode_tps'] for r in xs)
            require(math.isclose(accept,data['accept']) and math.isclose(tps,data['decode_tps']),
                    'Crossover counter summary mismatch')
            rec[m] = dict(**stats, accept=accept, decode_tps=tps,
                          seed_means=[mean(r['step_ms']) for r in xs])
            if m=='off':
                control = xs
            else:
                rec[m]['paired_ms_saved'] = [mean(x['step_ms'])-mean(y['step_ms']) for x,y in zip(control,xs)]
                rec[m]['same_output'] = [x['sha256']==y['sha256'] for x,y in zip(control,xs)]
                rec[m]['same_counters'] = [x['counters']==y['counters'] for x,y in zip(control,xs)]
    out['cpu'] = host_budget(folder,physical)
    events = read(folder/'events.json') if physical<8 else read(folder/'diagnostics.json')['timed']
    selected = [json.loads(s) for s in (folder/'prepare-events.jsonl').read_text().splitlines()]
    require([(r['mode'], r['prompt']) for r in selected]==[(m,n) for m in MODES[1:] for n in (128,2048)]
            and [r['prompt'] for r in events]==[128,2048], 'Missing event diagnostics')
    out['events'] = {mode:{} for mode in MODES}
    for r in events+selected:
        out['events'][r.get('mode','off')][str(r['prompt'])] = stages(r['details'],'graph',physical=physical)
    # CPU slow-rank histogram keys become strings in JSON.
    return json.loads(json.dumps(out, allow_nan=False))


def shard_summary(first, inputs, size):
    prof = inputs['workload'][1]
    path = first/'bench'/prof
    shard = read(path/'shard.json')
    require(shard['physical']==size and shard['logical']==8 and shard['soc']=='a2'
            and shard['profile']==prof and shard['kernel_cores']=='20'
            and shard['snapshot']==inputs['checkpoint'] and shard['engram_nodes']==inputs['nodes']
            and shard['kv_cache_memory_bytes']==2**30, 'Unexpected partial-rank launch')
    require([x['rank'] for x in shard['shards']]==list(range(size)), 'Incomplete physical world')
    sample = SAMPLE_FILE in inputs['files']
    require(not sample or (size==1 and prof==PROFILES[1]), 'Unexpected sampler recipe')
    for x in shard['shards']:
        if sample:
            require(x.get('draft_sample')==dict(fields=162, prepare=5, sample=5)
                    and x.get('bias_steps')==list(range(5)), 'Missing draft sample checks or capture')
        else:
            require('draft_sample' not in x, 'Unexpected draft sample overlay')
        for key in ('tp','ep'):
            group = x['groups'][key]
            require((group['physical'],group['logical'],group['rank'])==(size,8,x['rank'])
                    and (size==1 or 'hccl' in group['backend'].lower()), 'Unexpected partial group')
    return summary(path,size,prof)


def eight_bench_summary(bench, inputs):
    prof = inputs['workload'][1]
    actual = read(bench/'plan.json')
    require(actual['checkpoint']==inputs['checkpoint'] and actual['image_id']==inputs['image_id']
            and actual['devices']==inputs['devices'] and actual['kernel_cores']=='20'
            and actual['engram_nodes']==inputs['nodes'] and actual['profiles']==[prof]
            and actual['prepare_overlay']=={p:inputs['files'][p] for p in host.PREPARE_FILES},
            'Unexpected eight-rank launch')
    return summary(bench/prof,8,prof)


def eight_summary(last, inputs):
    return eight_bench_summary(last/'bench', inputs)


def stage_summary(folder, inputs, size):
    return eight_summary(folder,inputs) if size==8 else shard_summary(folder,inputs,size)


def compare(root, *, before=None, expected=None):
    inputs = read(root/'one'/'inputs.json')
    require(expected is None or inputs==expected, 'Reuse the exact 06A plan')
    results, gaps = {}, {}
    previous = None
    for name,size in STAGES.items():
        if name==before:
            break
        path = root/name
        if before is None and not path.exists():
            continue
        require(size==1 or previous and STAGES[previous]*2==size, 'Skipped a physical world')
        require(read(path/'inputs.json')==inputs, 'Mismatched image, overlay or metadata')
        data = stage_summary(path,inputs,size)
        require(read(path/'summary.json')==data, 'Incomplete or altered '+name+' result')
        results[name] = data
        if previous:
            gaps[name+'_minus_'+previous] = {
                n:{m:data['lengths'][n][m]['mean']-results[previous]['lengths'][n][m]['mean']
                   for m in MODES} for n in ('128','2048')}
        previous = name
    return dict(stages=results, observed_only=True, adjacent_delta_ms=gaps)


def run(a):
    from b3_clock import observe
    run_plan = plan(a)
    if a.stage=='plan':
        print(json.dumps(run_plan,indent=2))
        return
    image_id = run_plan['image_id']
    size = STAGES[a.stage]
    standalone = bool(getattr(a, 'standalone', False))
    if size>1 and not standalone:
        compare(a.output,before=a.stage,expected=run_plan)
    folder = a.output/a.stage
    bench = folder/'bench'
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(folder/'inputs.json', run_plan)
    ids = run_plan['devices'][:size]
    if size<8:
        dest = bench/profile_of(a)
        dest.mkdir(parents=True)
        name = 'dsv41-shard-'+uuid.uuid4().hex[:12]
        with tempfile.TemporaryDirectory(prefix='dsv41-one-') as source:
            require(dummy_snapshot(a.model,source)==run_plan['checkpoint'], 'Metadata changed')
            cmd = shard_command(a,image_id,ids,source,dest,name)
            with observe(ids,folder), (dest/'engine.log').open('x') as log:
                try:
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout,check=True)
                except (KeyboardInterrupt,subprocess.TimeoutExpired):
                    subprocess.run([a.docker,'stop','--time','20',name],check=False,timeout=60)
                    raise
    else:
        env = os.environ.copy()
        env.pop('BASE_IMAGE',None)
        with observe(ids,folder):
            subprocess.run(eight_command(a,image_id,bench),env=env,check=True)
    data = stage_summary(folder,run_plan,size)
    save(folder/'summary.json',data)
    if standalone:
        print(json.dumps(dict(stage=a.stage,standalone=True,
                              hccl_mode=getattr(a,'hccl_mode','inherit'),
                              lengths=data['lengths'],audit=data['audit']),indent=2,allow_nan=False))
        return
    result = compare(a.output)
    save(folder/'comparison.json',result)
    print(json.dumps(dict(stage=a.stage,lengths=data['lengths'],audit=data['audit'],
                          adjacent_delta_ms=result['adjacent_delta_ms']),indent=2,allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('plan',*STAGES,'report'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,default=os.getenv('MODEL_DIR'))
    p.add_argument('--image',default=os.getenv('IMG_H'))
    p.add_argument('--devices',default=os.getenv('DEVICES'))
    p.add_argument('--engram-nodes',dest='nodes',default=os.getenv('NODES'))
    p.add_argument('--runtime',choices=('auto','manual','ascend'),default='auto')
    p.add_argument('--profile',choices=PROFILES,default=PROFILE)
    p.add_argument('--hccl-mode',choices=('inherit','default','aiv','deterministic'),default='inherit')
    p.add_argument('--draft-sample', action='store_true',help='One B3 dummy shard only, draft sampler probe')
    p.add_argument('--standalone',action='store_true',
                   help='Run a single stage (e.g. four or eight) without requiring prior stages in --output')
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--docker',default='docker')
    a = p.parse_args()
    a.output = a.output.resolve()
    if a.stage=='report':
        print(json.dumps(compare(a.output),indent=2,allow_nan=False))
        return
    if not a.model or not a.devices or not a.nodes:
        p.error('Set MODEL_DIR, DEVICES and NODES, or provide the equivalent options')
    a.model = a.model.resolve(strict=True)
    require(a.output!=a.model and a.model not in a.output.parents and ':' not in str(a.output)+str(a.model),
            'Output must be outside the model directory, without colons')
    run(a)


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
