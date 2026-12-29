"""Measure V2 scheduling and graph replay on partial TP8 workers."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean


def emit(**data):
    print('SHARD_RESULT '+json.dumps(data,allow_nan=False,separators=(',',':')),flush=True)


def steps(item):
    rows=item['rows']
    def steady(r):
        return (r['t'],r['k'],r['new'])==(6,5,0)
    ok=[i for i in range(len(rows)-1) if steady(rows[i]) and steady(rows[i+1])]
    assert all(rows[i]['target_graph']==6 and rows[i]['draft_graph']==5 for i in ok)
    ms=[(rows[i+1]['ns']-rows[i]['ns'])/1e6 for i in ok[3:-3]]
    assert ms and min(ms)>0
    return ms


def crossover(llm, sampling, tok, a, engine, warm):
    """Match the eight-device ordinary requests and crossover in one engine."""
    from diagnostics import _spans
    from prepare_pair import run
    from report import measure, ranks, save
    folder=a.prepare_output
    n=a.physical
    save(folder/'canary.json',warm)
    with (folder/'requests.jsonl').open('x') as f:
        for length in (128,2048):
            ids=engine.prompt(tok,length)
            for i in range(a.repeat):
                req=engine.generate(llm,sampling,ids,a.tokens,1.,77+i)
                spans=measure(req,a.profile,'graph',physical=n)
                print(json.dumps(req,allow_nan=False),file=f,flush=True)
                print('Measured',length,i,'step_ms',mean(spans[0]),flush=True)
    params=argparse.Namespace(**vars(a),draft='graph',weights='dummy',seed=77,
                              temperature=1.,lengths='128,2048')
    run(llm,sampling,tok,params,folder,engine.generate,engine.prompt,warm,physical=n)
    # Do not insert diagnostic events between ordinary and crossover samples.
    events=[]
    for length in (128,2048):
        llm.collective_rpc('lx_fetch',args=('events',))
        req=engine.generate(llm,sampling,engine.prompt(tok,length),96,1.,77)
        durations=measure(req,a.profile,'graph',physical=n)
        details=ranks(req['details'],physical=n)
        parts=[_spans(item,'graph') for item in details]
        if any(len(x)!=len(durations[0]) for x in parts+durations):
            raise RuntimeError('Unaligned partial-shard T6/T5 spans')
        # Preserve relative host clocks alongside NPU intervals for offline
        # diagnostics.worker_clocks, without attaching a profiler to timings.
        events.append(dict(prompt=length,parts=parts,details=details))
        emit(kind='diagnostic',prompt=length,parts=parts)
    save(folder/'events.json',events)


def launch(a):
    from comm910 import apply_mode
    hccl_env=apply_mode(a.hccl_mode)
    import engine
    from diagnostics import _spans
    from report import (AUX_PROFILES, W8_PROFILES, WKV_PROFILES, BOUNDARY_PROFILES, PAGED_PROFILES,
                        REUSE_PROFILES, check_hooks, check_limit)
    from vllm import LLM, SamplingParams
    for key in list(os.environ):
        if key.startswith('LX_'):
            del os.environ[key]
    os.environ.update(LX_PATCH='shard910',LX_SHARD8='1',DSV41_REAL_BENCH='1')
    if a.prepare_t6:
        os.environ['LX_SHARD_PREPARE']=str(a.physical)
    if not a.profile.endswith('-ep'):
        os.environ['LX_SHARD_LAYOUT']='tp'
        if a.w2_k==320:
            os.environ['LX_TP8_W2_PAD']='1'
    if a.sum_method!='native':
        os.environ['LX_SHARD_SUM']=a.sum_method
    if a.engram_nodes:
        os.environ['LX_ENGRAM_NODES']=a.engram_nodes
    engine.configure_profile(a,prefix='shard910,')
    if a.profile in REUSE_PROFILES and (not a.reject or a.shared_stream or a.validate_aux):
        raise ValueError('Use --reject and the standard worker streams with the reuse profile')
    if a.resident_w1 or a.draft_bias:
        if (a.profile != 'fast-qb-wo-add-dq' or a.w2_k != 320 or not a.reject
                or a.shared_stream or a.validate_aux):
            raise ValueError('Use --profile fast-qb-wo-add-dq --reject with W2 K=320')
        if a.resident_w1:
            os.environ['LX_SHARD_RESIDENT'] = '1'
        if a.draft_bias:
            os.environ['LX_PATCH'] += ',bias910'
    if a.profile in AUX_PROFILES:
        if a.extras:
            raise ValueError('Aux profiles already include the extra patches')
        a.extras=engine.AUX_PATCHES
    elif a.extras:
        valid={'meta910','engram910','scan910','dynamic910'}
        if not set(a.extras.split(',')) <= valid:
            raise ValueError('Unsupported extra patch')
        os.environ['LX_PATCH']+=','+a.extras
        os.environ['LX_QSLI_TABLE']='1'
    if a.share:
        if a.profile in W8_PROFILES:
            raise ValueError('W8 profile already selects the shared MLP modes')
        os.environ['LX_PATCH']+=',share8'
        os.environ['LX_SHARE_MODE']=a.share
    if os.environ.get('LX_SHARE_MODE') and a.shared_stream:
        raise ValueError('The specialized shared MLP is serial')
    if a.wkv:
        if a.profile in WKV_PROFILES:
            raise ValueError('WKV profile already selects the Engram split')
        os.environ['LX_PATCH']+=',engram_tp8'
        os.environ['LX_WKV_NZ']='1' if a.wkv=='nz' else '0'
    if a.validate_aux:
        os.environ.update(LX_META_TEST='1',LX_ENGRAM_CHECK='1')
    if a.dual is not None:
        if a.profile!='fast-qb-wo-fused-wkv' or a.w2_k!=320:
            raise ValueError('The dual-quantizer probe expects pure TP8, W2 K=320 and fused WKV')
        os.environ['LX_DUAL_MODE']=str(a.dual)
    if a.profile in PAGED_PROFILES and (a.paged or a.prefix):
        raise ValueError('Profile already selects paged attention')
    if a.prefix:
        a.paged=True
        os.environ['LX_PAGED_PREFIX']='1'
    if a.paged:
        os.environ['LX_PATCH']+=',paged910'
    if a.boundary:
        if a.profile in BOUNDARY_PROFILES or a.profile not in W8_PROFILES:
            raise ValueError('Use --boundary only with the original W8 or WKV profiles')
        os.environ['LX_PATCH']+=',boundary910'
        os.environ['LX_BOUNDARY']=a.boundary
    n=a.physical
    model=a.model.resolve()
    metadata=json.loads((model/'config.json').read_text())
    cfg=metadata.get('text_config',metadata)
    assert cfg['engram_vocab_size']==8192 and cfg['num_hidden_layers']==40
    if a.prepare_t6:
        from weights import dummy_snapshot
        from placement910 import engram_plan
        nodes=engram_plan(a.engram_nodes)
        snapshot=dummy_snapshot(model,mounted=True)
        a.prepare_output.mkdir(parents=True,exist_ok=True)
        for name in ('prepare.json','prepare.jsonl','prepare-cpu.jsonl','prepare-events.jsonl','requests.jsonl',
                     'canary.json','inspection.json','shard.json','events.json'):
            if (a.prepare_output/name).exists():
                raise FileExistsError(a.prepare_output/name)
    opts=engine.llm_options(argparse.Namespace(profile=a.profile,context=8192,memory=.91,
                                              weights='dummy',trust_remote_code=False,draft='graph'))
    opts.update(model=str(model),worker_extension_cls='shard910.ShardTiming',
                tensor_parallel_size=n,load_format='dummy',kv_cache_memory_bytes=1024*1024**2)
    if n==1:
        opts.pop('distributed_executor_backend')
    opts['engram_config']['cpu_offload']=not a.device_engram
    if a.shared_stream:
        opts['additional_config']['multistream_overlap_shared_expert']=True
    if not a.reject:
        opts['speculative_config'].update(rejection_sample_method='synthetic',synthetic_acceptance_length=4.661)
    llm=LLM(**opts)
    inspection=sorted(llm.collective_rpc('lx_install',args=(False,)),key=lambda x:x['rank'])
    shards=sorted(llm.collective_rpc('lx_shard'),key=lambda x:x['rank'])
    assert [s['rank'] for s in inspection]==[s['rank'] for s in shards]==list(range(n))
    if any(s.get('hccl_env')!=hccl_env for s in inspection):
        raise RuntimeError('Worker HCCL settings do not match the launch configuration')
    if (a.draft_bias or a.profile in REUSE_PROFILES) and any(s.get('bias_steps') != list(range(5)) for s in shards):
        raise RuntimeError('Missing one or more captured draft-bias steps')
    if a.sum_method!='native':
        proof=[s.get('reduction') for s in shards]
        if any(v!=dict(method=a.sum_method,world=2,t5=7,t6=243) for v in proof):
            raise RuntimeError(f'Incomplete T5 or T6 SUM coverage {proof}')
    emit(kind='config',logical=8,physical=n,profile=a.profile,engram_cpu=not a.device_engram,
         hccl_env=hccl_env,hccl_mode=a.hccl_mode,sum_method=a.sum_method,
         load='dummy',extras=a.extras,validate_aux=a.validate_aux,engram_vocab_size=cfg['engram_vocab_size'],
         share=a.share,wkv=a.wkv,boundary=a.boundary,dual=a.dual,paged=a.paged,prefix=a.prefix,
         synthetic=None if a.reject else 4.661,shared_stream=a.shared_stream,
         resident_w1=a.resident_w1 or (a.profile in REUSE_PROFILES and not a.profile.endswith('-ep')),
         draft_bias=a.draft_bias or a.profile in REUSE_PROFILES,
         memory_gib=[s['memory']/2**30 for s in inspection],shards=shards)
    tok=llm.get_tokenizer()
    warm=engine.generate(llm,SamplingParams,engine.prompt(tok,128),64,0.,77)
    emit(kind='warm',output=warm['output_sha256'])
    if a.prepare_t6:
        from board import classify
        from report import check_inspection,save
        soc=classify(inspection[0]['chip'])
        if soc not in ('a2','a3'):
            raise ValueError('Expected an A2 or A3 device')
        check_inspection(inspection,a.profile,soc,2304,hccl_env,engram_nodes=nodes,physical=n)
        save(a.prepare_output/'inspection.json',inspection)
        save(a.prepare_output/'shard.json',dict(logical=8,physical=n,profile=a.profile,
             hccl_env=hccl_env,shards=shards,engram_nodes=nodes,soc=soc,
             kernel_cores=a.kernel_cores,kv_cache_memory_bytes=opts['kv_cache_memory_bytes'],
             snapshot=snapshot,versions=engine.versions()))
        return crossover(llm,SamplingParams,tok,a,engine,warm)
    for length in [128,2048]:
        ids=engine.prompt(tok,length)
        for k in range(a.repeat):
            r=engine.generate(llm,SamplingParams,ids,a.tokens,1.,77+k)
            details=sorted(r['details'],key=lambda x:x['rank'])
            assert [s['rank'] for s in details]==list(range(n))
            for item in details:
                check_hooks(item,a.profile,probe_shared=bool(a.share),
                            probe_dual=a.dual,probe_paged='prefix' if a.prefix else a.paged,
                            probe_wkv=bool(a.wkv) or a.profile in WKV_PROFILES,probe_boundary=a.boundary)
                if a.profile in AUX_PROFILES:
                    for row in item['rows']:
                        if (row['t'],row['k'],row['new'])==(6,5,0):
                            check_limit(row)
                assert not item['events'] and not item['checks']
            values=[steps(s) for s in details]
            assert all(len(ts)==len(values[0]) for ts in values)
            emit(kind='timing',prompt=length,tokens=a.tokens,seed=77+k,ms=values,
                 upper=[row.get('graph_limit',0) for row in details[0]['rows']] if 'dynamic910' in a.extras else [],
                 hbm=[dict(s.get('memory',{}),peak=s['peak']) for s in details],
                 output=r['output_sha256'],counters=r['counters'],decode_s=r['decode_s'],
                 hooks=[s['hooks'] for s in details] if not k else [])
            print('SHARD8 step',length,k,len(values[0]),list(map(mean,values)),flush=True)
        llm.collective_rpc('lx_fetch',args=('events',))
        r=engine.generate(llm,SamplingParams,ids,96,1.,77)
        parts=[]
        for item in sorted(r['details'],key=lambda x:x['rank']):
            intervals=_spans(item,'graph')
            assert len(intervals)==len(steps(item))
            parts.append(intervals)
            print('SHARD8 events',length,item['rank'],len(intervals),[round(mean(row),5) for row in zip(*intervals)],flush=True)
        emit(kind='diagnostic',prompt=length,parts=parts)
    for size,path in ((128,a.profdir),(2048,a.profdir_long)):
        if path is None:
            continue
        # Separate request after all wall-time samples and event diagnostics.
        ids=engine.prompt(tok,size)
        llm.collective_rpc('lx_rank0_profile',args=(str(path.resolve()),a.rank_trace))
        try:
            engine.generate(llm,SamplingParams,ids,64,1.,77)
        finally:
            llm.collective_rpc('lx_rank0_profile',args=('',a.rank_trace))


    if a.record_routes:
        from route_data import collect
        a.record_routes.mkdir(parents=True,exist_ok=False)
        a.lengths='128,2048'
        a.temperature=1.
        a.seed=77
        collect(llm,engine.generate,engine.prompt,SamplingParams,tok,a,a.record_routes,n)


def options(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('physical',type=int,choices=(1,2,4))
    p.add_argument('--model',type=Path,default=Path('models/e384'))
    p.add_argument('--tokens',type=int,default=512)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--prepare-t6',choices=['compare'],help='partial EP8 off/fused/single crossover')
    p.add_argument('--prepare-output',type=Path,help='directory for crossover and raw request evidence')
    p.add_argument('--prepare-cpu',action='store_true',help='append separate untimed host diagnostics')
    p.add_argument('--prepare-events',action='store_true',help='append candidate event diagnostics with --prepare-cpu')
    p.add_argument('--engram-nodes',help='eight-entry logical placement, uses the first N ranks')
    p.add_argument('--device-engram',action='store_true')
    p.add_argument('--share',help='W8A8 shared expert up,down modes')
    p.add_argument('--boundary',choices=['qa','gate','both'])
    p.add_argument('--dual',type=int,choices=range(6))
    p.add_argument('--paged',action='store_true')
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--wkv',choices=['nz','nd'],help='split replicated Engram projection over logical TP ranks')
    p.add_argument('--shared-stream',action='store_true',help='test the v0.35 multistream shared expert path')
    p.add_argument('--reject',action='store_true',help='exercise the real rejection sampler with dummy logits')
    p.add_argument('--resident-w1',action='store_true',help='use the separate TP8 T6 W1 probe library')
    p.add_argument('--draft-bias',action='store_true',help='fold draft Markov bias into the two categorical kernels')
    p.add_argument('--validate-aux',action='store_true',help='run eager host comparisons, invalidates timings')
    p.add_argument('--extras',default='',help='comma-separated extra experiments')
    p.add_argument('--record-routes',type=Path,help='write separate untimed route samples in a new directory')
    p.add_argument('--rank-trace',action='store_true',help='capture each physical rank under its own profile directory')
    p.add_argument('--profdir',type=Path,help='optional Level0 capture for rank 0 only')
    p.add_argument('--profdir-long',type=Path,help='independent Level0 capture for L=2048, rank 0 only')
    p.add_argument('--w2-k',type=int,choices=(288,320),default=320)
    p.add_argument('--kernel-cores',choices=('auto','20','24'),default='auto')
    p.add_argument('--sum-method',choices=('native','gather','fp32'),default='native')
    p.add_argument('--hccl-mode',choices=('inherit','default','aiv','deterministic'),default='inherit')
    p.add_argument('--profile',choices=['native-ep','fast-qb-ep','fast-qb-stream-ep','fast-qb-wo-stream-ep',
                                        'native','nz','nz-draft','fast-qb','fast-qb-wo','fast-qb-wo-nz-draft',
                                        'fast-qb-wo-stream-aux-ep','fast-qb-wo-nz-draft-aux',
                                        'fast-qb-wo-stream-aux-w8-ep','fast-qb-wo-nz-draft-aux-w8',
                                        'fast-qb-wo-stream-aux-w8-wkv-ep','fast-qb-wo-nz-draft-aux-w8-wkv',
                                        'fast-qb-wo-fused','fast-qb-wo-fused-ep',
                                        'fast-qb-wo-fused-wkv','fast-qb-wo-fused-wkv-ep',
                                        'fast-qb-wo-paged','fast-qb-wo-paged-dq','fast-qb-wo-paged-ep',
                                        'fast-qb-wo-sparse','fast-qb-wo-sparse-dq','fast-qb-wo-sparse-ep',
                                        'fast-qb-wo-inverse','fast-qb-wo-inverse-dq','fast-qb-wo-inverse-ep',
                                        'fast-qb-wo-add','fast-qb-wo-add-dq','fast-qb-wo-add-ep',
                                        'fast-qb-wo-reuse-dq','fast-qb-wo-core-dq','fast-qb-wo-core-ep',
                                        'fast-qb-wo-overlap-ep','fast-qb-wo-overlap-dq',
                                        'fast-qb-wo-tail-ep','fast-qb-wo-tail-dq'],default='native-ep')
    a=p.parse_args(argv)
    from report import CORE_PROFILES
    if a.prepare_events and not (a.prepare_t6 and a.prepare_cpu):
        p.error('--prepare-events requires --prepare-t6 compare and --prepare-cpu')
    if a.prepare_t6:
        if not __debug__ or (a.profile not in ('fast-qb-wo-overlap-ep','fast-qb-wo-tail-ep')
                or not a.reject or a.tokens<64 or a.repeat<2 or a.prepare_output is None
                or a.device_engram or a.share or a.boundary or a.dual is not None or a.paged
                or a.prefix or a.wkv or a.shared_stream or a.resident_w1 or a.draft_bias
                or a.validate_aux or a.extras or a.record_routes or a.profdir or a.profdir_long
                or a.sum_method!='native'):
            p.error('--prepare-t6 requires unmodified dummy overlap/tail EP shards, --reject, '
                    '--tokens >=64, --repeat >=2, --prepare-output and enabled assertions')
    elif a.physical==4:
        p.error('Four physical ranks require --prepare-t6 compare')
    elif a.prepare_output is not None or a.prepare_cpu or a.engram_nodes is not None:
        p.error('--prepare-output, --prepare-cpu and --engram-nodes require --prepare-t6')
    if a.sum_method!='native' and (a.physical!=2 or a.profile not in CORE_PROFILES or not a.reject):
        p.error('--sum-method requires two physical ranks, a core profile and --reject')
    if a.kernel_cores!='auto' and a.profile not in CORE_PROFILES:
        p.error('--kernel-cores is only used by the core profile')
    if a.rank_trace and (a.physical!=2 or not a.profdir or not a.profdir_long):
        p.error('--rank-trace requires two physical ranks and both profile directories')
    if a.profdir and a.profdir_long and a.profdir.resolve()==a.profdir_long.resolve():
        p.error('Use separate output directories for the two profiles')
    return a


if __name__=='__main__':
    launch(options())
