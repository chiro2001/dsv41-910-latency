"""Eight-rank, single-request DSpark benchmark. Invoked inside the image."""
import argparse
from copy import deepcopy
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter, monotonic_ns, sleep

from board import classify
from report import (AUX_PROFILES, W8_PROFILES, WKV_PROFILES, BOUNDARY_PROFILES, PAGED_PROFILES, SPARSE_PROFILES, DUAL_PROFILES, INVERSE_PROFILES, ADD_PROFILES, PROFILES,
                    NZ_PROFILES, NZ_DRAFT, STREAM_PROFILES, CORE_PROFILES, REUSE_PROFILES,
                    EP_OVERLAP, TP_OVERLAP, TAIL_PROFILES, TAIL_DQ, check_inspection, measure, save)
from weights import dummy_snapshot, require, validate

ROOT = Path('/results')
MODEL = Path('/weights')
EVAL = Path('/eval-prompts.jsonl')
PATCHES = 'kv910,slot910,qkv910,mhc.exact.fast.adapter'
AUX_PATCHES = 'meta910,engram910,scan910,dynamic910'


def versions():
    return {k: metadata.version(k) for k in ('vllm', 'vllm-ascend', 'torch', 'torch-npu')}


def probe_w2():
    # Isolate a rejected tiling from worker streams and report only validated layouts.
    result = ROOT / 'w2.json'
    script = Path(__file__).resolve().parents[2] / 'runner/w2pad910.py'
    subprocess.run([sys.executable, str(script), str(result)], check=True, timeout=300,
                   env=dict(os.environ, TASK_QUEUE_ENABLE='0'))
    data = json.loads(result.read_text())
    require(data['k'] in (288, 320) and data['checked'] == 36 * 5120, 'Invalid W2 probe result')
    return data['k']


def check(soc, checkpoint, test_tp8, sum_method='native'):
    import torch
    import torch_npu  # noqa: F401
    n = torch.npu.device_count()
    require(n == 8, f'Expected 8 visible devices, found {n}')
    chips = [str(torch.npu.get_device_name(i)) for i in range(n)]
    require(all(classify(name) == soc for name in chips), f'Expected {soc}, found {chips}')
    host = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in ('MemTotal', 'MemAvailable'):
            host[key] = int(value.split()[0]) * 1024
    host.update(cpus=len(os.sched_getaffinity(0)), shm_free=shutil.disk_usage('/dev/shm').free)
    print('Devices', chips, 'Host', host, flush=True)
    if host.get('MemAvailable', 0) < checkpoint['engram_bytes']:
        print('WARNING host memory below size of offloaded Engram tables', flush=True)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                    '--nproc-per-node=8', str(Path(__file__).with_name('hccl.py')),sum_method],
                   check=True, timeout=900)
    return dict(chips=chips, host=host, hccl='passed', tp8_w2_k=probe_w2() if test_tp8 else None)


def llm_options(a):
    return dict(
        model=str(MODEL), load_format='dummy' if a.weights=='dummy' else 'safetensors', tokenizer_mode='deepseek_v41',
        worker_extension_cls='trace910.TimingExtension', distributed_executor_backend='mp',
        trust_remote_code=a.trust_remote_code, enable_expert_parallel=a.profile.endswith('-ep'),
        tensor_parallel_size=8, max_num_seqs=1, max_model_len=a.context,
        max_num_batched_tokens=min(2048, a.context), seed=42, block_size=128,
        quantization='ascend', dtype='bfloat16', gpu_memory_utilization=a.memory,
        enable_prefix_caching=False, swa_bounded_replay=False, disable_log_stats=False,
        async_scheduling=True, limit_mm_per_prompt={'image': 0},
        speculative_config=dict(method='dspark', num_speculative_tokens=5,
                                draft_sample_method='probabilistic', enforce_eager=a.draft == 'eager'),
        compilation_config=dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY', cudagraph_capture_sizes=[6]),
        engram_config=dict(cpu_offload=True, dp_shared_memory=False),
        additional_config=dict(enable_cpu_binding=False, enable_shared_expert_dp=False, enable_flashcomm1=False),
    )


def counters(llm):
    return {m.name: m.value for m in llm.get_metrics() if 'spec_decode' in m.name
            and isinstance(getattr(m, 'value', None), (int, float))}


def prompt(tokenizer, length):
    # Fixed public text. Place the task at the end even for long contexts.
    context = tokenizer.encode(
        'A weather station records hourly temperature and humidity. A sensor may fail, '
        'leaving missing records. Keep the original timestamps when reporting errors.\n',
        add_special_tokens=False)
    task = tokenizer.encode(
        'Write a Python function to aggregate the records by day and explain how it handles missing values.\n',
        add_special_tokens=False)
    return (context * (1 + length // len(context)) + task)[-length:]


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def eval_inputs(path, context):
    """Only token IDs. Keep test text, answer keys and scoring outside the image."""
    require(path.stat().st_size <= 32 * 2**20, 'Evaluation input exceeds 32 MiB')
    raw = path.read_bytes()
    rows = []
    for i, line in enumerate(raw.splitlines(), 1):
        record = json.loads(line)
        require(isinstance(record,dict) and set(record)=={'prompt_token_ids'},
                f'Expected only prompt_token_ids on evaluation line {i}')
        ids = record['prompt_token_ids']
        require(isinstance(ids,list) and 0 < len(ids) <= context-512
                and all(type(x) is int and 0<=x<129280 for x in ids),
                f'Invalid IDs or insufficient context on evaluation line {i}')
        rows.append(ids)
    require(1<=len(rows)<=200, 'Expected 1 to 200 evaluation prompts')
    return rows, dict(count=len(rows),sha256=hashlib.sha256(raw).hexdigest(),
                      temperature=0,max_tokens=512)


def evaluate(llm, sampling, ids_list, *, filename='eval-output.jsonl', after=None, record_finish=False):
    """Generate locally with the same LLM instance only after the timing stream closes."""
    finish = dict(stop=0, length=0, at_max_tokens=0)
    with (ROOT/filename).open('x') as out:
        for i,ids in enumerate(ids_list):
            params=sampling(temperature=0.,max_tokens=512,ignore_eos=False,detokenize=False)
            result=llm.generate([{'prompt_token_ids': ids}],params,use_tqdm=False)[0]
            require(list(result.prompt_token_ids)==ids, 'Evaluation token IDs changed')
            tokens=list(result.outputs[0].token_ids)
            require(0<len(tokens)<=512, 'Unexpected evaluation output length')
            if record_finish:
                reason = result.outputs[0].finish_reason
                require(reason in ('stop', 'length'), 'Unexpected evaluation finish reason')
                finish[reason] += 1
                finish['at_max_tokens'] += int(len(tokens) == 512)
            if after is not None:
                after(i)
            out.write(json.dumps(dict(index=i,token_ids=tokens))+'\n')
            out.flush()
    if record_finish:
        save(ROOT/'eval-finish.json', finish)
    print('Untimed evaluation outputs',len(ids_list),flush=True)


def paired_start(folder, length, repeat, timeout=300):
    """Wait for the host controller before each dummy request, outside generate."""
    stem = f'pair-{length}-{repeat}'
    (folder/(stem+'.ready')).touch(exist_ok=False)
    deadline = perf_counter()+timeout
    while not (folder/(stem+'.go')).exists():
        require(not (folder/'pair.abort').exists() and perf_counter()<deadline,
                'Paired dummy peer failed or timed out')
        sleep(.005)
    return folder/(stem+'.json')


def generate(llm, sampling, ids, n, temperature, seed):
    params = sampling(temperature=temperature, max_tokens=n, top_p=1., seed=seed,
                      ignore_eos=True, detokenize=False)
    before = counters(llm)
    start = perf_counter()
    result = llm.generate([{'prompt_token_ids': list(ids)}], params, use_tqdm=False)[0]
    elapsed = perf_counter() - start
    delta = {k: v - before.get(k, 0) for k, v in counters(llm).items()}
    require(list(result.prompt_token_ids) == ids, 'Engine prompt IDs differ from requested input')
    output = list(result.outputs[0].token_ids)
    require(len(output) == n, f'Expected {n} output tokens, got {len(output)}')
    metrics = result.metrics
    require(metrics is not None and metrics.last_token_ts > metrics.first_token_ts,
            'vLLM did not return decode timestamps. Verify disable_log_stats=False.')
    details = llm.collective_rpc('lx_fetch')
    # Workers share one Linux monotonic clock. Keep cross-rank offsets without
    # saving any absolute host clock or changing the device event triplets.
    origin_ns = min((d['events'][0][3] for d in details if d.get('events')), default=0)
    for data in details:
        if data.get('events'):
            data['event_wall_ns'] = [v[3] - origin_ns for v in data['events']]
            data['events'] = [v[:3] for v in data['events']]
        require(data['rows'], 'Missing execute_model trace')
        origin = data['rows'][0]['ns']
        for row in data['rows']:
            row['ns'] -= origin
    req=dict(prompt=len(ids), prompt_sha256=digest(ids), tokens=n, output_sha256=digest(output),
             temperature=temperature, seed=seed, counters=delta, elapsed_s=elapsed, details=details,
             ttft_ms=metrics.first_token_latency * 1000,
             decode_s=metrics.last_token_ts - metrics.first_token_ts)
    if temperature==0. and n==64:
        # Only for the fixed public canary. Compute after generation and RPC.
        req['prefix_sha256']=[digest(output[:i]) for i in range(1,n+1)]
    return req


def diagnose(llm, sampling, tokenizer, a):
    from diagnostics import greedy_lengths
    lengths = list(map(int, a.lengths.split(',')))
    greedy = []
    timed = []
    for n in greedy_lengths(lengths):
        ids = prompt(tokenizer,n)
        for _ in range(2):
            req = generate(llm, sampling, ids, 64, 0., a.seed)
            greedy.append({k:req[k] for k in ('prompt','prompt_sha256','tokens','output_sha256',
                                              'temperature','seed','prefix_sha256')})
    for n in lengths:
        ids = prompt(tokenizer,n)
        llm.collective_rpc('lx_fetch', args=('events',))
        req = generate(llm, sampling, ids, 96, a.temperature, a.seed)
        measure(req, a.profile, a.draft)
        timed.append(req)
    save(ROOT / 'diagnostics.json', dict(greedy=greedy, timed=timed))


def configure_profile(a, prefix=''):
    """Share the real worker patch selection with the partial-rank probe."""
    if a.profile.startswith('fast'):
        os.environ.update(LX_PATCH=prefix+PATCHES, LX_QKV_SPLIT='asc', LX_QKV_MODE='4')
    if a.profile.startswith('fast-qb'):
        os.environ['LX_QB_ROPE'] = '9'
    if a.profile.startswith('fast-qb-wo'):
        os.environ['LX_WO8'] = '1'
    if a.profile in STREAM_PROFILES:
        os.environ['LX_STREAM_EP'] = '1'
    if a.profile in NZ_PROFILES:
        os.environ['LX_NZ8'] = '1'
    if a.profile in NZ_DRAFT:
        os.environ['LX_NZ5'] = '1'
    if a.profile in AUX_PROFILES:
        os.environ['LX_PATCH'] += ',' + AUX_PATCHES
        os.environ.update(LX_QSLI_TABLE='1', LX_AUX='1')
    if a.profile in W8_PROFILES:
        os.environ['LX_PATCH'] += ',share8'
        os.environ['LX_SHARE_MODE'] = '1,1'
    if a.profile in WKV_PROFILES:
        os.environ['LX_PATCH'] += ',engram_tp8'
        os.environ['LX_WKV_NZ'] = '0'
    if a.profile in BOUNDARY_PROFILES:
        os.environ['LX_PATCH'] += ',boundary910'
        os.environ['LX_BOUNDARY'] = 'both'
    if a.profile in PAGED_PROFILES:
        os.environ['LX_PATCH'] += ',paged910'
        os.environ['LX_PAGED_PREFIX'] = '1'
    if a.profile in SPARSE_PROFILES:
        os.environ['LX_PAGED_SPARSE']='1'
    if a.profile in INVERSE_PROFILES:
        os.environ['LX_PAGED_INVERSE']='1'
    if a.profile in ADD_PROFILES:
        os.environ['LX_SHARE_ADD']='1'
    if a.profile in DUAL_PROFILES:
        require(a.w2_k==320, 'Dual quantization requires TP8 W2 physical K=320')
        os.environ['LX_DUAL_MODE']='6' if a.profile==TAIL_DQ else '4'
    if a.profile in REUSE_PROFILES:
        os.environ['LX_REUSE']='1'
        os.environ['LX_PATCH']+=',bias910,c2meta910'
    if a.profile in CORE_PROFILES:
        os.environ['LX_KERNEL_CORES']=a.kernel_cores
    if a.profile in TP_OVERLAP:
        os.environ['LX_TP_OVERLAP']='1'
    if a.profile in EP_OVERLAP:
        os.environ['LX_EP_OVERLAP']='1'
    if a.profile in TAIL_PROFILES:
        os.environ['LX_TAIL']='1'
        os.environ['LX_PATCH']+=',tail910'
    if getattr(a,'record_routes',False):
        os.environ['LX_PATCH']=(os.getenv('LX_PATCH','')+',routes910').lstrip(',')


def triton_snapshot(phase):
    """Check artifacts outside timed requests. File counts are not a hit rate."""
    if os.getenv('DSV41_TRITON_VOLUME') != '1':
        return
    path = Path(os.environ['TRITON_CACHE_DIR'])
    require(path == Path('/opt/dsv41/cache/triton') and path.is_dir(),
            'Image does not use the mounted Triton directory')
    print('TRITON_CACHE', phase, 'npubin', sum(1 for _ in path.glob('*/*.npubin')), flush=True)


def run(a):
    boot_start = perf_counter()

    def boot(stage):
        print('BOOT_S', stage, f'{perf_counter()-boot_start:.3f}', flush=True)

    for k in list(os.environ):
        if k.startswith('LX_'):
            del os.environ[k]
    # This legacy worker switch requests inspection of all physical ranks.
    # Weights are determined exclusively by llm_options and checked in report.py.
    os.environ['DSV41_REAL_BENCH'] = '1'
    require(a.w2_k in ((2304,) if a.profile.endswith('-ep') else (288, 320)), 'Invalid W2 layout')
    if a.w2_k == 320:
        os.environ['LX_TP8_W2_PAD'] = '1'
    configure_profile(a)
    if getattr(a,'a3_ep_allgather',False):
        os.environ['LX_A3_EP_ALLGATHER']='1'
    if a.engram_nodes:
        os.environ['LX_ENGRAM_NODES']=a.engram_nodes
        os.environ['LX_PATCH']=(os.getenv('LX_PATCH','')+',placement910').lstrip(',')
    if a.sum_method!='native':
        os.environ['LX_HIDDEN_SUM']=a.sum_method
        os.environ['LX_PATCH']=(os.getenv('LX_PATCH','')+',reduce910').lstrip(',')
    from vllm import LLM, SamplingParams
    boot('import')
    options = llm_options(a)
    if os.getenv('DSV41_COMPILE_PROBE'):
        import compile910
        compile910.configure(options)
    boot('options')
    start = perf_counter()
    # vLLM may enrich nested dictionaries with live config objects.
    llm = LLM(**deepcopy(options))
    loaded = perf_counter() - start
    boot('llm')
    inspection = llm.collective_rpc('lx_install', args=(False,))
    save(ROOT / 'inspection.json', inspection)
    boot('install')
    if getattr(a,'a3_ep_allgather',False):
        require(len(inspection)==8 and all(r.get('moe_policy')=='ALLGATHER' for r in inspection),
                'Missing A3 AllGather policy on one or more workers')
    from comm910 import settings
    from placement910 import engram_plan
    check_inspection(inspection, a.profile, a.soc, a.w2_k, settings(os.environ), a.sum_method,
                     engram_plan(a.engram_nodes))
    boot('inspection')
    tokenizer = llm.get_tokenizer()
    boot('tokenizer')
    canary_ids = prompt(tokenizer, 128)
    boot('canary_begin')
    canary = generate(llm, SamplingParams, canary_ids, 64, 0., a.seed)
    boot('canary_done')
    save(ROOT / 'canary.json', canary)
    triton_snapshot('warmup')
    print('Warmup complete', canary['output_sha256'], flush=True)
    with (ROOT / 'requests.jsonl').open('x') as f:
        for length in map(int, a.lengths.split(',')):
            ids = prompt(tokenizer, length)
            for i in range(a.repeat):
                if a.paired_dummy:
                    stamp = paired_start(ROOT,length,i)
                    begin = monotonic_ns()
                request = generate(llm, SamplingParams, ids, a.tokens, a.temperature, a.seed + i)
                if a.paired_dummy:
                    stamp.write_text(json.dumps([begin,monotonic_ns()]))
                f.write(json.dumps(request, allow_nan=False) + '\n')
                f.flush()
                spans = measure(request, a.profile, a.draft)
                print('Measured', length, i, 'step_ms', sum(spans[0]) / len(spans[0]),
                      'decode_tps', (a.tokens - 1) / request['decode_s'], flush=True)
    if getattr(a, 'prepare_t6', None):
        from prepare_pair import run as run_prepare_pair
        run_prepare_pair(llm, SamplingParams, tokenizer, a, ROOT, generate, prompt, canary)
    if getattr(a,'worker_launch',False):
        from quick910 import launch_summary
        rows=llm.collective_rpc('lx_launch_probe')
        require(sorted(row['rank'] for row in rows)==list(range(8)), 'Missing launch workers')
        for row in rows:
            save(ROOT/f"launch-{row['rank']}.json",row)
        save(ROOT/'launch.json',launch_summary(ROOT,8))
    if getattr(a, 'real_scenes', False):
        import real_scenes
        real_scenes.run(llm, SamplingParams, tokenizer, a, ROOT, counters, save)
    if a.diagnose:
        print('Starting untimed greedy repeats and separate device event diagnostics', flush=True)
        diagnose(llm, SamplingParams, tokenizer, a)
    if a.operators:
        from operators import collect
        collect(llm, generate, prompt, SamplingParams, tokenizer, a, ROOT)
        if getattr(a, 'prepare_trace', False):
            from prepare_pair import candidate_profile
            candidate_profile(collect, llm, generate, prompt, SamplingParams, tokenizer, a, ROOT)
    if a.record_routes:
        from route_data import collect
        collect(llm, generate, prompt, SamplingParams, tokenizer, a, ROOT)
    if getattr(a, 'eval_prepare_t6', None):
        from prepare_pair import evaluate_pair
        evaluate_pair(llm, SamplingParams, a.eval_rows, a.eval_prepare_t6, ROOT, evaluate)
    elif a.eval_prompts:
        evaluate(llm, SamplingParams, a.eval_rows, record_finish=getattr(a, 'real_scenes', False))
    return dict(options=options, evaluation=getattr(a,'eval_spec',None), record_routes=a.record_routes, diagnose=a.diagnose, operators=a.operators, rank_trace=a.rank_trace, w2_k=a.w2_k, loaded_s=loaded, patches=os.getenv('LX_PATCH', ''),
                qb_mode=int(os.environ.get('LX_QB_ROPE', -1)), wo8=os.getenv('LX_WO8') == '1',
                stream_ep=os.getenv('LX_STREAM_EP') == '1', aux=os.getenv('LX_AUX') == '1',
                share8=os.getenv('LX_SHARE_MODE'), wkv='nd' if os.getenv('LX_WKV_NZ')=='0' else None,
                boundary=os.getenv('LX_BOUNDARY'),
                shared_add=os.getenv('LX_SHARE_ADD')=='1',
                ep_overlap=os.getenv('LX_EP_OVERLAP')=='1',
                tp_overlap=os.getenv('LX_TP_OVERLAP')=='1',
                tail=os.getenv('LX_TAIL')=='1',
                reuse=os.getenv('LX_REUSE')=='1',
                kernel_cores=os.getenv('LX_KERNEL_CORES'),
                inverse=os.getenv('LX_PAGED_INVERSE')=='1',
                sparse=os.getenv('LX_PAGED_SPARSE')=='1',
                paged=os.getenv('LX_PAGED_PREFIX')=='1', dual=os.getenv('LX_DUAL_MODE'),
                nz8=os.getenv('LX_NZ8') == '1', nz5=os.getenv('LX_NZ5') == '1')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('profile', choices=['check', *PROFILES])
    p.add_argument('--w2-k', type=int, choices=(288, 320, 2304))
    p.add_argument('--kernel-cores', choices=('auto','20','24'), default='auto')
    p.add_argument('--real-scenes',action='store_true',help='真权重 EP8 固定长度及自然结束任务')
    p.add_argument('--a3-ep-allgather',action='store_true')
    p.add_argument('--sum-method',choices=('native','gather','fp32'),default='native')
    p.add_argument('--hccl-mode', choices=('inherit','default','aiv','deterministic'), default='inherit')
    p.add_argument('--soc', choices=['a2', 'a3'], required=True)
    p.add_argument('--lengths', required=True)
    for name in ('tokens', 'repeat', 'context', 'seed'):
        p.add_argument('--' + name, type=int, required=True)
    for name in ('temperature', 'memory'):
        p.add_argument('--' + name, type=float, required=True)
    p.add_argument('--draft', choices=['graph', 'eager'], required=True)
    p.add_argument('--trust-remote-code', action='store_true')
    p.add_argument('--engram-nodes')
    p.add_argument('--prepare-events',action='store_true',help='post-run candidate T6/T5 device events')
    p.add_argument('--prepare-cpu',action='store_true',help='post-run thread CPU, page faults and scheduling during T6')
    p.add_argument('--worker-launch',action='store_true')
    p.add_argument('--prepare-trace', action='store_true',
                   help='profile the audited candidate as well as the off control, after timing')
    p.add_argument('--prepare-t6', choices=('slots','front','graph','fused','joined','single','lookup','compare'))
    p.add_argument('--paired-dummy',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--weights',choices=('real','dummy'),default='real')
    p.add_argument('--eval-prompts',action='store_true')
    p.add_argument('--eval-prepare-t6',choices=('single','fused'))
    p.add_argument('--diagnose', action='store_true')
    p.add_argument('--rank-trace',action='store_true')
    p.add_argument('--record-routes',action='store_true')
    p.add_argument('--operators', action='store_true')
    a = p.parse_args()
    if a.worker_launch and (a.weights!='dummy' or not a.prepare_cpu or a.profile!='fast-qb-wo-tail-ep'
                            or a.prepare_t6!='single' or a.operators or a.rank_trace or a.diagnose):
        p.error('Worker launch test requires dummy single tail-ep with CPU diagnostics only')
    if a.a3_ep_allgather and not (
            a.soc=='a3' and a.weights=='dummy' and a.profile=='fast-qb-wo-tail-ep'
            and not a.paired_dummy and a.kernel_cores=='24' and a.prepare_t6=='compare'
            and a.draft=='graph' and a.sum_method=='native' and a.hccl_mode=='deterministic'):
        p.error('Invalid A3 AllGather probe')
    if a.engram_nodes is not None:
        from placement910 import engram_plan
        engram_plan(a.engram_nodes)
        if a.paired_dummy or a.profile=='check':p.error('Expected an independent model run')
    if a.paired_dummy and not (a.weights=='dummy' and a.soc=='a3' and a.profile!='check'):
        p.error('Only A3 dummy measurements may use a rendezvous')
    if a.prepare_events and (a.prepare_t6!='compare' or not a.prepare_cpu or a.weights!='dummy'):
        p.error('--prepare-events requires --weights dummy --prepare-t6 compare --prepare-cpu')
    if a.eval_prepare_t6 and (a.weights!='real' or not a.eval_prompts or a.prepare_t6!='compare'):
        p.error('Paired accuracy requires real weights, prompts and the compare audit')
    if a.weights=='dummy' and (a.eval_prompts or a.trust_remote_code):
        p.error('Dummy does not accept evaluation prompts or remote code')
    if a.eval_prompts:
        if a.profile=='check':p.error('Evaluation requires a model run')
        a.eval_rows,a.eval_spec=eval_inputs(EVAL,a.context)
    if a.sum_method!='native' and a.draft!='graph':
        p.error('Hidden sum probes require graph mode for both target and draft')
    if a.prepare_trace and not (a.operators and a.prepare_t6):
        p.error('--prepare-trace requires --operators and --prepare-t6')
    if a.rank_trace and not a.operators:p.error('--rank-trace requires --operators')
    from comm910 import apply_mode
    env=apply_mode(a.hccl_mode)
    checkpoint = dummy_snapshot(MODEL,mounted=True) if a.weights=='dummy' else validate(MODEL)
    info = dict(profile=a.profile, soc=a.soc, versions=versions(), checkpoint=checkpoint,
                hccl_mode=a.hccl_mode,hccl_env=env,sum_method=a.sum_method)
    print('Starting', info, flush=True)
    triton_snapshot('start')
    info.update(check(a.soc, checkpoint, a.w2_k != 2304, a.sum_method) if a.profile == 'check' else run(a))
    triton_snapshot('end')
    save(ROOT / 'done.json', info)


if __name__ == '__main__':
    main()
