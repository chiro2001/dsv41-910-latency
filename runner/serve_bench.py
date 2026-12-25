import argparse,os,time,json,sys,pathlib
import trace910
def log(**kw): print("LXR",json.dumps(kw,ensure_ascii=False),flush=True)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--model',default='models/e16')
 p.add_argument('--tp',type=int,default=1)
 p.add_argument('--ep',action='store_true')
 p.add_argument('--draft',choices=['graph','eager','off'],default='graph')
 p.add_argument('--method',choices=('greedy','probabilistic'),default='probabilistic')
 p.add_argument('--seed',type=int,default=77)
 p.add_argument('--sweep-seed',action='store_true')
 p.add_argument('--accept',type=float,default=4.661)
 p.add_argument('--temp',type=float,default=1.)
 p.add_argument('--prompt',type=int,default=128)
 p.add_argument('--out',type=int,default=384)
 p.add_argument('--repeat',type=int,default=3)
 p.add_argument('--warmup',type=int,default=64)
 p.add_argument('--context',type=int,default=8192)
 p.add_argument('--bat',type=int,default=512)
 p.add_argument('--kv',type=int,default=1024)
 p.add_argument('--spec-params',type=json.loads,default={})
 p.add_argument('--compile',type=json.loads,default={})
 p.add_argument('--extra',type=json.loads,default={})
 p.add_argument('--sync',action='store_true')
 p.add_argument('--eager',action='store_true')
 p.add_argument('--cpu-engram',action='store_true')
 p.add_argument('--params',type=json.loads,default={})
 p.add_argument('--trace',default=None)
 p.add_argument('--profdir')
 p.add_argument('--no-diag',action='store_true')
 p.add_argument('--prompts',type=int,nargs='+')
 a=p.parse_args();log(args=vars(a),pid=os.getpid(),env={k:v for k,v in os.environ.items() if k.startswith('LX_') or k in ('DIES','ASCEND_RT_VISIBLE_DEVICES','HCCL_OP_EXPANSION_MODE','VLLM_DISABLE_COMPILE_CACHE')})
 from vllm import LLM,SamplingParams
 spec=None
 if a.draft!='off':
    spec=dict(method="dspark",num_speculative_tokens=5,draft_sample_method=a.method,enforce_eager=a.draft=="eager")
    if a.accept:spec.update(rejection_sample_method='synthetic',synthetic_acceptance_length=a.accept)
    spec.update(a.spec_params)
 cc=dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[6 if spec else 1])
 cc.update(a.compile)
 extra={'enable_cpu_binding':False,'enable_shared_expert_dp':False,'enable_flashcomm1':False}
 extra.update(a.extra)
 kw=dict(worker_extension_cls='trace910.TimingExtension',model=str(pathlib.Path(a.model).resolve()),tokenizer_mode='deepseek_v41',max_model_len=a.context,tensor_parallel_size=a.tp,
    enable_expert_parallel=a.ep,quantization='ascend',dtype='bfloat16',load_format='dummy',max_num_seqs=1,
    max_num_batched_tokens=a.bat,block_size=128,seed=42,gpu_memory_utilization=0.90,
    enable_prefix_caching=False,swa_bounded_replay=False,disable_log_stats=False,
    enforce_eager=a.eager,async_scheduling=not a.sync,speculative_config=spec,compilation_config=cc,
    engram_config={'cpu_offload':a.cpu_engram,'dp_shared_memory':False},additional_config=extra,
    limit_mm_per_prompt={"image":0})
 if a.kv:kw.update(kv_cache_memory_bytes=a.kv*1024**2)
 kw.update(a.params)
 t0=time.perf_counter()
 llm=LLM(**kw)
 log(loaded_s=time.perf_counter()-t0)
 meta=llm.collective_rpc('lx_install',args=(not a.no_diag and bool(a.warmup),))
 log(inspection=meta[0])
 path=a.trace or 'results/trace-%s.jsonl'%os.getpid()
 log(trace=path)
 def dump(**kw):
    with open(path,'a') as f:f.write(json.dumps(kw)+'\n')
 dump(inspection=meta,args=vars(a),env={k:v for k,v in os.environ.items() if k.startswith('LX_') or k in ('DIES','ASCEND_RT_VISIBLE_DEVICES','HCCL_OP_EXPANSION_MODE','VLLM_DISABLE_COMPILE_CACHE')})
 def stats():
    return {m.name:m.value for m in llm.get_metrics() if 'spec_decode' in m.name and isinstance(getattr(m,"value",None),(int,float))}
 for i,pr in enumerate([a.prompt]+(a.prompts or [a.prompt])*a.repeat,start=-1):
    n=a.out if i>=0 else a.warmup
    if n<1:continue
    seed=a.seed+(max(i,0) if a.sweep_seed else 0)
    params=SamplingParams(temperature=a.temp,top_p=1.,max_tokens=n,ignore_eos=True,detokenize=False,seed=seed)
    prompts=[{'prompt_token_ids':[100+((j*129+7)%60000) for j in range(pr)]}]
    s0=stats(); t0=time.perf_counter()
    o=llm.generate(prompts,params,use_tqdm=False)[0]
    elapsed=time.perf_counter()-t0
    ids=list(o.outputs[0].token_ids)
    delta={k:v-s0.get(k,0) for k,v in stats().items()}
    details=llm.collective_rpc('lx_fetch')
    data=dict(run=i,seed=seed,prompt=pr,elapsed_s=elapsed,tokens=len(ids),distinct=len(set(ids)),ids=ids[:12],stats=delta,
              e2e_tps=len(ids)/elapsed,**trace910.summary(details[0],spec is not None))
    metrics=getattr(o,'metrics',None)
    if metrics is not None and metrics.last_token_ts>metrics.first_token_ts:
        seconds=float(metrics.last_token_ts-metrics.first_token_ts)
        data['decode_s']=seconds
        data['ttft_ms']=float(metrics.first_token_latency*1e3)
        data['decode_tps']=(len(ids)-1)/seconds
    log(**data)
    dump(summary=data,details=details,token_ids=ids)
 if a.profdir:
    log(profiler_start=True)
    llm.collective_rpc('lx_profile',args=(str(pathlib.Path(a.profdir).resolve()),))
    llm.generate([{'prompt_token_ids':[301+i for i in range(a.prompt)]}],
        SamplingParams(temperature=a.temp,max_tokens=32,ignore_eos=True,detokenize=False,seed=77),use_tqdm=False)
    llm.collective_rpc('lx_profile',args=('',))
    log(profiler_done=True,steps=len(llm.collective_rpc('lx_fetch')[0]['rows']))
 log(finished=True)
if __name__=='__main__': main()
