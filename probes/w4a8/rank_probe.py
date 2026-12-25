"""Diagnostic only. Single TP8 shard. Override expert IDs after TopK to control load.
Same 40 target and 3 draft attention layers in all cases. No communication."""
from pathlib import Path
import inspect
import faststack as mod
import torch,torch_npu
import numpy as np
import statistics as st
import random,json
from types import SimpleNamespace
from moe.a3_adapter import load_kernels

src=inspect.getsource(mod.Layers.run)
assert src.count('u=j%len(self.shared)')==1
src=src.replace('u=j%len(self.shared)','''if self.override:labels=self.selection[j]
            u=j%self.banks''')
exec('if True:\n'+src,mod.__dict__)
mod.Layers.run=mod.run

@torch.inference_mode()
def main():
    seed=831
    count=96
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    torch.manual_seed(seed)
    mod.load_custom()
    torch.ops.load_library(str(Path('../../mhc/exact/build/mhc910_fast.so').resolve()))
    load_kernels()
    mod.tprun.load()
    mod.qkv.initialize()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        plan=mod.AttentionPlan('npu:0',tp=8,max_len=512,nz='kn',wo_a='tbmm',wo_b='nd')
        trace=np.load('routes.npz')
        cfg=SimpleNamespace(seed=seed,pair=False,tp=True,live=True)
        stages=[mod.Layers(plan,t,stream,cfg,trace) for t in (6,5)]
        target,draft=stages
        draft.ctx=torch.randn(6,5120,device='npu',dtype=torch.bfloat16)
        draft.pos6=target.pos
        inputs=[torch.randn(count+4,t,5120,dtype=torch.bfloat16,device='npu') for t in (6,5)]
        for stage,tag in zip(stages,('target128','draft128')):
            stage.recorded=torch.tensor(trace[tag].astype(np.int32)).view(256,stage.count,stage.t,-1).npu()
            stage.selection=stage.recorded[0].clone()
        plan._precompute_metadata()
        print('initial GiB',torch.npu.memory_allocated()/2**30,flush=True)
        # Allocate disjoint weights for every layer. The compact variants use only
        # the original 4+3 banks. Keep addresses and memory pressure comparable.
        gen=target.data[-1]
        for j in range(4,40):
            up=mod._w8(5120,576,'npu:0',gen)
            target.shared.append(SimpleNamespace(fused_shared=True,s13=up,s13_fp=up[1].float(),s2=mod._w8(288,5120,'npu:0',gen)))
            target.routed.append(mod.tprun.weights(384,gen))
            if (j+1)%8==0:
                stream.synchronize()
                print('banks',j+1,'GiB',torch.npu.memory_allocated()/2**30,flush=True)
        assert len({w[0][0].data_ptr() for w in target.routed})==40
        modes=['direct@320x512','jpace@320x512']
        policies=['dynamic4','trace4','trace40']
        keys=[(p,m) for p in policies for m in modes]
        graphs={}
        def run(pol,mode):
            target.banks=40 if pol=='trace40' else 4
            draft.banks=3
            target.override=draft.override=pol!='dynamic4'
            return target.run(mode)+draft.run(mode)
        for key in keys:
            run(*key)
            stream.synchronize()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):out=run(*key)
            graphs[key]=g,out
            g.replay()
            stream.synchronize()
            print('capture',*key,flush=True)
        def update(i):
            for stage,values in zip(stages,inputs):
                stage.data[0][0][0].copy_(values[i])
                stage.selection.copy_(stage.recorded[i])
        def validate(i):
            update(i)
            for pol in policies:
                g,out=graphs[pol,modes[0]]
                g.replay()
                stream.synchronize()
                ref=[[a.cpu() for a in row] for row in out]
                g,out=graphs[pol,modes[1]]
                g.replay()
                stream.synchronize()
                for j,(r,row) in enumerate(zip(ref,out)):
                    if pol!='dynamic4':
                        a=target if j<40 else draft
                        assert torch.equal(r[8],a.recorded[i,j if j<40 else j-40].cpu())
                    for col,(x,y) in enumerate(zip(r,row)):
                        if col==11 and j not in (39,42):continue
                        b=y.cpu()
                        assert torch.isfinite(b).all() and torch.equal(x,b),(i,pol,j,col,int((x!=b).sum()))
                print('checked',i,pol,'mean distinct',*[st.mean(torch.unique(row[8]).numel() for row in rows) for rows in (ref[:40],ref[40:])],flush=True)
        validate(0)
        rng=random.Random(seed)
        times={key:[] for key in keys}
        for j in range(-4,count):
            rng.shuffle(keys)
            update(j)
            events={}
            for key in keys:
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                graphs[key][0].replay()
                b.record()
                events[key]=a,b
            stream.synchronize()
            if j>=0:
                for key,(a,b) in events.items():times[key].append(round(a.elapsed_time(b),6))
        validate(count-1)
        for (pol,m),ms in times.items():
            print(json.dumps(dict(policy=pol,mode=m,seed=seed,avg=st.mean(ms),p95=sorted(ms)[int(.95*len(ms))],ms=ms)),flush=True)
        import torch_npu.profiler as prof
        g=graphs['trace40',modes[0]][0]
        for _ in range(4):g.replay()
        stream.synchronize()
        with prof.profile(activities=[prof.ProfilerActivity.NPU],on_trace_ready=prof.tensorboard_trace_handler('ranktrace'),
                          experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level0)):
            for j in range(7):
                update(j)
                g.replay()
            stream.synchronize()
main()
