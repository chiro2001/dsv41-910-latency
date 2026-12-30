"""Concurrent local probes and optional host/collective tests without a checkpoint."""
from datetime import timedelta
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from board import classify
from weights import require

CHAIN_MODES=('inherit','aiv-gather','aiv-fp32')
CHAIN_CASES=('reduce_link','route','route_reduce','even_reduce','even','even_reduce2','route_reduce2')

# Latencies are per call, except for the entire 81 T6 + 7 T5 reduction sequence.
REPEATS = 32
CASES = ('copy128m', 'h2d2m', 'wo_b', 'w1_6', 'w2_6', 'reduce88')
HOST_CASES = ('h2d2m', 'submit2m', 'graph2m', 'hbm_pair', 'uva_pair', 'uva_hot_pair')
STAGE_CASES = ('wall_copy', 'wall_hbm', 'wall_uva', 'wall_stage', 'wall_roundtrip',
               'flow_hbm', 'flow_uva', 'flow_stage')
PLACEMENT_CASES = ('local2m', 'graph2m_end')
REGISTER_CASES = ('registered_pair','uva_recheck')


def summary(rows, world, soc, host_path=False, ep_chain=None):
    require(world in (2,4,8) and len(rows)==world and soc in ('a2','a3'), 'Incomplete group')
    out=dict(soc=soc,world=world,replays=REPEATS,unit='us',cases={})
    keys=HOST_CASES if host_path else CASES
    if host_path:
        out['host_path']=True
        # Keep archived results verifiable. Never mix protocols across ranks.
        if rows[0].get('stage_version')==3:
            from cross910 import CASES as keys, BUFFERS
            a,b=([r[key] for r in rows] for key in ('host_node','cross_node'))
            require(a!=b and all(type(x) is int and 0<=x<=99999 for x in a+b),
                    'Invalid crossover node plans')
            require(all(set(r['buffers'])==BUFFERS and 'host_register' not in r for r in rows),
                    'Missing crossover buffer observations')
            out.update(stage_version=3,host_nodes=a,cross_nodes=b)
        elif rows[0].get('stage_version') in (1,2):
            out['stage_version']=rows[0]['stage_version']
            keys+=STAGE_CASES
        if out.get('stage_version')==2:
            keys+=PLACEMENT_CASES
            plan=[r['host_node'] for r in rows]
            require(all(x is None for x in plan) or
                    all(type(x) is int and 0<=x<=99999 for x in plan),'Inconsistent CPU node plan')
            out['host_nodes']=plan
            names={'h2d','slots','codes0','scales0','codes1','scales1','cpu'}
            if rows[0].get('host_register') is True:
                keys+=REGISTER_CASES
                out['host_register']=True
                names.update({'alt_codes0','alt_scales0','alt_codes1','alt_scales1'})
            for r in rows:
                require(r.get('host_register') is out.get('host_register') and
                        set(r['buffers'])==names,
                        'Missing host buffer observations')
    if ep_chain is not None:
        require(not host_path and world in (2,8) and ep_chain in CHAIN_MODES,
                'Invalid projection chain mode')
        keys=CHAIN_CASES
        out['ep_chain']=ep_chain
    for i,row in enumerate(rows):
        require(row['soc']==soc and row['rank']==i and row['world']==world and
                row.get('stage_version')==out.get('stage_version') and
                row.get('ep_chain')==ep_chain and row['checked'] is True and set(row['times'])==set(keys), 'Rank evidence mismatch')
    for key in keys:
        times=[r['times'][key] for r in rows]
        require(all(len(t)==REPEATS and all(type(v) in (float,int) and math.isfinite(v)
                    and v>0 for v in t) for t in times), 'Invalid event samples')
        p50=[median(t) for t in times]
        p95=[sorted(t)[math.ceil(.95*REPEATS)-1] for t in times]
        out['cases'][key]=dict(means_us=[mean(t) for t in times],p50_us=p50,p95_us=p95,
                              slowest_p50=p50.index(max(p50)),max_over_median=max(p50)/median(p50))
    return out


def collect(path, world, soc, host_path=False, ep_chain=None):
    ranks=[json.loads((path/f'probe-{i}.json').read_text()) for i in range(world)]
    return summary(ranks,world,soc,host_path,ep_chain)


def launch_samples(torch, stream, rank):
    """Time the same small, ordered device updates with and without graph capture."""
    from time import thread_time_ns
    x=torch.zeros(1024,device='npu',dtype=torch.float32)
    one=torch.ones_like(x)
    def eager():
        for _ in range(24):
            x.add_(one)
    for _ in range(3):
        eager()
    stream.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=stream):
        eager()
    result={'eager24':[], 'graph24':[]}
    # No events, rank barriers or CPU copies between start and completion.
    # Reverse order at every pair so a steady drift affects both arms.
    for j in range(REPEATS+4):
        arms=(('eager24',eager),('graph24',graph.replay))
        for key,fn in arms[::1 if j%2==0 else -1]:
            x.fill_(rank)
            stream.synchronize()
            a=perf_counter_ns()
            cpu=thread_time_ns()
            fn()
            b=perf_counter_ns()
            stream.synchronize()
            end=perf_counter_ns()
            cost=thread_time_ns()-cpu
            if j>=4:
                result[key].append([b-a,end-b,cost])
            require((x.cpu()==rank+24).all().item(),'Bad launch probe output')
    return result


def launch_summary(path,world):
    result={}
    for r in range(world):
        row=json.loads((path/f'launch-{r}.json').read_text())
        require(row.get('rank')==r and row.get('world')==world and
                set(row['samples'])=={'eager24','graph24'},'Incomplete launch ranks')
        result[str(r)]={}
        for key,points in row['samples'].items():
            require(len(points)==REPEATS and all(len(p)==3 and
                    all(type(x) is int and x>=0 for x in p) for p in points),'Bad launch samples')
            series=zip(*[(a+b,a,b,c) for a,b,c in points])
            result[str(r)][key]={k:[round(median(v)/1000,2),round(sorted(v)[math.ceil(.95*len(v))-1]/1000,2)]
                for k,v in zip(('wall','enqueue','drain','thread_cpu'),series)}
    return result


def worker(path, world, soc, host_path=False, ep_chain=None, host_nodes=None, host_register=False,
           host_cross=None, launch_probe=False):
    r=int(os.environ['LOCAL_RANK'])
    require(0<=r<world and (host_path or (not host_register and host_nodes is None)),
            'Invalid host placement')
    require(host_cross is None or (host_path and host_nodes and not host_register),
            'Invalid crossover flags')
    if host_path:
        from placement910 import bind_worker, node_plan, node_cpus
        node=node_plan(host_nodes,world)[r]
        if host_cross is not None:
            other=node_plan(host_cross,world)[r]
            cpus={'a':node_cpus(node),'b':node_cpus(other)}
        bind_worker(node)
    if ep_chain is not None:
        from comm910 import apply_mode
        require(not host_path and world in (2,8) and ep_chain in CHAIN_MODES,
                'Invalid projection chain mode')
        apply_mode('inherit' if ep_chain=='inherit' else 'aiv')
    import torch
    import torch_npu
    import torch.distributed as dist

    torch.set_num_threads(1)
    if world==8:
        require(torch.npu.device_count()==8, 'Eight-rank probe needs exactly eight visible devices')
    torch.npu.set_device(r)
    require(classify(torch.npu.get_device_name(r))==soc, 'Different SoC than requested')
    torch.npu.config.allow_internal_format=True
    stream=torch.npu.Stream()
    dist.init_process_group(backend='hccl',timeout=timedelta(minutes=3))
    data={}
    try:
        require(dist.get_rank()==r and dist.get_world_size()==world, 'Unexpected rank')
        torch.npu.set_stream(stream)

        def bench(key, fn, check, calls=1, reset=None, capture=True, submit=None, wall=False):
            for _ in range(3):
                if reset:reset()
                fn()
            stream.synchronize()
            check()
            if wall and not capture and reset:
                # Advance the ID sequence exactly as in graph capture.
                reset()
            if capture:
                g=torch.npu.NPUGraph()
                if reset:reset()
                stream.synchronize()
                with torch.npu.graph(g,stream=stream):
                    fn()
                fn=g.replay
            dist.barrier()
            stream.synchronize()
            events=[]
            host_times=[]
            for j in range(REPEATS+4):
                if reset:reset()
                if wall:
                    # Do not count input preparation or charge previous work
                    # to the first lookup. Include enqueue and completion.
                    stream.synchronize()
                    start=perf_counter_ns()
                    fn()
                    stream.synchronize()
                    host_times.append((perf_counter_ns()-start)/(1000*calls))
                    continue
                a,b=(torch.npu.Event(enable_timing=True) for _ in range(2))
                a.record()
                if submit:start=perf_counter_ns()
                fn()
                if submit:host_times.append((perf_counter_ns()-start)/1000)
                b.record()
                if j>=4:events.append((a,b))
            stream.synchronize()
            check()
            data[key]=host_times[4:] if wall else [
                round(a.elapsed_time(b)*1000/calls,5) for a,b in events]
            if submit:data[submit]=host_times[4:]

        def copies():
            src=torch.full((128*2**20,),r+1,dtype=torch.uint8,device='npu')
            dst=torch.empty_like(src)
            def verify():
                require(torch.equal(src,dst),'Incorrect device copy')
            bench('copy128m',lambda:dst.copy_(src),verify)
            host=torch.full((2*2**20,),r+2,dtype=torch.uint8,pin_memory=True)
            target=dst[:host.numel()]
            def check_host():
                require(torch.equal(target.cpu(),host),'Incorrect host copy')
            bench('h2d2m',lambda:target.copy_(host,non_blocking=True),check_host,capture=False)

        def projection():
            x=torch.ones((6,1024),dtype=torch.bfloat16,device='npu')
            w=torch.ones((40,5120,1024),dtype=x.dtype,device=x.device)
            y=torch.empty((40,6,5120),dtype=x.dtype,device=x.device)
            def run():
                for i in range(40):
                    torch.mm(x,w[i].t(),out=y[i])
            def check():
                require((y.cpu()==1024).all().item(),'Incorrect BF16 projection')
            bench('wo_b',run,check,40)

        def grouped(key,k,n):
            # Six rows per call. Rotate eight sets of six experts across one full EP rank.
            w=torch.full((48,k,n//2),0x11,dtype=torch.int8,device='npu')
            w=torch_npu.npu_format_cast(w,29).view(torch.int32).contiguous()
            scale=torch.full((48,1,n),0x3f800000,dtype=torch.int64,device='npu')
            bias=torch.full((48,n),float(8*k),dtype=torch.float32,device='npu')
            # This CANN path can overwrite INT8 input in place during packing.
            # Restore outside the timed graph and use a different slice for each call.
            x=torch.ones((8,6,k),dtype=torch.int8,device='npu')
            sx=torch.ones(6,dtype=torch.float32,device='npu')
            # Give each launch an independent, zero-offset group-list tensor.
            groups=[torch.tensor([int(j//6==i) for j in range(48)],dtype=torch.int64,device='npu')
                    for i in range(8)]
            outputs=[]
            def run():
                outputs.clear()
                for i in range(8):
                    outputs.append(torch_npu.npu_grouped_matmul(
                        [x[i]],[w],scale=[scale],bias=[bias],per_token_scale=[sx],
                        split_item=2,group_type=0,group_list=groups[i],group_list_type=1,
                        output_dtype=torch.bfloat16)[0])
            def check():
                require(len(outputs)==8 and all(t.shape==(6,n) and (t.cpu()==k).all().item()
                        for t in outputs),'Incorrect W4A8 result '+key)
            bench(key,run,check,8,reset=lambda:x.fill_(1))

        def reductions():
            buf=torch.empty((81*6+7*5,5120),dtype=torch.bfloat16,device='npu')
            tiles=buf[:486].split(6)+buf[486:].split(5)
            def run():
                for x in tiles:dist.all_reduce(x)
            def check():
                require((buf.cpu()==world*(world+1)//2).all().item(),'Incorrect TP8 reduction')
            bench('reduce88',run,check,reset=lambda:buf.fill_(r+1))

        if ep_chain:
            from chain910 import measure
            measure(bench,r,ep_chain)
        elif host_cross is not None:
            from cross910 import measure
            buffers=measure(bench,r,cpus)
        elif host_path:
            from hostpath910 import measure
            buffers=measure(bench,r,host_register)
        else:
            copies()
            projection()
            grouped('w1_6',5120,4608)
            grouped('w2_6',2304,5120)
            reductions()
        row=dict(soc=soc,rank=r,world=world,checked=True,times=data)
        if host_path:row.update(stage_version=2,host_node=node,buffers=buffers)
        if host_cross is not None:row.update(stage_version=3,cross_node=other)
        if host_register:row['host_register']=True
        if ep_chain:row['ep_chain']=ep_chain
        with (path/f'probe-{r}.json').open('x') as out:
            json.dump(row,out,allow_nan=False)
        if launch_probe:
            require(host_path and host_cross is None and not host_register,'Expected plain host path')
            dist.barrier()
            stream.synchronize()
            samples=launch_samples(torch,stream,r)
            with (path/f'launch-{r}.json').open('x') as out:
                json.dump(dict(rank=r,world=world,samples=samples),out,allow_nan=False)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--soc',choices=['a2','a3'],required=True)
    p.add_argument('--world',choices=[2,4,8],type=int,required=True)
    p.add_argument('--dir',type=Path,default=Path('/results'))
    p.add_argument('--host-path',action='store_true')
    p.add_argument('--host-nodes')
    p.add_argument('--host-cross')
    p.add_argument('--host-register',action='store_true')
    p.add_argument('--launch-probe',action='store_true')
    p.add_argument('--ep-chain',choices=CHAIN_MODES)
    a=p.parse_args()
    worker(a.dir,a.world,a.soc,a.host_path,a.ep_chain,a.host_nodes,a.host_register,a.host_cross,a.launch_probe)
