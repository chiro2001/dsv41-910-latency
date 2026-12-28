"""Replay the same copies and two T6 lookups while moving the calling thread.

A/B labels refer to the CPU used at allocation, not proven physical placement.
"""
from contextlib import ExitStack

from placement910 import observe, temporary_cpus
from weights import require

PHASES = ('a','b','again')
SOURCES = ('a','b')
KINDS = ('dma2m','dma18k','uva','reg')
CASES = tuple(f'{kind}_{src}_{phase}' for kind in KINDS for src in SOURCES for phase in PHASES) + tuple(
    f'local_{phase}' for phase in PHASES)
BUFFERS = {f'{src}_{buf}' for src in SOURCES for buf in
           ('dma','codes0','codes1','scales0','scales1','reg_codes0','reg_codes1','reg_scales0','reg_scales1')}


def measure(bench,rank,cpus):
    import torch
    from hostpath910 import ordinary_like, registered_range, PAIRS
    from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer, gather_dequantize_host_uva

    stream=torch.npu.current_stream()
    device=torch.device('npu',rank)
    cols=2**21
    copies=8
    per_head=16384
    rows=3*per_head
    start=rank*3
    first=rank*rows
    gen=torch.Generator().manual_seed(4535+rank)
    src_ids=torch.randint(per_head,(48,PAIRS,6,2,24),generator=gen,dtype=torch.int32)
    src_ids.add_(torch.arange(24,dtype=torch.int32)*per_head)
    pool=src_ids.to(device)
    ids=torch.empty_like(pool[0])
    out=torch.empty((PAIRS,2,18,256),dtype=torch.bfloat16,device=device)
    dst=torch.empty((copies,cols),dtype=torch.uint8,device=device)
    local=torch.full_like(dst,rank+45)
    owner=torch.nn.Module()
    buffers=[]
    with ExitStack() as cleanup:
        def allocate(src):
            with temporary_cpus(cpus[src]):
                dma=torch.empty((copies,cols),dtype=torch.uint8,pin_memory=True)
                require(dma.is_pinned(),'Expected pinned source')
                for i,row in enumerate(dma):
                    row.fill_(rank+1+i+(16 if src=='b' else 0))
                buffers.append((src+'_dma',dma,None))
                tables,alt=[],[]
                # Identical data for both allocation conditions. Keep all
                # allocations live until the last graph has completed.
                rng=torch.Generator().manual_seed(667+rank)
                for layer in range(2):
                    pair,registered=[],[]
                    for key,width,dtype in (('codes',256,torch.int8),('scales',8,torch.float32)):
                        label=key+str(layer)
                        buf=HostUvaBuffer((rows,width),dtype,device,src+'_'+label,owner)
                        cleanup.callback(buf.close)
                        if key=='codes':
                            buf.tensor.random_(-32,32,generator=rng)
                        else:
                            buf.tensor.random_(1,5,generator=rng).mul_(.25)
                        block=registered_range(ordinary_like(buf.tensor,True),device,cleanup)
                        pair.append(buf)
                        registered.append(block)
                        buffers.extend([(src+'_'+label,buf.tensor,buf),
                                        (src+'_reg_'+label,block.tensor,block)])
                    tables.append(pair)
                    alt.append(registered)
                return dma,tables,alt

        arms={src:allocate(src) for src in SOURCES}

        def transfer(tensor,size):
            # Always copy from eight separate locations, even for the 18 KiB control.
            views=[(dst[i,:size],tensor[i,:size]) for i in range(copies)]
            def run():
                for d,s in views:
                    d.copy_(s,non_blocking=True)
            def check():
                require(torch.equal(dst[:,:size].cpu(),tensor[:,:size].cpu()),'Copy mismatch')
            def reset():
                # Avoid a strided fill on the timed stream.
                dst.zero_()
            return run,check,reset,copies

        def lookup(tables):
            cursor=-1
            def reset(rewind=False):
                nonlocal cursor
                cursor=0 if rewind else (cursor+1)%len(pool)
                ids.copy_(pool[cursor])
                out.zero_()
            def run():
                for i in range(PAIRS):
                    for layer,pair in enumerate(tables):
                        gather_dequantize_host_uva(*pair,ids[i,:,layer,:],head_start=start,
                           local_heads=3,pad_heads=3,vocab_start=first,vocab_end=first+rows,
                           output=out[i,layer])
            def check():
                actual=out.cpu()
                for layer,(codes,scales) in enumerate(tables):
                    pick=(src_ids[cursor,:,:,layer,start:start+3]-first).long().flatten()
                    values=codes.tensor.index_select(0,pick).view(-1,8,32).float()
                    values.mul_(scales.tensor.index_select(0,pick).unsqueeze(-1))
                    require(torch.equal(actual[:,layer],values.view(PAIRS,18,256).bfloat16()),
                            'Engram lookup mismatch')
            return run,check,reset,PAIRS

        def capture(spec):
            run,check,reset,calls=spec
            reset()
            run()
            stream.synchronize()
            check()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):
                run()
            return g,check,reset,calls

        # Capture once from A. Changing the calling CPU never changes the
        # source, destination or graph used by a given row of the experiment.
        graphs={'local':capture(transfer(local,cols))}
        for src,(dma,host,alt) in arms.items():
            for kind,spec in [('dma2m',transfer(dma,cols)),('dma18k',transfer(dma,18432)),
                              ('uva',lookup(host)),('reg',lookup(alt))]:
                graphs[kind+'_'+src]=capture(spec)
        for phase in PHASES:
            with temporary_cpus(cpus['a' if phase=='again' else phase]):
                for key,(graph,check,reset,calls) in graphs.items():
                    if key.startswith(('uva_', 'reg_')):reset(rewind=True)
                    bench(key+'_'+phase,graph.replay,check,calls=calls,reset=reset,capture=False)
        return observe(buffers)
