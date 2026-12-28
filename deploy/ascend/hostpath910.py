"""Isolate pinned DMA, host enqueue and the two 0.35 Engram lookups on T6."""
from contextlib import ExitStack
import ctypes
from types import SimpleNamespace

from weights import require

PAIRS=16
HEAD_ROWS=131072


def ordinary_like(tensor, align):
    import torch
    extra=(65536//tensor.element_size()) if align else 0
    raw=torch.empty(tensor.numel()+extra,dtype=tensor.dtype,device='cpu',pin_memory=False)
    begin=(-raw.data_ptr()%65536)//tensor.element_size() if align else 0
    return raw.narrow(0,begin,tensor.numel()).view_as(tensor).copy_(tensor)


def registered_range(tensor,device,cleanup):
    """Use 0.35's mapping ABI on a separately owned, already populated CPU range."""
    import torch
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, _host_library

    lib=_host_library()
    size=tensor.numel()*tensor.element_size()
    rows=tensor.shape[0]
    ptr=ctypes.c_void_p(tensor.data_ptr())
    require(tensor.is_contiguous() and ptr.value%65536==size%65536==0 and
            tensor.device.type=='cpu' and not tensor.is_pinned(),'Expected aligned ordinary CPU range')
    block=SimpleNamespace(tensor=tensor,ptrs=None,_registered=False)
    def close():
        torch.npu.synchronize()
        rc=lib.aclrtHostUnregister(ptr)
        require(rc==0,f'Host unregister failed rc={rc}')
        block._registered=False
    rc=lib.aclrtHostRegisterV2(ptr,size,DeviceOperator.host_register_flags())
    require(rc==0,f'Ordinary CPU registration failed rc={rc}')
    block._registered=True
    cleanup.callback(close)
    addr=ctypes.c_void_p()
    rc=lib.aclrtHostGetDevicePointer(ptr,ctypes.byref(addr),0)
    require(rc==0 and addr.value,f'Mapping CPU range failed rc={rc}')
    block.ptrs=torch.tensor([addr.value+i*(size//rows) for i in range(0,rows,CHUNK_ROWS)],
                            dtype=torch.int64,device=device)
    return block


def measure(bench, rank, register=False):
    import torch
    from placement910 import observe
    from vllm_ascend.models.deepseek_v41.engram.npu import (
        HostUvaBuffer, gather_dequantize_engram_int8, gather_dequantize_host_uva)

    # Use a static pinned source, separate destinations and an untimed clear.
    size=2*2**20
    pinned=torch.empty((8,size),dtype=torch.uint8,pin_memory=True)
    for i,src in enumerate(pinned):
        src.fill_(rank+1+i)
    dst=torch.empty_like(pinned,device='npu')
    targets=list(zip(dst.unbind(),pinned.unbind()))
    def copy_all():
        for destination,source in targets:
            destination.copy_(source,non_blocking=True)
    def check_copy(n):
        require(torch.equal(dst[:n].cpu(),pinned[:n]),'Pinned DMA mismatch')
    d,s=targets[0]
    bench('h2d2m',lambda:d.copy_(s,non_blocking=True),lambda:check_copy(1),capture=False,
          reset=d.zero_,submit='submit2m')
    bench('graph2m',copy_all,lambda:check_copy(8),calls=8,reset=dst.zero_)
    local_src=dst.clone()
    local_pairs=list(zip(dst.unbind(),local_src.unbind()))
    def copy_local():
        for destination,source in local_pairs:
            destination.copy_(source,non_blocking=True)
    bench('local2m',copy_local,lambda:check_copy(8),calls=8,reset=dst.zero_)

    # One logical TP8 shard per participating rank, even for a two-device check.
    # The physical table is smaller, but the two INT8/FP32 launches use the
    # same token count, ID stride, heads, width and scale groups as 1214.
    device=dst.device
    owner=torch.nn.Module()
    rng=torch.Generator().manual_seed(157+rank)
    rows=3*HEAD_ROWS
    start=3*rank
    first=rank*rows
    ids_cpu=torch.randint(HEAD_ROWS,(48,PAIRS,6,2,24),generator=rng,dtype=torch.int32)
    ids_cpu.add_(torch.arange(24,dtype=torch.int32)*HEAD_ROWS)
    pool=ids_cpu.to(device)
    ids=torch.empty_like(pool[0])
    out=torch.empty((PAIRS,2,18,256),device=device,dtype=torch.bfloat16)
    with ExitStack() as cleanup:
        def table(width, dtype, name):
            block=HostUvaBuffer((rows,width),dtype,device,name,owner)
            cleanup.callback(block.close)
            return block
        host=[]
        local=[]
        for layer in range(2):
            codes=table(256,torch.int8,f'codes{layer}')
            scales=table(8,torch.float32,f'scales{layer}')
            codes.tensor.random_(-32,32,generator=rng)
            scales.tensor.random_(1,5,generator=rng).mul_(.25)
            host.append((codes,scales))
            local.append((codes.tensor.to(device),scales.tensor.to(device)))

        def call(use_host, count=PAIRS, tables=host):
            for i in range(count):
                for layer in range(2):
                    spec=dict(head_start=start,local_heads=3,pad_heads=3,
                              vocab_start=first,vocab_end=first+rows,output=out[i,layer])
                    hashes=ids[i,:,layer,:]
                    if use_host:
                        gather_dequantize_host_uva(*tables[layer],hashes,**spec)
                    else:
                        gather_dequantize_engram_int8(*local[layer],hashes,256,**spec)

        def check(count=PAIRS):
            actual=out[:count].cpu()
            for layer,(c,s) in enumerate(host):
                index=(ids_cpu[cursor,:count,:,layer,start:start+3]-first).long().flatten()
                vals=c.tensor.index_select(0,index).view(-1,8,32).float()
                scale=s.tensor.index_select(0,index).unsqueeze(-1)
                ref=(vals*scale).bfloat16().view(count,18,256)
                require(torch.equal(actual[:,layer],ref),'Engram lookup mismatch')

        def reset():
            nonlocal cursor
            cursor=0 if hot else (cursor+1)%len(pool)
            ids.copy_(pool[cursor])
            out.zero_()

        for key,via_host,hot in (('hbm_pair',False,False),('uva_pair',True,False),
                                 ('uva_hot_pair',True,True)):
            cursor=-1
            bench(key,lambda:call(via_host),check,calls=PAIRS,reset=reset)

        # Ordinary host tables, two slots of selected BF16 rows per layer.
        # Keep the mapped table as a separate, independent reference.
        cpu=[tuple(ordinary_like(t.tensor,register) for t in pair)
             for pair in host]
        slots=torch.empty((2,2,18,256),dtype=out.dtype,device='cpu',pin_memory=True)
        require(slots.is_pinned() and all(not t.is_pinned() for pair in cpu for t in pair),
                'Unable to distinguish staging buffers from ordinary host tables')
        stream=torch.npu.current_stream()
        ready=[torch.npu.Event() for _ in range(2)]
        used=[False,False]
        turn=0

        def stage(count, roundtrip=False):
            nonlocal turn
            for i in range(count):
                slot=turn
                turn=1-turn
                if used[slot]:
                    ready[slot].synchronize()
                hashes=ids[i].cpu() if roundtrip else ids_cpu[cursor,i]
                for layer,(codes,scales) in enumerate(cpu):
                    ix=(hashes[:,layer,start:start+3]-first).long().flatten()
                    values=codes.index_select(0,ix).view(18,8,32).float()
                    values.mul_(scales.index_select(0,ix).unsqueeze(-1))
                    rows_bf16=slots[slot,layer]
                    rows_bf16.copy_(values.view(18,256))
                    out[i,layer].copy_(rows_bf16,non_blocking=True)
                ready[slot].record(stream)
                used[slot]=True

        # One pair per step, identical changing IDs and completion fence.
        # Charge D2H only when the host has to wait for hashes from the NPU.
        hot=False
        # Single graph dispatch + fence floor with the same 18 KiB output.
        src=out[0].clone().fill_(rank+1)
        def check_copy_pair():
            require(torch.equal(out[0],src),'Small copy mismatch')
        bench('wall_copy',lambda:out[0].copy_(src),check_copy_pair,reset=out.zero_,wall=True)
        for key,fn,capture in (('wall_hbm',lambda:call(False,1),True),
                               ('wall_uva',lambda:call(True,1),True),
                               ('wall_stage',lambda:stage(1),False),
                               ('wall_roundtrip',lambda:stage(1,True),False)):
            cursor=-1
            bench(key,fn,lambda:check(1),reset=reset,capture=capture,wall=True)
        for key,fn,capture in (('flow_hbm',lambda:call(False),True),
                               ('flow_uva',lambda:call(True),True),
                               ('flow_stage',lambda:stage(PAIRS),False)):
            cursor=-1
            bench(key,fn,check,calls=PAIRS,reset=reset,capture=capture,wall=True)
        # Keep both the source allocation and the eight copy destinations.
        bench('graph2m_end',copy_all,lambda:check_copy(8),calls=8,reset=dst.zero_)
        buffers=[('h2d',pinned,None),('slots',slots,None)]
        for layer,pair in enumerate(host):
            for name,block in zip(('codes','scales'),pair):
                buffers.append((f'{name}{layer}',block.tensor,block))
        buffers.append(('cpu',cpu[0][0],None))
        notes=observe(buffers)
        if register:
            # All staging work has finished. Only now register those same four
            # ordinary buffers. The baseline tensors remain the CPU oracle.
            alt=[tuple(registered_range(t,device,cleanup) for t in pair) for pair in cpu]
            cursor=-1
            bench('registered_pair',lambda:call(True,tables=alt),check,calls=PAIRS,reset=reset)
            cursor=-1
            bench('uva_recheck',lambda:call(True),check,calls=PAIRS,reset=reset)
            notes.update(observe([(f'alt_{name}{i}',b.tensor,b)
                                  for i,pair in enumerate(alt)
                                  for name,b in zip(('codes','scales'),pair)]))
        return notes
