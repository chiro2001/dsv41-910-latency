import ctypes as c, os
from pathlib import Path
from collections import Counter
import torch,torch.distributed as d
def install():
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group
    import trace910
    cfg=get_current_vllm_config()
    assert __debug__ and cfg.load_config.load_format=='dummy' and cfg.scheduler_config.max_num_seqs==1
    tp=get_tp_group()
    cpu=tp.cpu_group
    group=tp.device_group
    W=8
    r=d.get_rank()
    assert d.get_world_size()==W==tp.world_size==torch.npu.device_count()
    assert r==d.get_rank(cpu)==d.get_rank(group)==torch.npu.current_device()
    assert os.getenv('HCCL_DETERMINISTIC')=='true' and not os.getenv('LX_HIDDEN_SUM')
    s=torch.npu.current_stream()
    torch.ops.load_library(str(Path(__file__).resolve().parent/'reduce/entry.so'))
    size=c.c_size_t(2*1024*1024)
    rt=c.CDLL('libascendcl.so')
    def acl(op,*args):
        rc=getattr(rt,op)(*args)
        if rc:raise RuntimeError(f'{op} {rc}')
    def gather(t):
        items=[torch.empty_like(t) for _ in range(W)]
        d.all_gather(items,t,group=cpu)
        return items
    def remote_setup():
        pid=c.c_int32()
        acl('aclrtDeviceGetBareTgid',c.byref(pid))
        pids=[int(x[0]) for x in gather(torch.tensor([pid.value],dtype=torch.int32))]
        assert len(set(pids))==8 and min(pids)>0
        exports=[];incoming=[];handles=[];outgoing=[];imports=[]
        for i in range(W):
            buf=c.c_void_p()
            acl('aclrtMalloc',c.byref(buf),size,3)
            incoming.append(buf)
            acl('aclrtMemset',buf,size,0,size)
            key=c.create_string_buffer(128)
            if r!=i:
                topo=c.c_uint64()
                acl('aclrtGetDevicesTopo',r,i,c.byref(topo))
                assert topo.value & (32|64), "Expected same-card or switched eight-DIE topology"
                acl('aclrtIpcMemGetExportKey',buf,size,key,c.c_size_t(128),c.c_uint64(0))
                acl('aclrtIpcMemSetAttr',key,0,c.c_uint64(0 if topo.value&32 else 1))
                peer=c.c_int32(pids[i])
                acl('aclrtIpcMemSetImportPid',key,c.byref(peer),c.c_size_t(1))
                exports.append(key)
            handles.append(list(key.raw))
        tokens=gather(torch.tensor(handles,dtype=torch.uint8))
        for i in range(W):
            if i==r:outgoing.append(incoming[i]);continue
            peer=c.create_string_buffer(bytes(tokens[i][r].tolist()))
            buf=c.c_void_p()
            acl('aclrtIpcMemImportByKey',c.byref(buf),peer,c.c_uint64(1))
            imports.append(peer);outgoing.append(buf)
        assert all(p.value for p in outgoing+incoming)
        d.barrier(group=cpu)
        def finish():
            s.synchronize()
            d.barrier(group=cpu)
            for p in imports:acl('aclrtIpcMemClose',p)
            d.barrier(group=cpu)
            for p in exports:acl('aclrtIpcMemClose',p)
            for p in incoming:acl('aclrtFree',p)
            d.barrier(group=cpu)
        return torch.tensor([p.value for p in outgoing+incoming],dtype=torch.int64,device='npu'),finish
    table,finish=remote_setup()
    states=torch.zeros(1024*1024,dtype=torch.uint8,device='npu')
    run=torch.ops.lxhop.reduce
    def errors(states=states):
        lines=states[2*(2*65536+2*1024)+48*128:][:48*128].cpu().view(torch.int32).reshape(48,32)
        failed=lines[:,0]!=0
        if failed.any():
            print('HOP_TIMEOUT rank, [lane, generation, sender]', r,
                  [[i,*lines[i,1:3].tolist()] for i in failed.nonzero().flatten().tolist()],flush=True)
        return int(failed.sum())
    original=d.all_reduce
    mode=os.environ['DSV41_FAST8']
    assert mode in ('on','check')
    d.barrier(group=cpu)
    for t in [6,5]:
        for j in range(3):
            inp=torch.randn((8,t,5120),generator=torch.Generator().manual_seed(906+t+j)).bfloat16()
            x=inp[r].to('npu')
            z=x.clone()
            original(z,group=group)
            run(x,table,states,r)
            bad=int((x.cpu().view(torch.int16)!=z.cpu().view(torch.int16)).sum())
            checks=[v.tolist() for v in gather(torch.tensor([bad,errors()],dtype=torch.int64,device='cpu'))]
            assert not any(any(v) for v in checks),checks
    print('HOP_PREFLIGHT_OK',r,mode,flush=True)
    counter=Counter()
    merge = os.getenv('DSV41_FAST8_SCHEDULE') in ('merge','both','grouped','pipeline','gather')
    groups = [1, 1]
    if merge:
        lib = c.CDLL(str(Path(__file__).resolve().parent/'reduce/hop.so'))
        groups = [lib.fast8_publication_group(i) for i in (0, 1)]
        assert groups == ([7, 4] if os.environ['DSV41_FAST8_SCHEDULE'] in ('grouped','pipeline','gather') else [1, 1])
    epstates=torch.zeros_like(states) if merge else None
    pending=[]
    old_combine=torch.ops.lxr_ep8.combine
    def combine(*xs):
        if len(xs)!=8 or xs[1].shape[0]!=48 or not torch.npu.is_current_stream_capturing():
            return old_combine(*xs)
        assert xs[6]==4 and xs[7].shape==(6,5120) and not pending
        y=old_combine(*xs) if mode=='check' else torch.empty_like(xs[7])
        pending.append((y,list(xs[:6])+[xs[7]],torch.npu.current_stream().npu_stream))
        return y
    if merge:torch.ops.lxr_ep8.combine=combine
    delta=torch.zeros(2,device='npu',dtype=torch.int64)
    def captured(tensor,op=d.ReduceOp.SUM,group=None,async_op=False,**kw):
        if group is not tp.device_group or tuple(tensor.shape) not in ((5,5120),(6,5120)) or not torch.npu.is_current_stream_capturing():
            return original(tensor,op=op,group=group,async_op=async_op,**kw)
        assert op==d.ReduceOp.SUM and not async_op and not kw and tensor.is_contiguous()
        counter[tensor.shape[0]]+=1
        if mode=='check':
            ref=tensor.clone()
            original(ref,group=group)
        if pending:
            y,operands,stream=pending.pop()
            assert y.data_ptr()==tensor.data_ptr() and stream==torch.npu.current_stream().npu_stream
            torch.ops.lxhop.combine(operands,tensor,table,epstates,r)
            counter['merged']+=1
        else:
            run(tensor,table,states,r)
        if mode=='check':
            delta[0].add_((tensor.view(torch.int16)!=ref.view(torch.int16)).long().sum())
            delta[1].add_(1)
    direct = os.environ.get('DSV41_FAST8_SCHEDULE')=='gather'
    if direct:
        from . import wire
        inspect_wire, close_wire = wire.install(tp,table,r,states,errors,mode=='check')
    oldfetch=trace910.fetch
    def collect(*args,**kw):
        ret=oldfetch(*args,**kw)
        if direct:
            ret['hooks']['wire8']=inspect_wire()
        vals=delta.cpu().tolist()
        assert not pending and counter["merged"]==(120 if merge else 0)
        err=errors()+(errors(epstates) if merge else 0)
        print('HOP_TRACE',r,dict(counter),vals,err,flush=True)
        assert counter[6] and counter[5] and not err and not vals[0] and (mode=='on' or vals[1]>0)
        ret['hooks']['peer8']=dict(groups=groups,merged=counter["merged"],t6=counter[6],t5=counter[5],errors=err,diff=vals[0],calls=vals[1])
        return ret
    d.all_reduce=captured
    trace910.fetch=collect
    old_destroy=tp.destroy
    def close(*args,**kwargs):
        torch.npu.synchronize()
        finish()
        if merge:torch.ops.lxr_ep8.combine=old_combine
        if direct:close_wire()
        d.all_reduce=original
        return old_destroy(*args,**kwargs)
    tp.destroy=close
