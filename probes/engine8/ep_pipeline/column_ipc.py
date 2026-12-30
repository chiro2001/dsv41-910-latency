"""Direct-sum probe mailbox setup, returning the per-peer base addresses."""
import ctypes as c


def open_table(r,s,world=8):
    import torch
    import torch.distributed as d
    W=world
    assert W in (4,8)
    assert __debug__ and d.get_world_size()==W and r==d.get_rank()==torch.npu.current_device()
    size=c.c_size_t(2*1024*1024)
    rt=c.CDLL('libascendcl.so')
    def acl(op,*args):
        rc=getattr(rt,op)(*args)
        if rc:raise RuntimeError(f'{op} {rc}')
    def gather(t):
        items=[torch.empty_like(t) for _ in range(W)]
        d.all_gather(items,t)
        return items
    def remote_setup():
        pid=c.c_int32()
        acl('aclrtDeviceGetBareTgid',c.byref(pid))
        pids=[int(x[0]) for x in gather(torch.tensor([pid.value],dtype=torch.int32))]
        assert len(set(pids))==W and min(pids)>0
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
                assert topo.value & (32|1|64)
                acl('aclrtIpcMemGetExportKey',buf,size,key,c.c_size_t(128),c.c_uint64(0))
                # Native HCCS links may lack the optional SIO/HCCS selector.
                # Do not alter the access policy or the importing PID restriction.
                link = 0 if topo.value & 32 else 1
                rc = rt.aclrtIpcMemSetAttr(key, 0, c.c_uint64(link))
                if rc == 207000 and topo.value == 1:
                    print('NATIVE_HCCS_DEFAULT', flush=True)
                elif rc:
                    raise RuntimeError(f'aclrtIpcMemSetAttr {rc}')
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
        d.barrier()
        def finish():
            s.synchronize()
            d.barrier()
            for p in imports:acl('aclrtIpcMemClose',p)
            d.barrier()
            for p in exports:acl('aclrtIpcMemClose',p)
            for p in incoming:acl('aclrtFree',p)
            d.barrier()
        pad=[0]*(8-W)
        return [p.value for p in outgoing]+pad+[p.value for p in incoming]+pad,finish
    return remote_setup()
