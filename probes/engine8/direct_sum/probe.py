import os,sys,subprocess as sp,time
from pathlib import Path
os.chdir(str(Path(__file__).resolve().parent))
root=Path(sys.argv[1])
if 'LOCAL_RANK' not in os.environ:
    root.mkdir()
    os.environ['LX_DIRECT_START']=str(time.monotonic())
    env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',MASTER_ADDR='127.0.0.1')
    sp.run([sys.executable,'-B','-m','torch.distributed.run','--nnodes=1','--nproc-per-node=8','--rdzv-backend=c10d','--rdzv-endpoint=127.0.0.1:0','probe.py',*sys.argv[1:]],env=env,timeout=220,check=True)
    sys.exit()
import ctypes as c,json,statistics
from datetime import timedelta
import torch,torch_npu,torch.distributed as d
W=8
r=int(os.environ['LOCAL_RANK'])
if not __debug__:raise RuntimeError("Checks required")
assert torch.npu.device_count()==W and __debug__ and os.environ['TASK_QUEUE_ENABLE']=='0'
torch.npu.set_device(r);torch.set_num_threads(1)
s=torch.npu.Stream()
torch.npu.set_stream(s)
d.init_process_group('gloo',timeout=timedelta(seconds=90))
assert d.get_rank()==r and d.get_world_size()==W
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
    return torch.tensor([p.value for p in outgoing+incoming],dtype=torch.int64,device='npu'),finish
table,finish=remote_setup()
run=c.CDLL(str(Path('hop.so').resolve())).run
run.argtypes=[c.c_void_p]*5+[c.c_int]*4
run.restype=None
if r==0:print('MAPPINGS_READY',flush=True)
prime=os.getenv('LX_PRIME_ENTRY')=='1'


isolate=int(os.getenv('LX_DIRECT_ISOLATE','0'))
def progress(stage, i=None):
    if isolate and r==0:
        elapsed=time.monotonic()-float(os.environ['LX_DIRECT_START'])
        print('SUM_STAGE',stage,i,round(elapsed,3),flush=True)


def first_round(parts, states):
    # All launch streams were synchronized before gather. Only inspect this
    # process's own inbox. Never copy peer addresses into the report.
    flags=states[2*(2*65536+2*1024)+48*128:][:parts*128].cpu().view(torch.int32).reshape(parts,32)
    faults=flags[:,0]!=0
    late=missing=0
    for src,ptr in enumerate(table[8:].cpu().tolist()):
        if src==r:
            continue
        buf=(c.c_int32*(parts*32))()
        offset=(2*65536+2*1024)+65536  # odd bank, generation 1
        acl('aclrtMemcpy',c.byref(buf),c.c_size_t(c.sizeof(buf)),c.c_void_p(ptr+offset),
            c.c_size_t(c.sizeof(buf)),2)
        for lane in range(parts):
            if buf[lane*32]!=1:
                missing+=1
            elif faults[lane] and int(flags[lane,1])==1 and int(flags[lane,2])==src:
                late+=1
    stats=gather(torch.tensor([int(faults.sum()),late,missing],dtype=torch.int64))
    if r==0:
        total=torch.stack(stats)
        print('FIRST_MARKERS',json.dumps(dict(affected=int((total[:,0]>0).sum()),
              timeout_lanes=int(total[:,0].sum()),ready_after_wait=int(total[:,1].sum()),
              missing_after_sync=int(total[:,2].sum()),expected=W*(W-1)*parts)),flush=True)


def sweep(parts,kind,t):
    s.synchronize();d.barrier()
    for p in table[8:].cpu().tolist():acl("aclrtMemset",c.c_void_p(p),size,0,size)
    d.barrier()

    states=torch.zeros(1024*1024,dtype=torch.uint8,device='npu')
    def launch(a,b):
        run(s.npu_stream,a.data_ptr(),b.data_ptr(),table.data_ptr(),states.data_ptr(),r,t,parts,kind)
    count=88
    inputs=torch.empty((count,t,5120),device='npu',dtype=torch.bfloat16)
    outputs=torch.empty_like(inputs)
    def update(i):
        rng=torch.Generator().manual_seed(602+i)
        if i%2==0:
            inp=torch.randint(-14,15,(8,count,t,5120),generator=rng).bfloat16()
        else:
            inp=torch.randn((8,count,t,5120),generator=rng).bfloat16()
        inputs.copy_(inp[r]);outputs.zero_()
        return ((inp[0]+inp[1])+(inp[2]+inp[3]))+((inp[4]+inp[5])+(inp[6]+inp[7]))
    def verify(expected,k,stage,iteration=0):
        s.synchronize()
        discrepancy=int((outputs[:k].cpu().view(torch.int16)!=expected[:k].view(torch.int16)).sum())
        start=2*(2*65536+2*1024)+48*128
        flags=states[start:start+48*128].cpu().view(torch.int32).reshape(48,32)
        failed=flags[flags[:,0]!=0,1]
        row=[discrepancy,int(flags.any()),failed.numel(),
             int(failed.min()) if failed.numel() else 0,
             int(failed.max()) if failed.numel() else 0]
        bad=torch.stack(gather(torch.tensor(row,dtype=torch.int64)))
        if bad[:,:2].any():
            if r==0:
                gens=bad[bad[:,2]>0,3:]
                print('VERIFY_FAILED',json.dumps(dict(stage=stage,iteration=iteration,
                      parts=parts,tokens=t,sums=k,affected=int(bad[:,:2].any(dim=1).sum()),
                      diff_elements=int(bad[:,0].sum()),timeout_lanes=int(bad[:,2].sum()),
                      min_last_gen=int(gens[:,0].min()) if len(gens) else None,
                      max_last_gen=int(gens[:,1].max()) if len(gens) else None)),flush=True)
            if prime and k==1 and bad[:,1].any():
                first_round(parts,states)
            raise AssertionError(('reduction verification failed',stage,iteration))
    progress("setup")
    gold=update(0)
    if prime:
        x0,y0=inputs[0],outputs[0]
        args=(s.npu_stream,x0.data_ptr(),y0.data_ptr(),table.data_ptr(),states.data_ptr(),r)
        run(*args,0,parts,kind)
        s.synchronize()
        if r==0:print('ENTRY_PRIMED',parts,t,flush=True)
        d.barrier()
        run(*args,t,parts,kind)
    else:
        s.synchronize();d.barrier()
        launch(inputs[0],outputs[0])
    verify(gold,1,"first")
    progress("first_ok")
    launch(inputs[1],outputs[1]);verify(gold,2,"second")
    progress("second_ok")
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g,stream=s):
        for a,b in zip(inputs.unbind(),outputs.unbind()):launch(a,b)
    progress("captured")
    for i in range(8):
        gold=update(i)
        progress("gold_ready",i)
        s.synchronize();d.barrier()
        g.replay()
        verify(gold,count,"graph",i)
        progress("graph_ok",i)
    pairs=[]
    progress("timing")
    d.barrier()
    for i in range(40):
        a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        a.record();g.replay();b.record()
        if i>=8:pairs.append((a,b))
    verify(gold,count,"timing",i)
    progress("timing_ok")
    us=[a.elapsed_time(b)*1000/count for a,b in pairs]
    m=statistics.median(us)
    if not r:print('HOP',parts,kind,t,round(m,3),flush=True)
    return dict(parts=parts,kind=kind,rows=t,median=m,us=us)
try:
    results=[]
    grouped=os.getenv('LX_SWEEP_GROUPS')=='1'
    for kind in ((1,7,4,2) if grouped else (1,)):
        for parts in ((16,20,24) if grouped else (16,20)):
            for t in ((6,) if parts==24 else (6,5)):
                if not isolate or (parts,t)==(16,isolate):
                    results.append(sweep(parts,kind,t))
    (root/f'r{r}.json').write_text(json.dumps(results))
finally:
    finish()
    d.destroy_process_group()
