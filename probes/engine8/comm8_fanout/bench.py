"""No real model, no HCCL. One Gloo bootstrap pair, one SIO link and 2 or 8 logical destination reductions per launch."""
import ctypes as C, os,sys,datetime,time,hashlib,json,random
from pathlib import Path
import torch,torch_npu,numpy as np,torch.distributed as dist
from ipc import Window,SIZE

if not __debug__:
    raise RuntimeError("This check requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

SLOT=3*1024*1024
READY=2359296
PREP=2621440
CREDITS=2629632
P=C.c_void_p
def opts(k,default):
 return list(map(int,os.getenv(k,default).split(',')))
GRIDS=opts('GRIDS','20,24')
WORLDS=opts('WORLDS','2,8')
DELAYS=opts('DELAYS','0,400')
SEEDS=opts('SEEDS','673,3171')
REPS=int(os.getenv('REPS','6'))
LOOPS=int(os.getenv('LOOPS','8'))
SLOTS=int(os.getenv('SLOTS','3'))
WARM=int(os.getenv('WARM','3'))
BATCH=int(os.getenv('BATCH','24'))
MODES=['whole','tile','aligned']
assert set(GRIDS)<={20,24} and set(WORLDS)<={2,8}
assert SLOTS*len(MODES)*SLOT<=SIZE and SLOTS>=2 and REPS>=1
assert GRIDS and WORLDS and BATCH >= 1 and WARM >= 0 and LOOPS >= 1
assert all(0 <= delay < 2**31 for delay in DELAYS)
assert REPS * (1 + 2 * LOOPS * (WARM + BATCH)) < 2**31 - 2
def state(win,slot,world,grid,mode):
    nbytes=CREDITS+4096-READY
    v=torch.empty(nbytes//4,dtype=torch.int32)
    win.acl('aclrtMemcpy',P(v.data_ptr()),C.c_size_t(nbytes),P(win.local.value+slot*SLOT+READY),C.c_size_t(nbytes),2)
    stamps=v[::32]
    ctrl=stamps[(PREP-READY)//128:][:4]
    tags=stamps[:4*8*48].reshape(4,8,48)
    links=[(i,j) for i in range(world//2) for j in range(world) if j!=2*i+win.rank]
    ids=torch.tensor(links)
    selected=tags[ids[:,0],ids[:,1],:(1 if mode==0 else 2*grid)]
    credits=stamps[(CREDITS-READY)//128:][:32].view(4,8)
    ack=credits[ids[:,0],ids[:,1]]
    assert int(ack.min())==int(ctrl[2])==int(ack.max()),('credit mismatch',win.rank,ctrl.tolist(),int(ack.min()),int(ack.max()))
    marker=hashlib.sha256(stamps[:4*8*48].numpy().tobytes()).hexdigest()[:16]
    return dict(prep=int(ctrl[0]),ack=int(ctrl[1]),epoch=int(ctrl[2]),err=int(ctrl[3]),lo=int(selected.min()),hi=int(selected.max()),n=selected.numel(),digest=marker)
def check_state(win,world,grid,epoch):
    torch.npu.synchronize();dist.barrier()
    for m in range(len(MODES)):
        for j in range(SLOTS):
            s=state(win,m*SLOTS+j,world,grid,m)
            assert s['err']==0 and all(s[k]==epoch for k in ('prep','ack','epoch','lo','hi')),(win.rank,world,grid,m,j,epoch,s)
def reset(win):
    torch.npu.synchronize();dist.barrier()
    win.acl('aclrtMemset',win.local,C.c_size_t(SIZE),0,C.c_size_t(SIZE))
    dist.barrier()
def libsetup():
    lib=C.CDLL(str(Path('tiles.so').resolve()))
    lib.run.argtypes=[P]*5+[C.c_int]*6
    lib.run.restype=None
    return lib
def make(n,world,seed):
    rng=torch.Generator().manual_seed(seed)
    v=torch.randn(n,world,6,5120,generator=rng).to(torch.bfloat16)
    v[:,:,:,0:4]=0
    if world==8:
        v[:,0,:,0]=2**24
        v[:,1,:,0]=1
        v[:,2,:,0]=-2**24
        v[:,3,:,0]=1.5
    v[:,0,:,1:3]=1
    v[:,1,:,1]=1/256
    v[:,1,:,2]=3/256
    v[:,0,:,3]=torch.arange(n)[:,None]
    return v
def fold(v,perm=None):
    order=list(range(v.size(1))) if perm is None else perm
    acc=v[:,order[0]].float()
    for i in order[1:]:acc.add_(v[:,i])
    return acc.bfloat16()
def digest(t):
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
def verify(actual,expected,label):
    t=actual.cpu()
    a,b=t.view(torch.int16),expected.view(torch.int16)
    if not torch.equal(a,b):
        num=int((a!=b).sum());where=(a!=b).nonzero()[0].tolist()
        raise AssertionError(('mismatch',label,num,where,float(t[tuple(where)]),float(expected[tuple(where)])))
def issue(lib,win,x,y,m,grid,world,delay,slot,drop=-1):
    lib.run(torch.npu.current_stream().npu_stream,x.data_ptr(),y.data_ptr(),win.local.value+slot*SLOT,win.remote.value+slot*SLOT,win.rank,grid,world,m,delay,drop)
def stats(v):
    v=np.asarray(v,dtype=np.float64)
    return dict(mean=float(v.mean()),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),minimum=float(v.min()),maximum=float(v.max()))
def run(path,win,lib,grid,world,seed,delay):
    reset(win)
    rank=win.rank
    n=SLOTS*REPS
    cpu=make(n,world,seed)
    ref=fold(cpu)[:,None].expand(-1,world//2,-1,-1).contiguous()
    diff=int((ref[:,0]!=fold(cpu,list(range(0,world,2))+list(range(1,world,2)))).sum())
    if world==8:assert diff>=n*6
    x=cpu[:,rank::2].contiguous().npu()
    outs=torch.empty((len(MODES),n,world//2,6,5120),dtype=torch.bfloat16,device='npu')
    assert all(x[j].is_contiguous() for j in range(n))
    def launch(mode,loop=0):
        for j in range(n):issue(lib,win,x[j],outs[mode,j],mode,grid,world,delay,mode*SLOTS+(j+loop)%SLOTS)
    graphs=[]
    torch.npu.synchronize();dist.barrier()
    for m in range(len(MODES)):
        dist.barrier()
        if rank==0:print("launch",world,grid,m,flush=True)
        launch(m)
        torch.npu.synchronize();dist.barrier()
        verify(outs[m],ref,('eager',rank,grid,world,m))
    check_state(win,world,grid,REPS)
    if rank==0:print('eager PASS',grid,world,seed,delay,'num_reordered_diff',diff,flush=True)
    for m in range(len(MODES)):
        g=torch.npu.NPUGraph();dist.barrier()
        with torch.npu.graph(g):
            for loop in range(LOOPS):launch(m,loop)
        graphs.append(g)
    check_state(win,world,grid,REPS)
    rng=random.Random(seed+grid+delay)
    ev=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    records=[]
    for b in range(WARM+BATCH):
        # Refresh columns in every tile, plus a distinct sequence sentinel in each graph node.
        gen=torch.Generator().manual_seed(seed+100003*b)
        view=cpu[:,:,:,7::32]
        view.copy_(torch.randn(view.shape,generator=gen))
        cpu[:,0,:,3]=torch.arange(n)[:,None]+(b+1)*n
        ref=fold(cpu)[:,None].expand(-1,world//2,-1,-1).contiguous()
        x.copy_(cpu[:,rank::2].contiguous())
        outs.fill_(float('nan'))
        torch.npu.synchronize()
        order=list(range(len(MODES)))
        rng.shuffle(order)
        elapsed=torch.zeros(len(MODES),dtype=torch.float64)
        for m in order:
            dist.barrier(); graphs[m].replay()
            ev[0].record();graphs[m].replay();ev[1].record();ev[1].synchronize()
            elapsed[m]=ev[0].elapsed_time(ev[1])*1000/(n*LOOPS)
        peers=[torch.empty_like(elapsed) for _ in range(2)]
        dist.all_gather(peers,elapsed)
        epoch=REPS*(1+(b+1)*2*LOOPS)
        check_state(win,world,grid,epoch)
        for m in range(len(MODES)):verify(outs[m],ref,(b,rank,grid,world,m))
        key=digest(ref)
        assert not records or key!=records[-1]['hash']
        records.append(dict(order=order,elapsed=[v.tolist() for v in peers],epoch=epoch,hash=key))
    slow=np.max(np.array([v['elapsed'] for v in records[WARM:]]),axis=1)
    summary={k:dict(**stats(slow[:,i]),saved=stats(slow[:,0]-slow[:,i]),wins=int((slow[:,0]>slow[:,i]).sum())) for i,k in enumerate(MODES)}
    payload=dict(seed=seed,grid=grid,world=world,delay_ticks=delay,slots=SLOTS,reps=REPS,loops=LOOPS,batch=BATCH,warm=WARM,
                  modes=MODES,non_associative=diff,checked_rows=(1+BATCH+WARM)*n,summary=summary,records=records)
    (path/f'g{grid}_w{world}_s{seed}_d{delay}_r{rank}.json').write_text(json.dumps(payload,indent=1))
    if rank==0:print('PASS',grid,world,seed,delay,[round(summary[k]['mean'],4) for k in MODES],flush=True)
def worker(rank,path):
    torch.set_num_threads(1);torch.npu.set_device(rank)
    dist.init_process_group('gloo',init_method='file://'+str(path/'gloo'),world_size=2,rank=rank,timeout=datetime.timedelta(seconds=100))
    win=Window(None);win.open();lib=libsetup()
    for grid in GRIDS:
        for world in WORLDS:
            for seed in SEEDS:
                for delay in DELAYS:run(path,win,lib,grid,world,seed,delay)
    win.release();dist.destroy_process_group()
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve();out.mkdir()
    torch.multiprocessing.spawn(worker,args=(out,),nprocs=2,join=True)
