from bench import *
def scenario(path,win,lib,grid,world,mode,late):
    rank=win.rank
    reset(win)
    n=9
    cpu=make(n,world,11029+grid)
    ref=fold(cpu)[:,None].expand(-1,world//2,-1,-1).contiguous()
    src=cpu[:,rank::2].contiguous().npu()
    dst=torch.zeros_like(ref,device='npu')
    torch.npu.synchronize();dist.barrier()
    for k in range(6):
        dist.barrier()
        if rank==late:time.sleep(.00035)
        issue(lib,win,src[k],dst[k],mode,grid,world,0,0)
        torch.npu.synchronize();dist.barrier()
        verify(dst[k],ref[k],('delayed',rank,k,grid,world,mode))
        st=state(win,0,world,grid,mode)
        assert st['err']==0 and all(st[tag]==k+1 for tag in ('lo','hi','ack','epoch','prep')),st
    # Keep the data transfer but omit exactly one source's publication.
    bad=(world-2+late)*48+(0 if mode==0 else 2*grid-1)
    dist.barrier()
    issue(lib,win,src[6],dst[6],mode,grid,world,0,0,bad if rank==late else -1)
    torch.npu.synchronize();dist.barrier()
    one=state(win,0,world,grid,mode)
    assert one['err']<0 and one['epoch']==one['ack']==6,one
    if rank!=late:assert one['lo']==6,one
    for k in (7,8):
        dist.barrier()
        issue(lib,win,src[k],dst[k],mode,grid,world,0,0)
        torch.npu.synchronize();dist.barrier()
        assert state(win,0,world,grid,mode)==one
        assert torch.count_nonzero(dst[k].cpu())==0
    return dict(rank=rank,grid=grid,world=world,mode=mode,late=late,delayed_ok=6,skipped=bad,after=one,frozen=2)
def worker_fault(rank,path):
    torch.set_num_threads(1);torch.npu.set_device(rank)
    dist.init_process_group('gloo',init_method='file://'+str(path/'gloo'),world_size=2,rank=rank,timeout=datetime.timedelta(seconds=100))
    win=Window(None);win.open();lib=libsetup()
    out=[]
    for grid in GRIDS:
        for world in WORLDS:
            for mode in range(len(MODES)):
                for late in (0,1):
                    row=scenario(path,win,lib,grid,world,mode,late)
                    out.append(row)
                    if rank==0:print('PASS latch',grid,world,mode,late,flush=True)
    (path/f'fault{rank}.json').write_text(json.dumps(out,indent=1))
    win.release();dist.destroy_process_group()
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve();out.mkdir()
    torch.multiprocessing.spawn(worker_fault,args=(out,),nprocs=2,join=True)
