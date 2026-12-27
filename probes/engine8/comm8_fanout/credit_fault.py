from bench import *
def status(win):
    torch.npu.synchronize();dist.barrier()
    nbytes=CREDITS+4096-READY
    t=torch.empty(nbytes//4,dtype=torch.int32)
    win.acl('aclrtMemcpy',P(t.data_ptr()),C.c_size_t(nbytes),P(win.local.value+READY),C.c_size_t(nbytes),2)
    vals=t[::32]
    ctrl=vals[(PREP-READY)//128:][:4].tolist()
    return dict(prep=ctrl[0],ack=ctrl[1],epoch=ctrl[2],err=ctrl[3],digest=digest(vals.contiguous()))
def case(win,lib,g,w,m,bad):
    rank=win.rank
    reset(win)
    v=make(5,w,7341+g)
    x=v[:,rank::2].contiguous().npu()
    y=torch.zeros((5,w//2,6,5120),device='npu',dtype=torch.bfloat16)
    expected=fold(v)[:,None].expand_as(y)
    torch.npu.synchronize();dist.barrier()
    for j in range(2):
        dist.barrier()
        issue(lib,win,x[j],y[j],m,g,w,0,0)
        torch.npu.synchronize();dist.barrier()
        verify(y[j],expected[j],('normal',rank,j,g,w,m))
        base=state(win,0,w,g,m)
        assert base['err']==0 and base['epoch']==base['ack']==j+1
    # Set one logical source's credit for the last destination of opposite parity
    # to stale epoch zero. Its neighbours still hold epoch two.
    dist.barrier()
    if rank==bad:
        key=(w//2-1)*8 + ((w-2+rank)^1)
        win.acl('aclrtMemset',P(win.local.value+CREDITS+128*key),C.c_size_t(32),0,C.c_size_t(32))
    dist.barrier()
    for j in range(2,5):
        dist.barrier()
        issue(lib,win,x[j],y[j],m,g,w,0,0)
        curr=status(win)
        if j==2:
            assert curr['err']==-1 and curr['epoch']==curr['ack']==2,curr
            frozen=curr
        else:assert curr==frozen
        assert torch.count_nonzero(y[j].cpu())==0
    return dict(rank=rank,grid=g,world=w,mode=m,stale_rank=bad,after=frozen,extra=2)
def work(rank,path):
    torch.set_num_threads(1);torch.npu.set_device(rank)
    dist.init_process_group('gloo',init_method='file://'+str(path/'gloo'),world_size=2,rank=rank,timeout=datetime.timedelta(seconds=100))
    win=Window(None);win.open();lib=libsetup()
    rows=[]
    for g in GRIDS:
        for w in WORLDS:
            for m in range(3):
                for bad in [0,1]:
                    rows.append(case(win,lib,g,w,m,bad))
                    if rank==0:print('PASS credit',g,w,m,bad,flush=True)
    (path/f'credit{rank}.json').write_text(json.dumps(rows,indent=2))
    win.release();dist.destroy_process_group()
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve();out.mkdir()
    torch.multiprocessing.spawn(work,args=(out,),nprocs=2,join=True)
