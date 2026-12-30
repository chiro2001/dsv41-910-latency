"""Fixed T6 route controls for dummy scaling, without new per-layer device launches."""
import argparse
from pathlib import Path

import numpy as np


def stats(ids):
    if (ids.shape!=(40,6,6) or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=384
            or not np.all(np.diff(np.sort(ids,axis=2),axis=2)>0)):
        raise ValueError('Invalid global T6 route')
    counts=[]
    for x in ids.astype(np.int64):
        owners=np.unique(x)//48
        counts.append(np.bincount(owners,minlength=8))
    return np.array(counts)


def representative(frames):
    if frames.ndim!=4 or len(frames)<2:
        raise ValueError('Need several T6 steps')
    a=np.stack([stats(x) for x in frames])
    # Match the distribution of the layer maximum, all ranks and per-rank totals.
    hist=lambda x:np.bincount(x.ravel(),minlength=37).cumsum()
    metrics=np.concatenate([np.array([hist(x.max(-1)) for x in a])/40,
                            np.array([hist(x) for x in a])/320,a.sum(1)/240],axis=1)
    distance=np.abs(metrics-metrics.mean(0)).sum(1)
    return int(distance.argmin())


def packed(ids,world,fold):
    counts=stats(ids)
    if world not in (1,2,4,8):
        raise ValueError(world)
    # Use a bijective relabeling, retaining the Top6 order and local expert IDs.
    # Rank r in the folded run gets the heaviest logical shard congruent to r.
    selected=np.arange(8)[None,:].repeat(40,0)
    if fold:
        rows=np.stack([np.bincount(x.astype(np.int64).ravel()//48,minlength=8) for x in ids])
        for j in range(40):
            for r in range(world):
                pool=np.arange(r,8,world)
                k=pool[(37*counts[j,pool]+rows[j,pool]).argmax()]
                selected[j,r],selected[j,k]=int(k),int(r)
    global_ids=ids.astype(np.int32)
    local=np.empty((world,40,48),dtype='<i4')
    for j,x in enumerate(global_ids):
        remapped=selected[j,x//48]*48+x%48
        local[:,j,:36]=remapped.ravel()
        for r in range(world):
            for t,row in enumerate(remapped):
                mask=sum(1 << int(e%48) for e in row if e//48==r)
                local[r,j,36+2*t:38+2*t]=np.array([mask],dtype='<u8').view('<i4')
    return local


def overlay(src):
    def patch(a,b):
        nonlocal src
        if src.count(a)!=1:
            raise ValueError('Unexpected route hook revision')
        src=src.replace(a,b)
    patch('    stack=[];ready=[];live=[]', '''    stack=[];ready=[];live=[]
    import numpy as np
    from .fixed_routes import packed, stats as route_stats
    ids0=np.load(Path(__file__).with_name('fixed.npy'),allow_pickle=False)
    world=torch.distributed.get_world_size()
    assert int(os.environ['FIXED_WORLD'])==world
    fixed_kind=os.environ['FIXED_KIND']
    assert fixed_kind in ('natural','folded')
    ids_all=packed(ids0,world,fixed_kind=='folded')
    host=torch.from_numpy(ids_all[torch.distributed.get_rank()])
    fixed=host.to('npu')
    counts=route_stats(ids_all[0,:,:36].reshape(40,6,6))
    signature=dict(kind=fixed_kind,world=world,global_sha=hashlib.sha256(ids0.tobytes()).hexdigest(),
                   mapped_sha=hashlib.sha256(ids_all[0,:,:36].tobytes()).hexdigest(),
                   peak=int(counts[:,:world].max(1).sum()),layers=counts[:,:world].sum(0).tolist())
    owners=[]''')
    patch('        return tuple(parts)', '''        j=(stats['take']-1)%40
        if len(owners)<40:
            assert len(owners)==j and owner not in owners
            owners.append(owner)
        assert owners[j]==owner
        assert parts[1].shape==(48,) and parts[1].dtype==torch.int32
        return (parts[0],fixed[j],parts[2],parts[3])''')
    patch('        return r\n    op.choose=', '''        assert torch.equal(fixed.cpu(),host) and len(owners)==40
        r['hooks']['fixed_routes']=signature
        return r
    op.choose=''')
    compile(src,'route.py','exec')
    return src


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('routes',type=Path,nargs='+')
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    x=np.concatenate([np.load(f,allow_pickle=False) for f in a.routes])
    idx=representative(x)
    a.out.mkdir(exist_ok=False,parents=True)
    np.save(a.out/'fixed.npy',x[idx],allow_pickle=False)
    (a.out/'route.py').write_text(overlay((Path(__file__).parent.parent/'fast8/route.py').read_text()))
    print('Selected step',idx,'peak count',stats(x[idx]).max(-1).sum())
