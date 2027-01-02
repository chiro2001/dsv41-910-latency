"""在当前已分配的单设备上用合成权重检查投影与 K 块次序。"""
from pathlib import Path
import torch
import torch_npu
import torch.nn.functional as F

N, K, W = 16160, 5120, 64
TILES = (N+W-1)//W


def positions(inverse=False):
    tile = torch.arange(TILES)[:,None]
    group = torch.where(tile*W < 15360, tile*W//768, 0)
    i = torch.arange(20)[None,:]
    order = (group//2 - (group&1) + (1-2*(group&1))*i) % 20
    if inverse:
        order = order.argsort(1)
    return (tile*20+order).flatten()


def pack(w):
    assert w.shape == (N,K) and w.dtype == torch.bfloat16 and w.is_contiguous()
    p = F.pad(w, (0,0,0,TILES*W-N)).view(TILES,W,K//16,16).transpose(1,2).contiguous()
    def reorder(t, inverse=False):
        ids = positions(inverse).to(w.device)
        return t.view(-1,16,W,16).index_select(0,ids).view_as(t)
    packed = reorder(p)
    assert torch.equal(reorder(packed,True).view(torch.int16), p.view(torch.int16))
    return packed


def check_order(rows, w):
    # 三个分离的非零项。大数正负相消后加一得到 1，提前加一会被 FP32 舍入。
    x = torch.zeros((20,rows,K),dtype=torch.bfloat16)
    for k in range(20):
        for offset,v in enumerate((2.**32,-2.**32,1.)):
            x[k,:,(k+offset)%20*256] = v
    y = torch.stack([F.linear(sample,w) for sample in x.to(w.device)]).cpu()
    order = positions().view(TILES,20) % 20
    if rows in (20,24,40):
        order = torch.arange(20).expand(TILES,20)
    rank = order.argsort(1)
    ids = torch.arange(20)
    last = rank[:,(ids+2)%20]
    hit = (last > rank[:,ids]) & (last > rank[:,(ids+1)%20])
    want = hit.repeat_interleave(W,dim=0)[:N].T.unsqueeze(1)
    assert (y==want).all().item(), f'原生累加次序发生变化，行数 {rows}'


def check():
    assert __debug__, '请保留断言'
    torch.ops.load_library(str(Path(__file__).resolve().parent/'lib/vocab_batch.so'))
    op = torch.ops.vocab_batch.project
    w = torch.ones((N,K),dtype=torch.bfloat16,device='npu')
    for m in (5,6,10,12,20,24,40,48):
        check_order(m,w)
    gen = torch.Generator().manual_seed(1017)
    for rows in (5,6):
        w = torch.randn((N,K),generator=gen).bfloat16().npu()
        p = pack(w)
        for b in (1,2,4,8):
            m = b*rows
            for scale in (1.,.03125,4.,.5):
                x = (torch.randn(m,K,generator=gen)*scale).bfloat16().npu()
                ref = F.linear(x,w)
                for mode in ([0,2] if b==8 else [0]):
                    got = op(x,p,mode+int(rows==5),0,24)
                    assert got.shape==ref.shape and got.dtype==ref.dtype
                    assert torch.equal(got.view(torch.int16),ref.view(torch.int16)), (rows,b,mode)
            print('CHECK',rows,b,flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        check()
