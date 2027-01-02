"""单设备 T10/T12 校验。先逐位对照全部输入，通过后再交错回放计时。"""
import json,statistics as st
from pathlib import Path
import os
import sys
if not __debug__:
    raise RuntimeError('请勿禁用位型断言')
if not os.environ.get('ASCEND_RT_VISIBLE_DEVICES') or ',' in os.environ['ASCEND_RT_VISIBLE_DEVICES']:
    raise RuntimeError('请选择一个已授权且空闲的设备')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
import torch
import torch_npu
from bench import inputs,capture
import mhc910 as m


def candidate(args):
    return torch.ops.lxr_mhc910_pair.forward(*args,m.NORM_EPS,m.HC_EPS,m.ITERS,204)[:5]


def sample(n,seed):
    kind=('random','zeros','first','peaked','tiny')[seed] if seed<5 else 'random'
    args=inputs(n,9113*n+17*seed,kind)
    if seed>=5:
        if seed%3==0:args[6].mul_(5)
        if seed%3==1:args[1].mul_(10.**(seed%7-3))
        if seed%3==2:
            for j in range(n):args[0][j].mul_(1+j)
    return args


def compare(result,ref):
    diff=[]
    for j,(x,y)in enumerate(zip(result,ref,strict=True)):
        assert x.shape==y.shape and x.dtype==y.dtype==(torch.bfloat16 if j<2 else torch.float32)
        a,b=x.cpu(),y.cpu()
        assert a.isfinite().all()and b.isfinite().all()
        kind=torch.int16 if j<2 else torch.int32
        unequal=(a.view(kind)!=b.view(kind)).reshape(a.size(0),-1)
        diff.append([int(unequal[:8].sum()),int(unequal[8:].sum())])
    return diff


def check(n):
    x=tuple(a.npu()for a in sample(n,0))
    graph,y=capture(lambda:candidate(x),1)
    native,ref=capture(lambda:m.native_mhc(*x),1)
    records=[]
    for i in range(64):
        for dst,val in zip(x,sample(n,i),strict=True):dst.copy_(val)
        native.replay()
        graph.replay()
        torch.npu.synchronize()
        records.append(compare(y,ref))
        if i==0:
            records.append(compare(candidate(x),m.native_mhc(*x)))
    total=torch.tensor(records).sum(0)
    print('CHECK',json.dumps(dict(n=n,tests=len(records),elements=len(records)*n*25624,
                                   diff=total.tolist())),flush=True)
    return not total.any()


def bench(n):
    x=tuple(a.npu() for a in sample(n,70))
    graphs=[capture(fn,64) for fn in (lambda:m.native_mhc(*x),lambda:candidate(x))]
    def timed(k):
        a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        a.record()
        for _ in range(8):graphs[k][0].replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b)*1000/512
    data=[]
    for j in range(16):
        for dst,val in zip(x,sample(n,70+j),strict=True):dst.copy_(val)
        for g,y in graphs:g.replay()
        torch.npu.synchronize()
        assert not torch.tensor(compare(graphs[1][1],graphs[0][1])).any()
        first=j%2
        pair=[timed(first),timed(1-first)]
        data.append(pair if first==0 else pair[::-1])
    print('TIMES',json.dumps(dict(n=n,us=data,medians=list(map(st.median,zip(*data))))),flush=True)


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    m.initialize(custom=False)
    if hasattr(torch.ops.lxr_mhc910_pair,'forward'):
        raise RuntimeError('请在独立进程中测试，避免重复注册')
    torch.ops.load_library(str(HERE.parent/'build/dual/mhc910_pair.so'))
    passed=[check(n)for n in (10,12)]
    if all(passed):
        for n in (10,12):bench(n)
    print('VERDICT',json.dumps(passed),flush=True)
    if not all(passed):raise AssertionError('逐位核验未通过')


if __name__=='__main__':
    main()
