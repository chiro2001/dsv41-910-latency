"""八路预填充输出重组，比较同形状的视图列表与连续输出。"""
import os,json,time,datetime
if not __debug__:
    raise RuntimeError("要求启用运行时检查")
from pathlib import Path
import torch as t
import torch_npu
import torch.distributed as dist

def main():
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8 and int(os.environ['RANK'])==rank
    assert t.npu.device_count()==8
    t.npu.set_device(rank)
    t.set_num_threads(1)
    dist.init_process_group(backend='hccl',timeout=datetime.timedelta(seconds=120))
    try:
        group=dist.group.WORLD
        def one(src,mode):
            dst=t.empty((2048,5120),dtype=src.dtype,device=src.device)
            if mode=='list':
                dist.all_gather(list(t.tensor_split(dst,8,dim=0)),src,group)
            else:
                assert mode=='tensor'
                dist.all_gather_into_tensor(dst,src,group=group)
            return dst
        # 直接构造可预测的 BF16 位型，每路不同。检查两个 API 的全量原样回读和顺序。
        src=t.arange(256*5120,dtype=t.int32).reshape(256,5120)
        all_src=[(src%1024+q*1024).to(t.int16).view(t.bfloat16) for q in range(8)]
        x=all_src[rank].to('npu')
        ref=t.cat(all_src).view(t.int16)
        def check():
            a=one(x,'list')
            b=one(x,'tensor')
            ok=[t.equal(y.view(t.int16).cpu(),ref) for y in (a,b)]
            assert all(ok)
        check()
        for _ in range(8):
            for mode in ('list','tensor'):
                one(x,mode)
        t.npu.synchronize()
        data=[]
        loops=20
        start=t.npu.Event(enable_timing=True)
        stop=t.npu.Event(enable_timing=True)
        for i in range(8):
            for mode in ('list','tensor','tensor','list'):
                ready=one(x,'tensor')
                t.npu.synchronize()
                t0=time.perf_counter_ns()
                start.record()
                for _ in range(loops):
                    out=one(x,mode)
                stop.record()
                t.npu.synchronize()
                t1=time.perf_counter_ns()
                data.append(dict(order=len(data),mode=mode,wall_us=(t1-t0)/1000/loops,
                                 npu_us=start.elapsed_time(stop)*1000/loops))
        check()
        with Path(f'bench{rank}.json').open('x') as f:
            json.dump(dict(rank=rank,rounds=loops,ok=True,rows=data),f,allow_nan=False)
    finally:
        dist.destroy_process_group()

if __name__=='__main__': main()
