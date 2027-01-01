"""原生 TP8 BF16 通信微测。设备库只在设备入口内加载。"""
from datetime import timedelta
import json,os,sys,time
from pathlib import Path
from .checks import (WORLD,WIDTH,HALF,FULL,CASES,ORDERS,FRAMES,CROSS,ROUNDS,BLOCKS,
                    config,values,difference,compare,cross_differences,all_ok,exact,require)


class Paths:
    def __init__(self,t,dist,group,kind,factor):
        self.t,self.dist,self.group=t,dist,group
        self.kind,self.factor=kind,factor
        if kind=='muls_add':
            # 与注册自定义算子同一实现。这里直调原生函数，缺失时报错，绝不换分支。
            from vllm_ascend.ops.triton.muls_add import muls_add_triton
            self.fused=muls_add_triton

    def gather(self,part):
        t=self.t
        out=t.empty((len(part)*WORLD,part.shape[1]),dtype=part.dtype,device=part.device)
        self.dist.all_gather(list(t.tensor_split(out,WORLD,dim=0)),part,self.group)
        return out

    def combine(self,shared,routed):
        if self.kind=='muls_add':
            return self.fused(routed,shared,self.factor)
        if self.factor!=1.:
            routed*=self.factor
        if self.kind=='foreach_add':
            return self.t._foreach_add([shared],[routed])[0]
        return shared+routed

    def run(self,mode,shared,route,tap=None):
        # 同一函数用于逐位和计时。前者仅保留局部原生产物供调用结束后回读。
        if mode=='A':
            full=self.gather(route)
            self.dist.all_reduce(shared,group=self.group)
            if tap is not None:
                tap['ar']=shared
                tap['route_ag']=full.clone()
            return self.combine(shared,full)
        require(mode=='B','未知通信臂')
        local=self.t.empty_like(route)
        self.dist.reduce_scatter_tensor(local,shared,op=self.dist.ReduceOp.SUM,group=self.group)
        merged=self.combine(local,route)
        if tap is not None:
            tap['local']=local
            tap['local_mix']=merged
        return self.gather(merged)


class Worker:
    def __init__(self,t,dist,group,rank,kind,factor):
        self.t,self.dist,self.group,self.rank=t,dist,group,rank
        self.paths=Paths(t,dist,group,kind,factor)

    def vote(self,ok):
        count=self.t.tensor([int(ok)],dtype=self.t.int32,device='npu')
        self.dist.all_reduce(count,op=self.dist.ReduceOp.SUM,group=self.group)
        return int(count.cpu().item())==WORLD

    def load(self,a):
        import numpy as np
        return self.t.from_numpy(a.view(np.int16)).view(self.t.bfloat16).to('npu')

    def bits(self,x):
        import numpy as np
        require(x.dtype==self.t.bfloat16 and x.ndim==2 and x.shape[1]==WIDTH
                and x.is_contiguous(),'设备输出类型或布局不符')
        return x.detach().cpu().view(self.t.int16).numpy().view(np.uint16)

    def sample(self,case,start,n):
        route_start=start+self.rank*n//WORLD
        return values(case,self.rank,start,n),values(case,self.rank,route_start,n//WORLD,route=True)

    def capture(self,inputs,order):
        sh,rt=inputs
        tap={}
        for arm in order:
            x,r=self.load(sh),self.load(rt)
            y=self.paths.run(arm,x,r,tap)
            tap['native' if arm=='A' else 'new']=y
            if arm=='B':
                tap['after']=x
        # 额外通信严格在两个原生顺序样本之后，均不计时。
        tap['rs']=self.paths.gather(tap['local'])
        tap['ar_rank0']=tap['ar'].clone()
        self.dist.broadcast(tap['ar_rank0'],src=0,group=self.group)
        out={k:self.bits(z) for k,z in tap.items()}
        out.update(input=sh,route=rt)
        return out

    def validate(self):
        records,cross=[],[]
        for case in CASES:
            pieces=[]
            for n,start in FRAMES:
                pair=self.sample(case,start,n)
                first=None
                for order in ORDERS:
                    a=self.capture(pair,order)
                    checks=compare(case,self.rank,start,n,a,first)
                    records.append(dict(case=case,start=start,n=n,order=order,checks=checks))
                    if first is None:
                        first={k:a[k] for k in CROSS}
                    del a
                pieces.append(first)
                del pair
            cross.append(dict(case=case,checks=cross_differences(pieces)))
            del pieces,first
        return records,cross

    def speed(self,n):
        # 每次 AR 都会原地改写输入，B 臂还可能原地缩放 route。
        # 在计时窗外同时刷新两套输入，窗口内每项只消费一次。
        t=self.t
        pair=self.sample('normal',0,n)
        src,part=map(self.load,pair)
        raw=self.capture(pair,'BA')
        checks=compare('normal',self.rank,0,n,raw)
        gate=all(exact(v) for v in checks.values())
        expected=raw['native']
        del raw,pair
        if not self.vote(gate):
            return [],dict(n=n,order=-1,reason='repeat',checks=checks)
        buffers=[(t.empty_like(src),t.empty_like(part)) for _ in range(ROUNDS)]
        begin=t.npu.Event(enable_timing=True)
        end=t.npu.Event(enable_timing=True)
        rows=[]
        for i,mode in enumerate('ABBA'+''.join(BLOCKS),-4):
            for x,y in buffers:
                x.copy_(src)
                y.copy_(part)
            # 同组短整数操作只作计时前对齐，事件和主机时间均不含该次通信。
            require(self.vote(True),'计时前同步失败')
            t.npu.synchronize()
            wall=time.perf_counter_ns()
            begin.record()
            for x,y in buffers:
                result=self.paths.run(mode,x,y)
            end.record()
            t.npu.synchronize()
            elapsed=time.perf_counter_ns()-wall
            event_us=begin.elapsed_time(end)*1e3/ROUNDS
            last=difference(expected,self.bits(result))
            del result
            if not self.vote(exact(last)):
                return [],dict(n=n,order=i,reason='last',last=last)
            if i>=0:
                rows.append(dict(n=n,order=i,mode=mode,wall_us=elapsed/1e3/ROUNDS,npu_us=event_us))
        return rows,None

    def execute(self):
        records,cross=self.validate()
        proceed=self.vote(all_ok(records))
        timed=[]
        failed=None
        if proceed:
            for n in (HALF,FULL):
                block,failed=self.speed(n)
                if failed is not None:
                    timed=[]
                    break
                timed.extend(block)
        return dict(rank=self.rank,correctness=records,cross=cross,gate=proceed,rows=timed,
                    timing_failure=failed)


def main():
    import argparse
    parser=argparse.ArgumentParser(description='同机八路共享专家规约顺序对照')
    parser.add_argument('dest',type=Path,help='本次运行的独立空目录')
    parser.add_argument('--merge',default='plain_add')
    parser.add_argument('--factor',type=float,default=1.0)
    args=parser.parse_args()
    require(args.dest.is_dir(),'请提供独立结果目录')
    kind,factor=args.merge,args.factor
    plan=config(kind,factor)
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
    from deploy.ascend.comm910 import apply_mode
    os.environ.setdefault('HCCL_BUFFSIZE','256')
    settings=apply_mode('deterministic')
    require(settings['HCCL_DETERMINISTIC']=='true' and settings['HCCL_BUFFSIZE']=='256','通信设置异常')
    import torch as t
    import torch_npu
    import torch.distributed as dist
    rank=int(os.environ['LOCAL_RANK'])
    require(int(os.environ['WORLD_SIZE'])==WORLD==t.npu.device_count() and
            int(os.environ['RANK'])==rank in range(WORLD),'设备或进程数量错误')
    t.npu.set_device(rank)
    t.set_num_threads(1)
    timeout=timedelta(seconds=240)
    dist.init_process_group(backend='hccl',timeout=timeout)
    try:
        ranks=list(range(WORLD))
        group=dist.new_group(ranks=ranks,backend='hccl',timeout=timeout)
        require(dist.get_world_size(group)==WORLD and dist.get_rank(group)==rank
                and dist.get_backend(group)=='hccl','TP 组拓扑不符')
        if hasattr(dist,'get_process_group_ranks'):
            require(dist.get_process_group_ranks(group)==ranks,'TP 组秩序错误')
        with t.inference_mode():
            result=Worker(t,dist,group,rank,kind,factor).execute()
        result.update(plan=plan,settings=settings,backend='hccl',group=ranks)
        with (args.dest/f'bench{rank}.json').open('x') as f:
            json.dump(result,f,allow_nan=False,separators=(',',':'))
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
