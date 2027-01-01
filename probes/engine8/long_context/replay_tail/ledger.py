"""同实例两次冷请求按混排帧逐元素比较尾部张量，仅在设备所属进程保留临时副本。"""
from functools import wraps

TARGET = (131072,2)
MAX_BYTES = 64<<20


def require(ok,reason):
    if not ok:
        raise RuntimeError(reason)


class Ledger:
    def __init__(self,torch):
        self.t=torch
        self.bytes=0
        self.frames=[]

    def add(self,values):
        require(len(self.frames)<64 and len(values)>=2,'尾层回放次数或输出数错误')
        frame=[]
        for x in values:
            require(x is not None and x.ndim>=1 and x.shape[0]==7,'尾层输出规格变化')
            self.bytes+=x.numel()*x.element_size()
            require(self.bytes<=MAX_BYTES,'比对副本超预算')
            frame.append(x.detach().clone())
        self.frames.append(frame)

    def close(self,base):
        require(len(self.frames)==64 and (base is None or len(base)==64),'尾层覆盖不足')
        reference=[]
        counts=[0]*len(self.frames[0])
        diff=[0]*len(counts)
        first=None
        for k,frame in enumerate(self.frames,1):
            require(len(frame)==len(counts),'辅助输出数变化')
            row=[]
            for j,x in enumerate(frame):
                cpu=x.cpu().contiguous()
                if cpu.is_floating_point():
                    require(bool(self.t.isfinite(cpu).all()),'非有限输出')
                counts[j]+=cpu.numel()
                bits=cpu.view(self.t.uint8).reshape(cpu.numel(),cpu.element_size())
                if base is None:
                    row.append((tuple(cpu.shape),cpu.dtype,bits))
                else:
                    shape,dtype,expected=base[k-1][j]
                    require(tuple(cpu.shape)==shape and dtype==cpu.dtype,'对照布局变化')
                    d=int((expected!=bits).any(dim=1).sum())
                    diff[j]+=d
                    if d and first is None:first=[k,j]
            if base is None:reference.append(row)
        self.frames.clear()
        return reference,dict(frames=64,bytes=self.bytes,counts=counts,different=diff,first=first)


def hook(cls,ledger):
    original=cls.__call__
    @wraps(original)
    def call(replay,*a,**kw):
        if (replay.skip_decoder or replay.rows is None or replay.rows.numel()!=7 or a[2].shape[0]!=2048):
            return original(replay,*a,**kw)
        require(replay.num_actual_rows==7 and not replay.sequence_parallel and replay.num_padded_rows is None,
                '混排批次不匹配')
        fn=replay.run_layers
        @wraps(fn)
        def capture(*args,**kwargs):
            result=fn(*args,**kwargs)
            ledger.add(result)
            return result
        replay.run_layers=capture
        try:
            return original(replay,*a,**kw)
        finally:
            replay.run_layers=fn
    cls.__call__=call
    def restore():
        require(cls.__call__ is call,'其他组件改动了回放入口')
        cls.__call__=original
    return restore


def arm(worker,i,mode,length,batch):
    require(mode in ('control','check') and getattr(worker,'_audit_mix',None) is None,'诊断状态')
    ledger=restore=None
    if (length,batch)==TARGET:
        import torch
        from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
        require((mode=='control')==(getattr(worker,'_mix_ref',None) is None),'同形状参考顺序')
        ledger=Ledger(torch)
        restore=hook(AscendDecoderReplayLayers,ledger)
    worker._audit_mix=i,mode,ledger,restore


def seal(worker,i):
    case,mode,ledger,restore=worker._audit_mix
    worker._audit_mix=None
    require(i==case,'跨批次')
    out=dict(rank=int(worker.rank),case=i,mode=mode)
    if ledger is not None:
        restore()
        ref,data=ledger.close(getattr(worker,'_mix_ref',None))
        worker._mix_ref=ref if mode=='control' else None
        out.update(data)
    return out


def validate(reports,i,mode,length,batch):
    require(sorted(r['rank']for r in reports)==list(range(8)),'逻辑路不全')
    for r in reports:
        require(r['case']==i and r['mode']==mode,'配对错误')
        if (length,batch)==TARGET:
            require(r['frames']==64 and 0<r['bytes']<=MAX_BYTES and len(r['counts'])>=2 and
                    r['counts']==reports[0]['counts'] and min(r['counts'])>0 and
                    r['different']==[0]*len(r['counts']) and r['first'] is None,'后段输出差异或覆盖不全')
        else:
            require('frames' not in r,'错误激活')
    return True
