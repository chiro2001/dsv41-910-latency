"""常驻混排图。首次同形状校验时捕获，仅当逐批核验通过才允许重用。"""
from . import stage, full as whole
from functools import wraps

TARGET=(131072,2)
COUNT=64


def build():
    import torch
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
    obj=whole.Tail(torch,get_forward_context,get_tp_group().cpu_group)
    return Session(obj,AscendDecoderReplayLayers)


class Session:
    def __init__(self,core,cls):
        self.core,self.cls=core,cls
        self.checked=False
        self.live=False

    def arm(self,mode):
        stage.require(not self.live and (mode=='check' or self.checked),'未经核验的图')
        self.live=True
        self.start=not self.checked
        self.frames=0
        if self.start:
            self.core.install(self.cls)
        else:
            # 这里不分配事件，不做数值副本，也没有额外集合操作。
            core=self.core
            original=self.cls.__call__
            @wraps(original)
            def call(replay,*a,**kw):
                if replay.skip_decoder or replay.rows is None or replay.rows.numel()!=7 or a[2].shape[0]!=2048:
                    return original(replay,*a,**kw)
                fn=replay.run_layers
                @wraps(fn)
                def run(*args,**kwargs):
                    ctx=core.context()
                    stage.require(not kwargs and self.frames<COUNT and
                                  whole.track(ctx,replay,fn)==core.identity,'图输入环境变化')
                    core.inputs.update(ctx,args,fixed=True)
                    main=core.t.npu.current_stream()
                    core.stream.wait_stream(main)
                    with core.t.npu.stream(core.stream):
                        core.graph.replay()
                    main.wait_stream(core.stream)
                    ctx.moe_layer_index=core.cursor
                    self.frames+=1
                    return core.outputs
                replay.run_layers=run
                try:
                    return original(replay,*a,**kw)
                finally:
                    replay.run_layers=fn
            self.cls.__call__=call
            def remove():
                stage.require(self.cls.__call__ is call,'图钩子退出顺序')
                self.cls.__call__=original
            self.remove=remove

    def close(self):
        stage.require(self.live,'图未启用')
        self.live=False
        if self.start:
            status=self.core.close()
            check_capture(status)
            self.checked=True
            self.core.events.clear()
            return dict(capture=1,plays=status['plays'],warm=status['warm'],staged=self.core.inputs.slots.frames)
        self.remove()
        stage.require(self.frames==COUNT,'图覆盖不全')
        return dict(capture=0,plays=self.frames,warm=0,staged=self.frames)


def check_capture(r):
    stage.require(r['error'] is None and (r['frames'],r['warm'],r['captures'],r['plays'])==
                  (COUNT,whole.WARM,1,COUNT-whole.WARM),'捕获未完成')


def arm(worker,i,mode,length,batch):
    stage.require(mode in ('control','check','on') and (length,batch) in ((8192,1),TARGET)
                  and getattr(worker,'_online_tail',None) is None,'常驻图状态错误')
    active=(length,batch)==TARGET and mode!='control'
    if active:
        if not hasattr(worker,'_online_session'):
            stage.require(mode=='check','先核验后开启')
            worker._online_session=build()
        worker._online_session.arm(mode)
    worker._online_tail=(i,mode,length,batch,active)


def seal(worker,i):
    case,mode,length,batch,active=worker._online_tail
    stage.require(case==i,'收尾批次')
    row=dict(rank=int(worker.rank),case=case,mode=mode,length=length,batch=batch)
    if active:row.update(worker._online_session.close())
    worker._online_tail=None
    return row


def validate(reports,i,mode,length,batch):
    stage.require(sorted(x['rank']for x in reports)==list(range(8)) and
                  len({tuple(sorted((k,v)for k,v in x.items()if k!='rank'))for x in reports})==1,
                  '图切换或覆盖不一致')
    for r in reports:
        stage.require(tuple(r[k]for k in ('case','mode','length','batch'))==(i,mode,length,batch),'图批次错配')
        if mode=='control' or (length,batch)!=TARGET:
            stage.require(len(r)==5,'控制组启用了图')
        else:
            stage.require(r['capture'] in (0,1) and (not r['capture'] or mode=='check') and
                          r['warm']==r['capture']*whole.WARM and
                          r['plays']+r['warm']==r['staged']==COUNT,'图实际重放次数')
    return True
