"""限定七行混排，保留原生全批 KV 写、行收集和输出散回。捕获完整第 20 至 39 层。"""
from . import stage, ledger
from functools import wraps
from traceback import extract_tb

WARM=2
N=64


def fence(t,group,i,ready):
    # 专用于首次检查。在开始任何本帧图内通信之前核对八路状态。
    d=t.distributed
    stage.require(d.get_world_size(group)==8,'非八路通信组')
    status=t.tensor([i,-i,int(ready)],dtype=t.int32,device='cpu')
    d.all_reduce(status,op=d.ReduceOp.MIN,group=group)
    lo,minus,ok=status.tolist()
    stage.require(lo==i==-minus,'混排帧号变化')
    return bool(ok)


def track(ctx,replay,runner):
    stage.require(not replay.sequence_parallel and replay.num_padded_rows is None and
                  replay.num_actual_rows==7 and replay.write_batch_kv is not None,'回放形状变化')
    stage.require(replay.context_factory.__self__.metadata_ready is None,'元数据未就绪')
    layer=runner.__self__.layers[20].self_attn
    impl=layer.v41_impl
    swa=ctx.attn_metadata[impl.swa_prefix]
    stage.require((swa.num_decodes,swa.num_prefills,swa.num_decode_tokens,swa.num_prefill_tokens)==(1,1,6,1)
                  and tuple(swa.query_start_loc_cpu.numpy())==(0,6,7),'压缩查询变化')
    return (id(runner.__self__),id(ctx.additional_kwargs['moe_comm_method']),
            tuple(stage.key(x) for x in replay.row_buffers),
            tuple(stage.key(getattr(layer.shared_state,n)) for n in
                  ('topk_indices','topk_lengths','candidates','candidate_lengths')))


class Tail:
    def __init__(self,t,context,group):
        self.t,self.context,self.group=t,context,group
        self.stream=t.npu.Stream()
        self.graph=self.inputs=self.identity=self.error=None
        self.frames=self.captured=self.played=self.warm=0
        self.cursor=None
        self.events=[]

    def forward(self,replay,runner,*args,**kwargs):
        t=self.t
        self.frames+=1
        i=self.frames
        ctx=self.context()
        if self.error is None:
            try:
                stage.require(not kwargs and i<=N and not t.npu.is_current_stream_capturing(),'重入或帧数')
                identity=track(ctx,replay,runner)
                if self.inputs is None:
                    self.inputs=stage.Inputs(runner.__self__,stage.MOVING)
                    self.identity=identity
                stage.require(identity==self.identity,'通信或共享缓冲变化')
                states,md=self.inputs.update(ctx,args,fixed=True)
            except Exception as e:
                trace=extract_tb(e.__traceback__)
                self.error=[i,type(e).__name__,trace[-1].name,trace[-1].lineno,
                            str(e)[:96] if trace[-1].name=='require' else '']
        if not fence(t,self.group,i,self.error is None):
            if self.error is None:self.error=[i,'peer']
            return runner(*args,**kwargs)
        saved=ctx.attn_metadata
        main=t.npu.current_stream()
        ctx.attn_metadata=md
        try:
            self.stream.wait_stream(main)
            with t.npu.stream(self.stream):
                result=self.execute(ctx,runner,states)
            main.wait_stream(self.stream)
            return result
        finally:
            ctx.attn_metadata=saved

    def execute(self,ctx,runner,states):
        t=self.t
        if self.frames<=WARM:
            result=runner(*states)
            self.warm+=1
            if self.frames==1:self.cursor=ctx.moe_layer_index
            stage.require(self.cursor==ctx.moe_layer_index,'尾部 MoE 游标不稳定')
            return result
        if self.graph is None:
            self.stream.synchronize()
            self.graph=t.npu.NPUGraph()
            with t.npu.graph(self.graph,stream=self.stream):
                self.outputs=runner(*states)
            self.captured+=1
            stage.require(self.cursor==ctx.moe_layer_index,'捕获期间 MoE 次序变化')
        a,b=t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True)
        a.record()
        self.graph.replay()
        b.record()
        self.events.append((a,b))
        self.played+=1
        # 此游标归尾部独立 forward context 所有。图重放不再运行 Python。
        ctx.moe_layer_index=self.cursor
        return self.outputs

    def install(self,cls):
        original=cls.__call__
        @wraps(original)
        def call(replay,*args,**kw):
            if replay.skip_decoder or replay.rows is None or replay.rows.numel()!=7 or args[2].shape[0]!=2048:
                return original(replay,*args,**kw)
            fn=replay.run_layers
            @wraps(fn)
            def run(*a,**kwargs):
                return self.forward(replay,fn,*a,**kwargs)
            replay.run_layers=run
            try:
                return original(replay,*args,**kw)
            finally:
                replay.run_layers=fn
        cls.__call__=call
        def restore():
            stage.require(cls.__call__ is call,'图检查入口被修改')
            cls.__call__=original
        self.restore=restore

    def close(self):
        self.restore()
        self.t.npu.synchronize()
        s=self.inputs.slots if self.inputs else None
        return dict(frames=self.frames,warm=self.warm,captures=self.captured,plays=self.played,
                    copies=s.copied if s else 0,bytes=s.bytes if s else 0,error=self.error,
                    replay_us=[round(a.elapsed_time(b)*1000,3) for a,b in self.events])


def arm(worker,i,mode,length,batch):
    ledger.arm(worker,i,mode,length,batch)
    worker._full_tail=None
    if mode=='check' and (length,batch)==stage.TARGET:
        import torch
        from vllm.distributed import get_tp_group
        from vllm.forward_context import get_forward_context
        from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
        tail=Tail(torch,get_forward_context,get_tp_group().cpu_group)
        tail.install(AscendDecoderReplayLayers)
        worker._full_tail=tail


def seal(worker,i):
    result=worker._full_tail.close() if worker._full_tail else {}
    output=ledger.seal(worker,i)
    worker._full_tail=None
    return dict(rank=int(worker.rank),graph=result,ledger=output)


def validate(reports,i,mode,length,batch):
    ledger.validate([r['ledger'] for r in reports],i,mode,length,batch)
    for r in reports:
        stage.require(r['rank']==r['ledger']['rank'],'设备错位')
        g=r['graph']
        if mode=='check' and (length,batch)==stage.TARGET:
            stage.require(g['error'] is None and (g['frames'],g['warm'],g['captures'],g['plays'])==
                          (N,WARM,1,N-WARM) and len(g['replay_us'])==N-WARM and
                          all(0<x<1e7 for x in g['replay_us']),'整段捕获不完整')
        else:
            stage.require(not g,'意外图执行')
    return True
