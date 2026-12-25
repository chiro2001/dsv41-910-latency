"""Shard the BF16 Engram WKV output columns over the two TP ranks.

Output layout remains [6,25600]. Full lookup, full value, unchanged rotated
gate. No partial-K accumulation and no weight changes during prefill.
"""
import os
import torch
import torch_npu


def install():
    from vllm.distributed import get_tp_group
    from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    old=NPUModelRunner.load_model
    verify=os.environ.get('LX_PROJ_CHECK','0')=='1'
    use_nz=os.environ.get('LX_PROJ_NZ','0')=='1'

    overlap=os.environ.get('LX_PROJ_OVERLAP','')
    selected=set(int(i) for i in overlap.split(',') if i)
    assert selected.issubset({1,14})
    pending={}
    if selected:
        from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model as Model
        from vllm_ascend.models.deepseek_v41.engram.embedding import AscendParallelEngramEmbedding as Table
        original=Model.forward
        stream=torch.npu.Stream(device=torch.npu.current_device())
        def ahead(self,input_ids,positions,intermediate_tensors,inputs_embeds=None,
                  engram_lookups=None,engram_mask=None,engram_pending=None,
                  engram_graph_events=False,lookback_token_ids=None,engram_mask_ready_event=None):
            if (torch.npu.is_current_stream_capturing() and positions.numel()==6 and
                not getattr(self,"use_sequence_parallel",False) and engram_lookups is not None and
                self.has_engram and all(i in engram_lookups for i in selected)):
                assert not pending
                stream.wait_stream(torch.npu.current_stream())
                if engram_pending:engram_pending=engram_pending.copy()
                with torch.npu.stream(stream):
                    for i in sorted(selected):
                        w=self.layers[i].engram.wkv
                        rows=engram_lookups[i]
                        assert rows.ndim==2 and rows.size(1)==6144 and rows.size(0)>=6
                        if engram_pending and i in engram_pending:
                            Table.wait_lookup(engram_pending.pop(i),external=engram_graph_events)
                        part=torch.nn.functional.linear(rows[:6],w._lx_piece)
                        event=torch.npu.Event()
                        event.record()
                        pending[id(w)]=(part,event)
                print('LX_PROJ ahead',sorted(selected),'external',engram_graph_events,flush=True)
            result=original(self,input_ids,positions,intermediate_tensors,inputs_embeds,engram_lookups,
                            engram_mask,engram_pending,engram_graph_events,lookback_token_ids,engram_mask_ready_event)
            assert not pending
            return result
        Model.forward=ahead

    def specialize(layer,tp):
        w=layer.wkv
        oldf=w.forward
        weight=w.weight
        assert weight.dtype==torch.bfloat16 and w.bias is None
        nd=weight if torch_npu.get_npu_format(weight)==2 else torch_npu.npu_format_cast(weight,2)
        if nd.shape==(6144,25600):nd=nd.T
        assert nd.shape==(25600,6144),nd.shape
        piece=nd.chunk(2,dim=0)[tp.rank_in_group].contiguous()
        if use_nz:piece=torch_npu.npu_format_cast(piece,29)
        w._lx_piece=piece
        checked=False
        def forward(rows,*a,**kw):
            nonlocal checked
            if not (isinstance(rows,torch.Tensor) and rows.shape==(6,6144) and
                    rows.dtype==torch.bfloat16 and not a and not kw):
                return oldf(rows,*a,**kw)
            if id(w) in pending:
                partial,event=pending.pop(id(w))
                torch.npu.current_stream().wait_event(event)
            else:
                partial=torch.nn.functional.linear(rows,piece)
            y=tp.all_gather(partial,dim=-1)
            if not checked:
                print('LX_PROJ shard',list(weight.shape),tp.rank_in_group,'nz',use_nz,flush=True)
                if verify and not torch.npu.is_current_stream_capturing():
                    ref=oldf(rows,*a,**kw)
                    print('LX_PROJ equal',torch.equal(y,ref),'mismatched',int((y!=ref).sum()),flush=True)
                    if not torch.equal(y,ref):raise ValueError('Engram WKV output mismatch')
                checked=True
            return y
        w.forward=forward

    @torch.inference_mode()
    def load(worker,*args,**kwargs):
        y=old(worker,*args,**kwargs)
        tp=get_tp_group()
        assert tp.world_size==2
        items=[m for m in worker.model.modules() if isinstance(m,AscendEngram)]
        assert len(items)==2,len(items)
        for m in items:specialize(m,tp)
        return y
    NPUModelRunner.load_model=load
