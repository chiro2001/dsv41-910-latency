"""Project the replica indexer Q and quantize after exact BF16 rotary rounding."""
import os
from pathlib import Path
import torch, torch_npu as npu, qkv

class IxProject:
    def __init__(self):
        self.audit=os.environ['DSV41_FAST8']=='check'
        self.packed={}
        self.checks={}
        self.early=None

    def install(self):
        from vllm_ascend.worker.v2.model_runner import NPUModelRunner as R
        from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer
        torch.ops.load_library(str(Path(__file__).parent/'ixop/entry.so'))
        load=R.load_model
        @torch.inference_mode()
        def loaded(r,*a,**kw):
            result=load(r,*a,**kw)
            for layer in [v for v in r.model.modules() if isinstance(v,Layer)]:
                att=layer.self_attn
                if not att.role.is_index_source:continue
                mod=att.indexer
                lin=mod.wq_b
                assert getattr(lin,'bias',None) is None
                assert mod.n_heads==32 and mod.width==128 and mod.rope_width==64
                ws=lin.weight_scale.reshape(-1).contiguous()
                self.packed[id(mod)]=qkv.pack_query((lin.weight,ws),2)
            assert len(self.packed)==8
            if self.audit:
                for k in ("qi qs query quant scale weights key_norm key_rope key_quant key_scale "
                          "long_rope key_saved scale_saved long_saved published c2_wkv c2_gate c2_calls "
                          "head_raw head_calls norm512 norm_calls pool_value pool_state pool_inv "
                          "pool_calls weight_block weight_calls").split():
                    self.checks[k]=torch.zeros(1,dtype=torch.int32,device='npu')
            return result
        R.load_model=loaded
        old_apply=qkv.apply
        def apply(attn,ab,cos,sin,md,mode,keep_q):
            qr,qi,qs=old_apply(attn,ab,cos,sin,md,mode,keep_q)
            if keep_q and qr is not None:qr._ix6_quant=(qi,qs)
            if self.early is not None:
                mod,aux,main,joint=self.early
                assert mod is attn and keep_q and qr is not None and torch.npu.current_stream()==main
                self.early=None
                aux.wait_stream(main)
                with torch.npu.stream(aux):
                    qr._ix6_ready=self(attn.indexer,qr,cos,sin,joint=joint)
            return qr,qi,qs
        qkv.apply=apply

    def diff(self,name,v,w):
        assert v.shape==w.shape and v.dtype==w.dtype
        self.checks[name].add_((v.contiguous().view(torch.uint8)!=w.contiguous().view(torch.uint8)).sum().int())
    def __call__(self,mod,qr,c,s,*,joint):
        x,sx=qr._ix6_quant
        hx,hw=joint
        raw=hx.new_empty(6,32)
        head=hx.new_empty(6,32,dtype=torch.float16)
        u=head.new_empty(6,32,16)
        y,i,f=torch.ops.lx_ixq.query_rope(x,sx,*self.packed[id(mod)],c,s,qkv._lut,int(self.audit),None,u,hx,hw,raw,head)
        i._ix_head_pair=(raw,head)
        i._ix_pre=u
        if self.audit:
            ref=(head.view(6,32)*f.view(6,32))[:,:,None].expand(6,32,16)
            hit=torch.arange(6,dtype=torch.int32,device='npu')[:,None,None]==torch.arange(16,dtype=torch.int32,device='npu')[None,None,:]
            self.diff('weight_block',u,torch.where(hit,ref,torch.zeros_like(ref)))
            self.checks['weight_calls'].add_(1)
            xi,xf=npu.npu_dynamic_quant(qr)
            self.diff('qi',xi,qr._ix6_quant[0]);self.diff('qs',xf,qr._ix6_quant[1])
            ref=mod.project_query(qr)
            mod.apply_query_rope(ref,c,s)
            ii,ff=mod.quantize_query(ref)
            self.diff('query',ref,y);self.diff('quant',ii,i);self.diff('scale',ff,f)
        return i,i,f
