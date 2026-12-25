"""Weight tying for larger dummy expert sets while preserving dispatch geometry.

Identical dummy tensors of successive layers are assigned to alternating banks.
No expert is removed or aliased with another within a layer. Original gate,
shared branch, KV, attention and mHC are not tied. Only for immutable dummy
ModelSlim W4A8, never a checkpoint load. Router and input-dependent access
patterns are left intact.
"""
import os
from collections import defaultdict
import torch


def install():
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.model_loader import dummy_loader
    from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod as Q
    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod as W4
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    cfg=get_current_vllm_config()
    if str(cfg.load_config.load_format).lower()!='dummy':raise ValueError('tied banks are for dummy load only')
    if cfg.parallel_config.enable_eplb:raise ValueError('immutable assignments required')
    banks=int(os.getenv('LX_BANKS','2'))
    assert banks in (1,2,3,4)
    pool=defaultdict(list)
    n=defaultdict(int)
    refs={}
    initialized=set()
    processed=set()
    create=Q.create_weights
    finish=Q.process_weights_after_loading
    init=dummy_loader.initialize_single_dummy_weight
    load=NPUModelRunner.load_model

    def make(self,layer,num_experts,hidden_size,intermediate_size_per_partition,params_dtype,**attrs):
        scheme=self.quant_method
        key=(num_experts,hidden_size,intermediate_size_per_partition)
        if not isinstance(scheme,W4):
            return create(self,layer,*key,params_dtype,**attrs)
        assert not scheme.use_expert_weight_list
        group=pool[key]
        idx=n[key]%banks
        n[key]+=1
        if idx>=len(group):
            prior=set(layer._parameters)
            create(self,layer,*key,params_dtype,**attrs)
            weights={k:v for k,v in layer._parameters.items() if k not in prior}
            assert all(k in weights for k in ('w13_weight','w2_weight','w13_scale_bias','w2_scale_bias'))
            for name,p in weights.items():refs[id(p)]=p
            group.append(weights)
            print('LX_BANK created',key,idx,round(sum(p.numel()*p.element_size() for p in weights.values())/2**30,3),'GiB',flush=True)
        else:
            for name,p in group[idx].items():layer.register_parameter(name,p)
    def fill(param,*a,**kw):
        ident=id(param)
        if ident in refs:
            if ident in initialized:return
            initialized.add(ident)
        return init(param,*a,**kw)
    def post(self,layer):
        ident=id(getattr(layer,'w13_weight',None))
        if ident in refs:
            if ident in processed:return
            processed.add(ident)
        return finish(self,layer)
    def loaded(self,*a,**kw):
        ret=load(self,*a,**kw)
        print('LX_BANK layout',dict(n),'groups',len(processed),'tensors',len(initialized),flush=True)
        for key,group in pool.items():
            for weights in group:
                w=weights['w13_weight']
                assert w.dtype==torch.int32 and w.size(0)==key[0]
                assert weights['w2_weight'].dtype==torch.int32
        return ret
    Q.create_weights=make
    Q.process_weights_after_loading=post
    dummy_loader.initialize_single_dummy_weight=fill
    NPUModelRunner.load_model=loaded
