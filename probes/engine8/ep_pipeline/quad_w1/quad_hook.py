"""仅用于 dummy T6，保持本地完整原权重以支持回退与逐位核对。"""
import ctypes as c
from collections import Counter
from pathlib import Path
import os

def install():
    import torch, torch.distributed as dist
    import ep8910,trace910
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group
    cfg=get_current_vllm_config()
    group=get_tp_group().device_group
    rank=dist.get_rank(group)
    side=rank&3
    assert __debug__ and cfg.load_config.load_format=='dummy' and cfg.scheduler_config.max_num_seqs==1
    assert cfg.parallel_config.enable_expert_parallel and cfg.parallel_config.tensor_parallel_size==dist.get_world_size(group)==8
    assert rank==dist.get_rank()==torch.npu.current_device() and torch.npu.get_device_name(rank)=='Ascend910_9382'
    incoming,outgoing,acl=trace910._pair109
    torch.ops.load_library(str(Path(__file__).resolve().with_name('entry.so')))
    audit=os.environ['DSV41_FAST8']=='check'
    prefetch=0
    seen,layers=Counter(),{}
    validate0,fetch0=ep8910.validate,trace910.fetch
    up0=torch.ops.lxr_us17.up
    state=torch.zeros((40,36,32),dtype=torch.int32,device='npu')
    checks=torch.zeros(6,dtype=torch.int32,device='npu')

    def copy(dst,src,size):
        acl('aclrtMemcpy',c.c_void_p(dst),c.c_size_t(size),c.c_void_p(src),c.c_size_t(size),3)

    @torch.inference_mode()
    def validate(method,layer):
        result=validate0(method,layer)
        if id(layer) not in ep8910._validated or ep8910._validated[id(layer)][0]!=48:return result
        w=layer.w13_weight
        key=w.data_ptr()
        assert key not in layers and ep8910._layout(layer,48) and layer.moe_config.ep_rank==rank
        j=len(layers)
        assert j<40
        q=576*5120//2
        assert w.numel()*w.element_size()==48*8*q
        helper=torch.empty((144,2*q),dtype=torch.int8,device='npu')
        part=torch.empty((4,2*q),dtype=torch.int8,device='npu')
        all_parts=torch.empty((32,2*q),dtype=torch.int8,device='npu')
        torch.npu.synchronize()
        for gap in range(1,4):
            target=side^gap
            for i in range(0,48,4):
                for k in range(4):
                    for half in range(2):
                        copy(part.data_ptr()+(k*2+half)*q,key+((i+k)*8+half*4+target)*q,q)
                dist.all_gather_into_tensor(all_parts,part,group=group)
                torch.npu.synchronize()
                copy(helper.data_ptr()+((gap-1)*48+i)*2*q,all_parts.data_ptr()+(rank^gap)*8*q,8*q)
        def compact(t):
            assert t.is_contiguous() and t.shape==(48,4608)
            x=t.view(48,2,4,576)
            chunks=[x[:,:,side,:].contiguous().view(48,1152)]
            for gap in range(1,4):
                send=x[:,:,side^gap,:].contiguous().view(48,1152)
                out=torch.empty((8*48,1152),dtype=t.dtype,device='npu')
                dist.all_gather_into_tensor(out,send,group=group)
                chunks.append(out.view(8,48,1152)[rank^gap])
            return torch.cat(chunks,dim=0).contiguous()
        sc,bias=layer.w13_weight_scale,layer.w13_scale_bias
        layers[key]=(j,helper,compact(sc),compact(bias),sc.data_ptr(),bias.data_ptr())
        if not rank and j in (0,39):print('PAIR109_LAYER_READY',j,flush=True)
        return result

    def up(q,s,ids,w,sc,bias,*args):
        key=w.data_ptr()
        if key not in layers:
            assert not torch.npu.is_current_stream_capturing()
            return up0(q,s,ids,w,sc,bias,*args)
        assert torch.npu.is_current_stream_capturing() and args==(48*rank,128,6,8,24,0)
        j,helper,ws,wb,p1,p2=layers[key]
        assert (p1,p2)==(sc.data_ptr(),bias.data_ptr())
        seen[j]+=1
        assert ids.storage_offset()==0 and ids.untyped_storage().nbytes()>=136*4
        payload=ids.as_strided((136,),(1,))
        y=torch.ops.lxr_pair109.apply([q,s,payload,w,helper,ws,wb,state],j,incoming,outgoing,rank,prefetch)
        if audit:
            ref=up0(q,s,ids,w,sc,bias,*args)
            mask=ref[3]>=0
            checks[0].add_(1)
            checks[1].add_(((y[0]!=ref[0])&mask[:,None]).any().int())
            checks[2].add_(((y[1].view(torch.int32)!=ref[1].view(torch.int32))&mask).any().int())
            checks[3].add_((y[2]!=ref[2]).any().int())
            checks[4].add_((y[3]!=ref[3]).any().int())
            checks[5].add_((((ids[:36]//48)//4)==rank//4).sum().int())
        return tuple(y)

    def fetch(*a,**kw):
        ret=fetch0(*a,**kw)
        assert len(seen)==len(layers)==40 and set(seen.values())=={3}
        status=state.cpu()
        assert not status[:,:,1:].any() and (status[:,:,0]>=0).all()
        hits=int(status[:,:,0].sum())
        values=checks.cpu().tolist()
        assert hits>0 and not any(values[1:5]) and (values[0]>0)==audit
        assert values[5]==(hits if audit else 0),(values,hits)
        ret['hooks']['pair109']=dict(width=4,gate_pair=True,capture=sum(seen.values()),hits=hits,calls=values[0],errors=values[1:5],prefetch=prefetch)
        return ret
    ep8910.validate=validate
    torch.ops.lxr_us17.up=up
    trace910.fetch=fetch
