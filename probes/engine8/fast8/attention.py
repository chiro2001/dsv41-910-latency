"""Delay only the 30 reuse layers until attention operands are known."""
import os,torch
from pathlib import Path
from collections import Counter
def install():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl as Impl
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
    import boundary910 as b,trace910,qkv910,qkv
    from vllm.config import get_current_vllm_config
    cfg=get_current_vllm_config()
    assert __debug__ and cfg.load_config.load_format=='dummy' and cfg.scheduler_config.max_num_seqs==1
    assert os.getenv('LX_REUSE')=='1' and os.getenv('LX_EP_OVERLAP')=='1'
    torch.ops.load_library(str(Path(__file__).resolve().parent/'join/entry.so'))
    audit=os.getenv('DSV41_FAST8')=='check'
    names='residual y post comb pre q kv attention'.split()
    diffs={k:torch.zeros((),device='npu',dtype=torch.int32) for k in names+['calls','auxiliary']} if audit else {}
    def diff(key,x,y):
        assert x.shape==y.shape and x.dtype==y.dtype,(key,x.shape,y.shape,x.dtype,y.dtype)
        diffs[key].add_((x.contiguous().view(torch.uint8)!=y.contiguous().view(torch.uint8)).int().sum(dtype=torch.int32))
    bound,load,project,fetch=b._boundary,Runner.load_model,Impl._multistream_qkv,trace910.fetch
    group,window=torch.ops.lxr_paged.group,torch.ops.lxr_paged.window
    tiles={};targets={};stats=Counter();pending=[];state=[]
    aux={}
    mean=torch.Tensor.mean
    def auxiliary(x,*args,**kw):
        if not state or x is not (state[0][7] if audit else state[0][6])[0]:
            return mean(x,*args,**kw)
        assert (args,kw) in [((),{'dim':1}),((1,),{})]
        _,j,_,_,_,outs,z,ref,_=state[0]
        assert outs[5] is outs[1]
        outs[5]=torch.empty_like(z[1])
        aux[j]=aux.get(j,0)+1
        if audit:return mean(x,*args,**kw)
        return outs[5]
    torch.Tensor.mean=auxiliary
    def loaded(self,*args,**kw):
        v=load(self,*args,**kw)
        blocks=[l for l in self.model.modules() if isinstance(l,Layer)]
        assert len(blocks)==40
        for j in sorted(set(range(2,40))-{2,8,14,20,24,28,32,36}):
            assert blocks[j]._lx_boundary_qa[1]==6
            targets[id(blocks[j])]=j
            w=blocks[j].hc_attn_fn
            assert w.shape==(24,20480) and w.dtype==torch.float32
            tiles[id(blocks[j])]=w.view(24,20,128,8).permute(1,2,0,3).contiguous().view_as(w)
        return v
    def boundary(layer,x,r,mixes,op):
        if op!='qa' or id(layer) not in targets or x.shape!=(6,5120) or not torch.npu.is_current_stream_capturing():
            return bound(layer,x,r,mixes,op)
        assert not state and not pending
        attn,n,packed,ws=layer._lx_boundary_qa
        ins=[x,r,mixes.pre,mixes.post,mixes.comb,*b._args(layer,op)]
        ins[5]=tiles[id(layer)]
        assert all(t.is_contiguous() for t in ins)
        def empty(shape,ty):return torch.empty(shape,dtype=ty,device=x.device)
        bf=torch.empty_like(r);y=torch.empty_like(x)
        f=empty((192+n*(20480+20*32+2560),),torch.float32)
        z=(bf,y,f[:24].view(6,4),f[32:128].view(6,4,4),f[128:152].view(6,4))
        outs=[bf,y,f,empty((6,5120),torch.int8),empty((6,1792),torch.int32),y,
              empty((6,1280),torch.bfloat16),empty((6,1280),torch.int8),empty((6,),torch.float32),
              empty((6,4096),torch.int32),empty((6,4096),torch.bfloat16)]
        ref=bound(layer,x,r,mixes,op) if audit else None
        state.append((attn,targets[id(layer)],ins,packed,ws,outs,z,ref,torch.npu.current_stream().npu_stream))
        if audit:return ref
        # Record coverage when the consumer actually executes.
        return z
    def qkv_call(self,attn,hidden_states,cos,sin,swa_metadata,*,start_swa_cache_write=None):
        if not state:return project(self,attn,hidden_states,cos,sin,swa_metadata,start_swa_cache_write=start_swa_cache_write)
        obj,j,ins,packed,ws,outs,z,ref,stream=state.pop()
        assert obj is attn and j==self.role.layer_idx and not self.role.is_index_source and not self.role.is_kv_source
        assert hidden_states.data_ptr()==(ref if audit else z)[1].data_ptr()
        assert start_swa_cache_write is None and swa_metadata.global_metadata is None
        assert not pending and torch.npu.current_stream().npu_stream==stream
        assert attn.nope_head_dim==448 and attn.q_norm.variance_epsilon==attn.kv_norm.variance_epsilon==1.e-20
        qbmode,(qw,wb)=attn._lx_query
        assert qbmode in (6,7,9)
        cache=attn.dsa_attn.swa_cache_layer.kv_cache
        xy=swa_metadata.slot_mapping
        if audit:
            q,qr,_=project(self,attn,hidden_states,cos,sin,swa_metadata)
        else:
            q=outs[-1].view(6,8,512);qr=outs[6]
            q._lx_query_rope=(attn,cos,sin)
        args=[ins,packed,ws,attn.q_norm.weight,qw,attn.kv_norm.weight,cos,sin,qkv._lut,cache,xy,wb,outs,2 if outs[5] is outs[1] else 3,4]
        pending.append((stream,j,q,args,ref,z,attn))
        return q,qr,None
    def call(a,sp,prev):
        stream,j,q,u,ref,z,attn=pending.pop()
        assert torch.npu.current_stream().npu_stream==stream
        v,kv,sink,seq,tab,cmp,ct,r,ids,lens,cos,sin,lut=a
        assert v.data_ptr()==q.data_ptr() and kv.data_ptr()==u[9].data_ptr()
        assert r in (1,2) and sp==(ids is not None)==(prev is not None)
        info=[kv,sink,seq,tab,prev if sp else cmp,ct,lens if sp else seq,cos,sin,lut]
        if audit:
            gold=group(*a,previous=prev)[0] if sp else window(*a)
            xy=u[10][:6].long()
            p=xy[:,0].clamp(0,kv.shape[0]-1)
            s=xy[:,1].clamp(0,127)
            # Advanced indexing on the strided KV view may materialize all
            # pages. Gather only the six live rows via flat storage offsets.
            assert kv.shape[1:]==(128,1,512) and kv.stride(1)==512 and kv.stride(3)==1
            pitch=kv.stride(0)
            span=(kv.size(0)-1)*pitch+128*512
            flat=kv.as_strided((span,),(1,))
            pos=(p*pitch+s*512)[:,None]+torch.arange(512,device=kv.device)
            pos=pos.flatten()
            stored=torch.index_select(flat,0,pos)
        out=torch.ops.lx147.run(*u,info,r,sp)
        if audit:
            for label,src,dst in zip(names[:5],ref,z,strict=True):diff(label,src,dst)
            if u[13]==3:
                diff('auxiliary',mean(ref[0],dim=1),u[12][5])
            diff('q',q,u[12][-1].view_as(q))
            diff('kv',stored,torch.index_select(flat,0,pos))
            diff('attention',gold,out)
            diffs['calls'].add_(1)
        if not audit:b._seen["qa"].add(id(attn))
        stats[j]+=1
        return out
    def g(*a,previous=None):
        if not pending:return group(*a,previous=previous)
        return call(a,True,previous),None
    def w(*a,**kw):
        if not pending:return window(*a,**kw)
        assert not kw
        return call(a,False,None)
    def collect(*a,**kw):
        out=fetch(*a,**kw)
        assert not pending and not state and len(stats)==30 and set(stats.values())=={3},stats
        vals={k:int(v.item()) for k,v in diffs.items()}
        print('JOIN_TRACE',len(stats),vals,'AUX',aux,flush=True)
        assert aux and set(aux.values())=={3} and vals.get('auxiliary',0)==0
        assert not audit or vals['calls']>0 and all(vals[k]==0 for k in names),vals
        out['hooks']['join8']=dict(layers=len(stats),auxiliary=len(aux),audit=vals)
        return out
    Runner.load_model=loaded
    b._boundary=boundary
    Impl._multistream_qkv=qkv_call
    torch.ops.lxr_paged.group=g
    torch.ops.lxr_paged.window=w
    trace910.fetch=collect
