"""Randomized PA_BBND comparisons with vLLM's native BF16 SWA, on device."""
from statistics import median
import json
import random
import torch


class AttentionMismatch(RuntimeError):
    """A finite BF16 disagreement, distinct from invalid input or a device fault."""
    def __init__(self, t, ratio, sparse, rotate, end, layer, where, delta):
        self.detail=dict(layer=layer, end=end, sparse=sparse, rotate=rotate,
                         count=len(where), first=where[0].tolist(), max_abs=delta)
        super().__init__(('Attention mismatch',t,ratio,sparse,rotate,end,len(where),
                          where[:2].tolist(),delta))


def inverse_lut(device):
    idx=torch.arange(64,dtype=torch.int32)
    sign=(1-2*(idx%2)).float()
    return torch.cat([4*(idx^1),sign.view(torch.int32)]).to(device)


def case(t,device,stream,cap=8192,ratio=0,sinks=None,sparse=False,rotate=False,reuse=False):
    if reuse and not sparse:raise ValueError('Reuse requires a sparse Top-K selection')
    seed=15036+t+10*ratio
    if sparse:
        if t!=6 or ratio not in (1,2) or cap%128 or not 1152<=cap<=16384:
            raise ValueError('Expected at least 9 sparse pages for T6')
        seed+=1000
    rng=random.Random(seed)
    gen=torch.Generator(device=device).manual_seed(seed)
    def alloc(*s,dtype=torch.bfloat16):
        return torch.empty(s,device=device,dtype=dtype)
    pages=cap//128
    # Some real layers share physical pages with state buffers.
    rows=73856 if ratio else 65536
    storage=alloc(pages+5,rows)
    cache=storage[:,:65536].view(pages+5,128,1,512)
    table=alloc(1,pages,dtype=torch.int32)
    ctab=alloc(1,pages,dtype=torch.int32) if ratio else None
    cmp=None
    if ratio:
        physical=73856 if ratio==1 else 65536
        cmp=alloc(pages+5,physical)[:,:65536//ratio].view(pages+5,128//ratio,1,512)
    ids=alloc(t,1,512,dtype=torch.int32) if ratio else None
    selected=alloc(t,1,dtype=torch.int32) if sparse else None
    lens_c=alloc(1,dtype=torch.int32) if ratio else None
    residual=alloc(1,dtype=torch.int32) if ratio==2 else None
    q=alloc(t,8,512)
    seq=alloc(1,dtype=torch.int32)
    sink=alloc(8,dtype=torch.float32)
    draft=t==5
    qloc=torch.tensor([0,t],device=device,dtype=torch.int32)
    slots=alloc(t,1,256,dtype=torch.int32) if draft else None
    lens=alloc(t,1,dtype=torch.int32) if draft else None
    opts=dict(cu_seqlens_q=qloc,seqused_ori_kv=seq,ori_topk_length=lens,
              ori_mask_mode=0 if draft else 4,ori_win_left=127,ori_win_right=0,
              layout_q="TND",layout_kv="PA_BBND",cmp_ratio=ratio,cmp_mask_mode=3 if ratio else 0,
              seqused_cmp_kv=lens_c,cmp_residual_kv=residual)
    op=torch.ops._C_ascend.npu_sparse_flash_mla_metadata
    # Bypass the model's metadata table when building independent references.
    metadata=getattr(op,'__wrapped__',op)
    def prepare(end, *, full=False):
        tbl=rng.sample(range(1,pages+5),pages)
        table.copy_(torch.tensor([tbl],dtype=torch.int32))
        seq.fill_(end)
        if ratio:
            ctab.copy_(torch.tensor([rng.sample(range(1,pages+5),pages)],dtype=torch.int32))
            lens_c.fill_(end//ratio)
            if ratio==2:residual.fill_(end%2)
            ix=torch.arange(512,dtype=torch.int32)
            lengths=torch.arange(end-t+1,end+1,dtype=torch.int32)//ratio
            if sparse:
                # Reproduce the sorted prefix and -1 tail written by the indexer.
                choices=[]
                for n in lengths.tolist():
                    budget=512 if full or end%3 else rng.choice([0,1,31,33,99,120,256,315,320,321,383,478,511])
                    choices.append(sorted(rng.sample(range(n),min(budget,n))))
                selected.copy_(torch.tensor([[len(v)] for v in choices],dtype=torch.int32))
                ids.copy_(torch.tensor([v+[-1]*(512-len(v)) for v in choices],dtype=torch.int32)[:,None])
            else:
                ids.copy_(torch.where(ix<lengths[:,None,None],ix,-1))
        if draft:
            first=max(0,end-133)
            valid=end-first
            slots.fill_(-1)
            slots[:,:,:valid].copy_(torch.arange(first,end,device=device,dtype=torch.int32))
            lens.fill_(valid)
        return metadata(
            8,1,512,batch_size=1,max_seqlen_q=t,max_seqlen_ori_kv=cap,
            max_seqlen_cmp_kv=cap//ratio if ratio else 0,ori_topk=256 if draft else 0,cmp_topk=512 if ratio else 0,
            has_ori_kv=True,has_cmp_kv=bool(ratio),**opts)
    if rotate:
        rotgen=torch.Generator(device=device).manual_seed(seed+123)
        angles=alloc(t,1,1,128,dtype=torch.float32)
        cos,sin=angles.split(64,dim=-1)
        lut=inverse_lut(device)
    meta=prepare(133)
    if reuse:
        # Alternate independent SWA pages, queries and head sinks. The long
        # keys, page table and live selection are shared just as in the model.
        other=alloc(pages+5,rows)[:,:65536].view_as(cache)
        q2,sink2=torch.empty_like(q),torch.empty_like(sink)
    def run(key,group=None,peer=False):
        query,window,bias=(q2,other,sink2) if peer else (q,cache,sink)
        if key:
            keys=(ids[:,0],selected) if sparse else (None,None)
            trig=(cos,sin,lut) if rotate else ()
            if reuse:
                if group is None:
                    group=[]
                    run(1,group,True)
                prior=group[0] if group else None
                y,tile=torch.ops.lxr_paged.group(query,window,bias,seq,table,cmp,ctab,ratio,
                                                 *keys,*trig,previous=prior)
                if prior is None:
                    if tile is None:raise RuntimeError('Missing selected keys')
                    group.append(tile)
                elif tile is not None:
                    raise RuntimeError('Unexpected extra sparse gather')
                return y
            return torch.ops.lxr_paged.window(q,cache,sink,seq,table,cmp,ctab,ratio,*keys,*trig)
        result=torch.ops._C_ascend.npu_sparse_flash_mla(
            query,ori_kv=window,sinks=bias,ori_block_table=table,ori_sparse_indices=slots,
            cmp_kv=cmp,cmp_block_table=ctab,cmp_sparse_indices=ids,
            metadata=meta,softmax_scale=512**-0.5,topk_value_mode=1,return_softmax_lse=False,**opts)[0]
        if rotate:
            torch.ops._C_ascend.inplace_partial_rotary_mul(result.unsqueeze(1),cos,sin,'interleave',[448,512],negate_sin=True)
        return result
    def reset(j):
        if rotate:
            phase=torch.empty((t,1,1,32),dtype=torch.float32,device=device).normal_(std=8.,generator=rotgen)
            phase=phase.repeat_interleave(2,dim=-1)
            cos.copy_(phase.cos())
            sin.copy_(phase.sin())
        if j%8==0:
            cache.normal_(generator=gen)
            if reuse:other.normal_(generator=gen)
            if cmp is not None:cmp.normal_(generator=gen)
        q.normal_(std=(1.,.2,3.,7.)[j%4],generator=gen)
        sink.uniform_(-6.,6.,generator=gen)
        if reuse:
            q2.normal_(generator=gen)
            sink2.uniform_(-6.,6.,generator=gen)
    checked=0
    def validate(a,b,end,layer=None):
        nonlocal checked
        y,z=a.cpu(),b.cpu()
        if not (y.shape==z.shape==(t,8,512) and y.dtype==z.dtype==torch.bfloat16):
            raise RuntimeError(('Attention output shape or type mismatch',t,ratio))
        if not (torch.isfinite(y).all() and torch.isfinite(z).all()):
            raise RuntimeError(('Non-finite attention output',t,ratio,sparse,rotate,end,layer))
        if not torch.equal(y,z):
            where=torch.nonzero(y!=z)
            raise AttentionMismatch(t,ratio,sparse,rotate,end,layer,where,
                                    float((y.float()-z.float()).abs().max()))
        checked+=z.numel()
    if sinks is not None:
        # Validate each loaded head bias before graph capture, without changing
        # model tensors, model RNG state or the lookup table signature.
        limits={0:(t,133,260,min(2048,cap)),1:(6,133,321,512),2:(6,259,642,1025)}
        if sparse:
            limits[ratio]=(512*ratio,512*ratio+1,min(2048,cap),min(2559,cap-1))
        for j,bias in enumerate(sinks):
            if (bias.dtype!=sink.dtype or bias.device!=sink.device or bias.shape!=sink.shape
                    or not bias.is_contiguous() or not torch.isfinite(bias).all().item()):
                raise ValueError(('Unexpected attention sink',t,ratio,j))
            for k,end in enumerate(limits[ratio]):
                reset(4*j+k)
                sink.copy_(bias)
                meta.copy_(prepare(end))
                validate(run(0),run(1),end,j)
        return checked
    ends=[t,t+1,8,15,16,17,31,32,33,47,63,64,65,95,96,97,120,124,125,126,127,128,129,130,
          131,132,133,134,135,158,159,160,254,255,256,257,258,259,260,261,383,384,511,512,513,
          1025,2048,4095,cap-1,cap]
    limit=ratio*512+ratio-1 if ratio else cap
    if ratio:
        ends=[i for i in ends if i<=limit]
        ends+=[x*ratio+y for x in (127,128,129,158,160,161,255,256,257,319,320,321,383,384,385,511,512)
               for y in range(ratio)]
    if sparse:
        limit=cap
        ends=[x for x in [2048,2561,4095,8192,1023,1024,1025,1026,1027,1028,1029,1030,1031,1032,1033,
                            512,513,514,515,516,517,518,519,520,cap-1,cap]+ends if x<=cap][:130]
    ends+=[rng.randint(t,limit) for _ in range(192-len(ends))]
    for j,end in enumerate(ends):
        reset(j)
        meta.copy_(prepare(end))
        validate(run(0),run(1),end)
    print("PAGED_EAGER",t,ratio,checked,flush=True)
    graphs={}
    count=32
    for key in (0,1):
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            ys=[]
            for j in range(count):
                if j%4==0:group=[]
                ys.append(run(key,group,reuse and j%2==1))
        graphs[key]=graph,ys
    times=[[],[]]
    # The first graph replays include partial selections and short visible
    # ranges. For sparse timings also replay the full 512 valid indices
    # encountered during a long decode, with a different page table each time.
    bench=ends[:68]
    if sparse:
        lo=min(cap-64,max(2048,512*ratio+5))
        bench=bench+[lo+((7*i+3)%min(cap-lo+1,512)) for i in range(68)]
    for i,end in enumerate(bench):
        reset(i)
        meta.copy_(prepare(end,full=i>=68))
        ev=[]
        for key in rng.sample([0,1],2):
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[key][0].replay()
            b.record()
            ev.append((key,a,b))
        stream.synchronize()
        for key,a,b in ev:
            if i>=(72 if sparse else 4):times[key].append(a.elapsed_time(b)*1000/count)
        ref=run(0,peer=reuse and i%2==1)
        validate(ref,graphs[0][1][i%count if reuse else -1],end)
        validate(ref,graphs[1][1][i%count],end)
    print("PAGED_RESULT",json.dumps(dict(t=t,ratio=ratio,sparse=sparse,rotate=rotate,seed=seed,cap=cap,window_stride=rows,eager_ends=ends,checked=checked,
          captures=count,replays=len(bench),timed_ends=bench[-64:],us=times,medians=list(map(median,times)),
          **({'reuse_group':4,'independent_swa':2} if reuse else {}))),flush=True)
