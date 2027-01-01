"""单设备合成差异探针。按实际 TND 序列顺序执行全批及八个局部 QLI。"""
from hashlib import sha256
from pathlib import Path
import json
import random
import struct

from qli_mixed import View, convert, decode, gather_map, need, verify

N, TOP, WIDTH, HEADS, PAGE, PITCH = 2048, 512, 128, 32, 64, 131072
TABLE_WIDTH = (525440+127)//128
SEED = 1017
STYLES = ('random','repeated')
# 前三组为实际调度起点和行数，之后是独立构造的压缩余数与尾部边界。
CASES = (
    ('first', (131078,2042)),
    ('middle', (131170,65344)),
    ('last', (131308,130688)),
    ('mixed128', (131312,131072)),
    ('mixed128odd', (131313,131071)),
    ('mixed512', (524544,524288)),
    ('mixed512odd', (524545,524287)),
    ('single_shift', (2*2042+N,)),
    ('single_shift128', (63*2042+N,)),
    ('single_shift512', (255*2042+N,)),
)


def full_view(ends):
    cu = (0,6,N) if len(ends)==2 else (0,N)
    return View(0,N,tuple(range(len(ends))),cu,tuple(ends),(0,)*len(ends))


def positions(view):
    out = []
    for a,b,end in zip(view.cu[:-1],view.cu[1:],view.ends,strict=True):
        out.extend(range(end-b+a,end))
    need(len(out)==view.rows and min(out)>=0,'位置越界')
    return out


def page_plan(ends,seed):
    """0 号页保留给未使用列。每个请求都使用一组独立、乱序的物理页。"""
    sizes = [(e+127)//128 for e in ends]
    need(0<min(sizes) and max(sizes)<=TABLE_WIDTH,'页数不合法')
    order = list(range(1,sum(sizes)+1))
    random.Random(seed).shuffle(order)
    tables,owner = [],[0]*(len(order)+1)
    cur = 0
    for seq,size in enumerate(sizes):
        ids = order[cur:cur+size]
        for page in ids:
            owner[page] = seq+1
        tables.append(ids+[0]*(TABLE_WIDTH-size))
        cur += size
    need(all(owner[1:]) and not owner[0], '页表重叠或有空洞')
    return tables,owner


def params(t,v):
    vec = lambda a:t.tensor(a,device='npu',dtype=t.int32)
    return dict(cu_seqlens_q=vec(v.cu),seqused_k=vec(v.keys),cmp_residual_k=vec(v.residual),
                max_seqlen_q=v.max_query_len,layout_q='TND',layout_k='PA_BBND',mask_mode=3,cmp_ratio=2)


def plan(t,full,*,cross_check=False):
    native_args = params(t,full)
    def source():
        x = t.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
            32,1,128,TOP,2,batch_size=len(full.ends),max_seqlen_k=max(full.keys),**native_args)
        need(x.dtype==t.int32 and x.numel()==1024 and x.is_contiguous(),'原生调度 ABI 变化')
        return x,x.flatten()[:864].cpu().tolist()+[0]*160
    original,words = source()
    need(source()[1]==words,'同输入的原生布局不稳定')
    origin = decode(words,full.cu,full.ends)
    pieces = convert(words,full.cu,full.ends)
    verify(words,full.cu,full.ends,pieces)
    ids = positions(full)
    jobs = []
    for p in pieces:
        need(positions(p)==ids[p.first:p.stop],'小片位置有偏移')
        need(tuple(range(p.requests[0],p.requests[-1]+1))==p.requests,'页表请求不连续')
        submeta = t.tensor(p.meta,dtype=t.int32,device='npu').view_as(original)
        jobs.append((p,submeta,params(t,p)))
    pitch,mapping = gather_map(pieces)
    if cross_check:
        from qli_fast import fast_plan
        for rank,part in enumerate(pieces):
            fast,p,m=fast_plan((full.cu,full.ends,tuple(words[:864])),rank)
            need((p,m)==(pitch,mapping) and all(getattr(part,k)==getattr(fast,k) for k in fast._fields),
                 '单路计划和全量分片不一致')
    else:
        need(pitch==(258 if len(full.ends)==2 else 256),'补齐步长异常')
    need(len(set(mapping))==N and all(0<=j<8*pitch for j in mapping),'去补齐索引越界')
    stats = dict(meta_sha256=sha256(struct.pack('<1024i',*words)).hexdigest(),
                 ld_tiles=sum(bool(x.groups) for x in origin),
                 ld_tail_tiles=sum(bool(x.groups) and x.tile.rows<4 for x in origin),
                 rows=[p.rows for p in pieces],pitch=pitch,padding=8*pitch-N)
    remap = t.tensor(mapping,dtype=t.int64,device='npu')
    return (full,original,native_args),jobs,pitch,remap,stats


def data(t,full,style,seed):
    """全批及分片共用同一份 Q/K/scale 和页池。重复键在每个请求内部循环。"""
    tables,owner = page_plan(full.ends,seed)
    count = len(owner)
    gen = t.Generator(device='cpu')
    gen.manual_seed(seed)
    def quant(*shape):
        return t.randint(-100,101,shape,dtype=t.int8,generator=gen)
    def scales(*shape):
        return (0.001+t.rand(shape,generator=gen)/64).half()
    if style=='random':
        k = quant(count,PAGE,1,WIDTH)
        ks = scales(count,PAGE,1)
    else:
        need(style=='repeated','未知键分布')
        labels = quant(len(full.ends)+1,PAGE,1,WIDTH)
        k = labels.index_select(0,t.tensor(owner,dtype=t.long))
        ks = t.full((count,PAGE,1),1/64,dtype=t.float16)
    raw = t.empty((count,PITCH),dtype=t.uint8,device='npu')
    key = raw.view(t.int8).as_strided((count,PAGE,1,WIDTH),(PITCH,WIDTH,WIDTH,1),PAGE*1024)
    scale = raw.view(t.float16).as_strided((count,PAGE,1),(PITCH//2,1,1),PAGE*(1024+WIDTH)//2)
    key.copy_(k.to('npu'))
    scale.copy_(ks.to('npu'))
    query = quant(N,HEADS,WIDTH).to('npu')
    weight = (t.randn(N,HEADS,generator=gen)/64).half().to('npu')
    qs = scales(N,HEADS).to('npu')
    table = t.tensor(tables,dtype=t.int32,device='npu')
    return query,key,weight,qs,scale,table


def launch(t,tensors,job):
    q,k,w,qs,ks,tables = tensors
    v,meta,settings = job
    sl = slice(v.first,v.stop)
    table = tables[v.requests[0]:v.requests[-1]+1]
    need(tuple(table.shape)==(len(v.ends),TABLE_WIDTH),'页表行数错误')
    out,_,_,_ = t.ops._C_ascend.npu_quant_lightning_indexer_v3(
        q[sl],k,w[sl],qs[sl],ks,TOP,2,block_table=table,metadata=meta,candidate_topk_index=None,
        candidate_block_length=None,candidate_mode=3,candidate_topk_blocks=2048,candidate_block_size=8,
        **settings)
    need(out.dtype==t.int32 and tuple(out.shape)==(v.rows,1,TOP),'原始 TopK 形状错误')
    return out


def post(t,prepare,raw,pos):
    out = t.empty((N,TOP),device='npu',dtype=t.int32)
    lengths = t.empty((N,1),device='npu',dtype=t.int32)
    prepare(raw.squeeze(1),pos,2,indices_output=out,lengths_output=lengths)
    return raw.cpu(),out.cpu(),lengths.cpu()


def visible_ok(t,values,pos):
    raw,ordered,lengths = values
    visible = ((pos+1)//2).reshape(N,1)
    ids = raw.squeeze(1)
    valid = (ids>=0) & (ids<visible)
    counts = valid.sum(1,keepdim=True)
    cleaned = t.where(valid,ids,t.full_like(ids,2**31-1)).sort(dim=1).values
    cleaned[cleaned==2**31-1] = -1
    return (t.equal(cleaned,ordered) and t.equal(counts,lengths.long())
            and bool(((counts>0)==(visible>0)).all()) and bool((counts<=visible).all())
            and not bool(((ordered[:,1:]>=0)&(ordered[:,1:]<=ordered[:,:-1])).any()))


def compare(left,right):
    diff = []
    for a,b in zip(left,right,strict=True):
        need(a.shape==b.shape and a.dtype==b.dtype,'比对张量规格变化')
        mask = a.ne(b).reshape(N,-1)
        diff.append([int(mask.sum()),int(mask.any(dim=1).sum())])
    return diff


def run_case(t,prepare,config,name,style):
    orig,jobs,pitch,remap,stats = config
    full = orig[0]
    pos = t.tensor(positions(full),dtype=t.int64)
    pos_dev = pos.to('npu')
    tensors = data(t,full,style,SEED)
    reference = post(t,prepare,launch(t,tensors,orig),pos_dev)
    outputs = [launch(t,tensors,job) for job in jobs]
    # 只对原始 TopK 通信缓冲补齐，查询和键的有效长度保持原生。
    packed = t.full((8*pitch,1,TOP),-2147483648,dtype=t.int32,device='npu')
    for rank,raw in enumerate(outputs):
        packed[rank*pitch:rank*pitch+raw.shape[0]].copy_(raw)
    joined = packed.index_select(0,remap)
    actual = post(t,prepare,joined,pos_dev)
    stable = t.equal(reference[0],launch(t,tensors,orig).cpu())
    unpad = t.equal(t.cat(outputs,dim=0).cpu(),actual[0])
    causal = [visible_ok(t,v,pos) for v in (reference,actual)]
    diffs = compare(reference,actual)
    match = stable and unpad and all(causal) and diffs==[[0,0]]*3
    return dict(name=name,style=style,seed=SEED,cu=full.cu,ends=full.ends,keys=full.keys,
                residual=full.residual,stable=stable,unpad=unpad,causal=causal,
                differences=diffs,match=match,**stats)


def main(cases=CASES,view=full_view,path='mixed_checks.jsonl',*,cross_check=False):
    import torch as t
    import torch_npu
    from vllm_ascend.utils import enable_custom_op
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
    need(t.npu.device_count()==1,'该探针仅支持单设备')
    t.npu.set_device(0)
    t.npu.config.allow_internal_format = True
    t.set_num_threads(2)
    enable_custom_op()
    init_device_properties_triton()
    good = True
    with t.inference_mode(),Path(path).open('x') as out:
        for name,ends in cases:
            config = plan(t,view(ends),cross_check=cross_check)
            for style in STYLES:
                result = run_case(t,prepare_indexer_indices,config,name,style)
                print(json.dumps(result,separators=(',',':'),allow_nan=False),file=out,flush=True)
                print('CASE',name,style,result['match'],result['differences'],flush=True)
                good &= result['match']
    t.npu.synchronize()
    need(good,'混排回放出现差异，请核对 checks.jsonl')


if __name__=='__main__':
    main()
