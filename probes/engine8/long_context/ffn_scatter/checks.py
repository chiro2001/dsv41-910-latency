"""合成 BF16 输入、逐位统计和固定实验计划。CPU 使用 NumPy，无设备依赖。"""
import math

WORLD, WIDTH, TILE = 8, 5120, 64
HALF, FULL = 2048,4096
CASES=('integer','normal','cancel')
FRAMES=((HALF,0),(HALF,HALF),(FULL,0))
ORDERS=('AB','BA')
BLOCKS=('ABBA','BAAB')*4
ROUNDS=10
MERGES=('plain_add','foreach_add','muls_add')
SAME=('ar_rs','slice_rs','slice_gather','route_owner','ar_rank0','source','merged','local_merged')
ORACLE=('integer_ar','integer_route')
REPEAT=('ar_repeat','rs_repeat','native_repeat','new_repeat')
CROSS=('ar','rs','native','new')


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def config(kind,factor):
    require(kind in MERGES and math.isfinite(factor) and 0<factor<=16,'未知合并分支或缩放')
    return dict(merge=kind,factor=factor,width=WIDTH,world=WORLD,rounds=ROUNDS)


def bf16(a):
    import numpy as np
    v=np.asarray(a,dtype=np.float32).view(np.uint32)
    return ((v+np.uint32(0x7fff)+((v>>16)&1))>>16).astype(np.uint16)


def fp32(a):
    import numpy as np
    return (np.asarray(a,dtype=np.uint32)<<16).view(np.float32)


def oracle_base(start,n,width):
    import numpy as np
    i=np.arange(start,start+n,dtype=np.int32)[:,None]
    j=np.arange(width,dtype=np.int32)[None,:]
    return ((i*(j%13+1)+i//13+i//211+j*5)%17)-8


def values(case,rank,start,n,route=False,width=WIDTH):
    """行号只取全局绝对位置，两个预算和不同持有者能重建完全相同的逻辑输入。"""
    import numpy as np
    require(case in CASES and rank in range(WORLD) and start%TILE==0 and n%TILE==0,'输入起点或形状错误')
    if case=='integer':
        base=oracle_base(start,n,width)
        # 局部整数总和在 [-36,92]，任何部分和也都可表示。
        return bf16(base*2 if route else base+rank)
    if case=='cancel' and not route:
        # 每列三个不同的秩分别贡献 +1、-1、微量。遍历所有有序三元组，
        # 临界值覆盖 BF16 和 FP32 两级的舍入及消去。
        triples=np.array([(a,b,c) for a in range(8) for b in range(8) for c in range(8)
                          if a!=b and b!=c and a!=c])
        j=np.arange(width)
        a,b,c=triples[j%len(triples)].T
        tiny=np.ldexp(np.ones(width,np.float32),-np.array([8,9,24,25])[(j//len(triples))%4])
        row=np.where(rank==a,1.,np.where(rank==b,-1.,np.where(rank==c,tiny,0.)))
        row*=np.where((j//(4*len(triples)))%2,-1,1)
        return np.tile(bf16(row),(n,1))
    out=np.empty((n,width),np.uint16)
    for i in range(0,n,TILE):
        key=(start+i)//TILE
        seed=(900001 if route else 100001+1000*rank)+key
        rng=np.random.default_rng(seed)
        out[i:i+TILE]=bf16(rng.standard_normal((TILE,width),dtype=np.float32))
    return out


def difference(a,b):
    """按整个位型比较。有限元素再统计数值误差和符号有序 ULP。"""
    import numpy as np
    require(a.shape==b.shape and a.ndim==2 and a.dtype==b.dtype==np.uint16 and len(a)%TILE==0,
            '逐位对照的维度、位宽或行数不符')
    n,width=a.shape
    rows=np.zeros(n,dtype=np.bool_)
    bands=[]
    nonfinite=finite_diff=ulp0=ulp1=ulp_gt1=max_ulp=0
    max_abs=0.
    for i in range(0,n,TILE):
        x,y=a[i:i+TILE],b[i:i+TILE]
        diff=x!=y
        bands.append(int(diff.sum()))
        rows[i:i+TILE]=diff.any(axis=1)
        bad=((x&0x7f80)==0x7f80)|((y&0x7f80)==0x7f80)
        nonfinite+=int(bad.sum())
        if not bands[-1]:
            continue
        ok=diff&~bad
        u,v=x[ok],y[ok]
        finite_diff+=len(u)
        if len(u):
            def ord16(bits):
                return (bits&0x7fff).astype(np.int32)*np.where(bits>=0x8000,-1,1)
            dist=np.abs(ord16(u)-ord16(v))
            ulp0+=int((dist==0).sum())
            ulp1+=int((dist==1).sum())
            ulp_gt1+=int((dist>1).sum())
            max_ulp=max(max_ulp,int(dist.max()))
            max_abs=max(max_abs,float(np.max(np.abs(fp32(u).astype(np.float64)-fp32(v)))))
    nz=np.flatnonzero(rows)
    return dict(rows=n,elements=n*width,different_rows=len(nz),different_elements=sum(bands),
                first=int(nz[0]) if len(nz) else -1,last=int(nz[-1]) if len(nz) else -1,
                row_bands=rows.reshape(-1,TILE).sum(axis=1).tolist(),element_bands=bands,
                nonfinite=nonfinite,finite_diff=finite_diff,ulp0=ulp0,ulp1=ulp1,ulp_gt1=ulp_gt1,
                max_abs=max_abs,max_ulp=max_ulp)


def exact(d):
    return d['different_elements']==0 and d['nonfinite']==0


def compare(case,rank,start,n,capture,previous=None,width=WIDTH):
    """所有同形比较均为硬门槛。跨形比较由调用者另行记录。"""
    r=slice(rank*n//8,(rank+1)*n//8)
    a=capture
    pairs=dict(ar_rs=(a['ar'],a['rs']),slice_rs=(a['ar'][r],a['local']),
               slice_gather=(a['local'],a['rs'][r]),route_owner=(a['route'],a['route_ag'][r]),
               ar_rank0=(a['ar'],a['ar_rank0']),source=(a['input'],a['after']),
               merged=(a['native'],a['new']),local_merged=(a['native'][r],a['local_mix']))
    if case=='integer':
        base=oracle_base(start,n,width)
        pairs.update(integer_ar=(bf16(base*8+28),a['ar']),integer_route=(bf16(2*base),a['route_ag']))
    if previous is not None:
        pairs.update({k+'_repeat':(previous[k],a[k]) for k in CROSS})
    return {tag:difference(x,y) for tag,(x,y) in pairs.items()}


def cross_differences(parts):
    import numpy as np
    first,second,full=parts
    return {k:difference(np.concatenate([first[k],second[k]],axis=0),full[k]) for k in CROSS}


def hypothesis(d,across_lengths):
    """按 64 行分带独立重算预测差异与实际差异的行集合对称差。"""
    n=d['rows']
    bands=d['row_bands']
    def misses(mask):
        return sum(TILE-count if mask(i*TILE) else count for i,count in enumerate(bands))
    if across_lengths:
        require(n==FULL,'长度假设要求 4096 行')
        return {str(p):misses(lambda i: (i%HALF)*p//HALF!=i*p//FULL) for p in (4,8,16,32)}
    require(n in (HALF,FULL),'分区假设输入错误')
    return {'16_mod8_vs_8':misses(lambda i:(i*16//n)%8!=i*8//n)}


def all_ok(records):
    return all(exact(v) for rec in records for v in rec['checks'].values())
