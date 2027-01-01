"""合成 BF16 输入、逐位统计和固定实验计划。CPU 使用 NumPy，无设备依赖。"""

WORLD, WIDTH, TILE = 8, 5120, 64
HALF, FULL = 2048,4096
CASES=('integer','normal','cancel')
REF="split_cat"
INPLACE="split_ip"
COPY="split_copy"
FULL_AR="full"
PARTS={"p8":8,"p16":16,"p32":32}
ARMS=(REF,INPLACE,COPY,FULL_AR,*PARTS)
ORDERS=(ARMS,ARMS[::-1])
TIMED=("normal","cancel")
BLOCKS=("ABBA","BAAB")*4
WARM="ABBA"
ROUNDS=10


def config():
    return dict(protocol=1,width=WIDTH,rows=FULL,half=HALF,world=WORLD,dtype="bfloat16",
                arms=list(ARMS),cases=list(CASES),timed=list(TIMED),blocks=list(BLOCKS),
                warm=WARM,rounds=ROUNDS)


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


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


def values(case,rank,start,n,width=WIDTH):
    """行号只取全局绝对位置，不同分段和顺序能重建完全相同的逻辑输入。"""
    import numpy as np
    require(case in CASES and rank in range(WORLD) and start%TILE==0 and n%TILE==0,'输入起点或形状错误')
    if case=='integer':
        base=oracle_base(start,n,width)
        # 局部整数总和在 [-36,92]，任何部分和也都可表示。
        return bf16(base+rank)
    if case=='cancel':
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
        seed=(100001+1000*rank)+key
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


def destinations(arm, i):
    """返回原始行在 AR 调用中的位置及本次 AR 的行数。"""
    require(arm in ARMS and 0<=i<FULL,'未知归约路径或位置')
    h,r=divmod(i,HALF)
    if arm in PARTS:
        tile=HALF//PARTS[arm]
        s,u=divmod(r,tile)
        return (2*s+h)*tile+u,FULL
    if arm==FULL_AR:
        return i,FULL
    return r,HALF


def prediction(arm,case,d):
    """对 64 行分带的预测必须为全对或全错，才能精确计算行集合对称差。"""
    def changed(i):
        j,n=destinations(arm,i)
        return case!='integer' and (i%HALF)*16//HALF!=j*16//n
    total=misses=0
    for band,rows in enumerate(d['row_bands']):
        i=band*TILE
        flag=changed(i)
        require(flag==changed(i+TILE-1),'预测未按分带对齐')
        total+=TILE*flag
        misses+=TILE-rows if flag else rows
    return dict(predicted_rows=total,misses=misses)


def sequence():
    return [(case,order,arm) for case in CASES for order,arms in enumerate(ORDERS) for arm in arms]


def labels(case,order,arm):
    keys=['reference','peer']
    if order:
        keys.append('repeat')
    if arm!=INPLACE:
        keys.append('source')
    if case=='integer':
        keys.append('oracle')
    return keys


def pairs(gate):
    """各组独立正反配对。原地和保留输入的两种基线均直接与交错臂比较。"""
    return [(a,b) for a in (REF,INPLACE,COPY) for b in ARMS
            if gate[a] and gate[b] and ARMS.index(b)>ARMS.index(a)]


def schedule(gate):
    return [(case,a,b,i,a if side=='A' else b)
            for case in TIMED for a,b in pairs(gate)
            for i,side in enumerate(WARM+''.join(BLOCKS),-len(WARM))]
