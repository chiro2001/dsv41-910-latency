"""A3 C2 TND 多请求布局的离线转换。所有长度均为原始 token 个数，末端为开区间。"""
from dataclasses import dataclass
from qli_layout import partition

TP, AIC, AIV, S1, S2 = 8, 24, 48, 4, 2048
LD, USED, SIZE = 288, 864, 1024


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def integers(seq, n=None):
    return (isinstance(seq,(list,tuple)) and (n is None or len(seq)==n)
            and all(type(i) is int and 0 <= i < (1<<31) for i in seq))


@dataclass(frozen=True)
class Tile:
    request: int
    index: int        # 请求内四行簇号
    first: int        # TND 绝对行号
    rows: int
    end: int          # 此簇最后一行的未压缩末端

    @property
    def width(self):
        return ((self.end//2)+S2-1)//S2


@dataclass(frozen=True)
class PathInfo:
    tile: Tile
    edges: tuple
    groups: tuple     # 依次读取的 (起始子行, 行数)


@dataclass(frozen=True)
class View:
    first: int
    rows: int
    requests: tuple   # 原始请求索引，升序且连续，按此范围取对应完整页表行
    cu: tuple
    ends: tuple
    trim: tuple       # 各源请求末端需要扣除的未压缩行数

    @property
    def keys(self):
        return tuple(i//2 for i in self.ends)

    @property
    def residual(self):
        return tuple(i%2 for i in self.ends)

    @property
    def max_query_len(self):
        return max(b-a for a,b in zip(self.cu,self.cu[1:]))

    @property
    def stop(self):
        return self.first+self.rows


@dataclass(frozen=True)
class Shard(View):
    meta: list


def geometry(cu, ends):
    """各请求独立从第 0 簇起算，使用真实尾簇行数。拒绝空请求及无 C2 键的请求。"""
    need(integers(ends) and 1<=len(ends)<=8 and integers(cu,len(ends)+1)
         and cu[0]==0 and cu[-1]<=4096, '不支持的请求数或 TND 边界')
    result = []
    for req,(start,stop,end) in enumerate(zip(cu[:-1],cu[1:],ends,strict=True)):
        need(0<stop-start<=end<=525440 and end>=2, f'请求 {req} 的行数或终点非法')
        for i,a in enumerate(range(start,stop,S1)):
            b = min(a+S1,stop)
            result.append(Tile(req,i,a,b-a,end-stop+b))
    return tuple(result)


def views(cu, ends, *, allow_idle=False):
    """取最接近均分点的合法全簇边界。等距时取靠前的位置。"""
    tiles = geometry(cu,ends)
    total = cu[-1]
    points = [t.first for t in tiles]
    cuts = [0]+[min(points,key=lambda x:(abs(TP*x-r*total),x)) for r in range(1,TP)]+[total]
    result = []
    for a,b in zip(cuts,cuts[1:]):
        need(sum(a<=i<b for i in points)>=(1 if allow_idle else AIC), '某路没有足够的完整簇，应回退原生')
        reqs = tuple(i for i in range(len(ends)) if cu[i]<b and a<cu[i+1])
        trim = tuple(max(0,cu[i+1]-b) for i in reqs)
        local_ends = tuple(ends[i]-j for i,j in zip(reqs,trim))
        local_cu = (0,)+tuple(min(cu[i+1],b)-a for i in reqs)
        view = View(a,b-a,reqs,local_cu,local_ends,trim)
        need(min(view.keys)>0, '小片没有可读取的 C2 键')
        result.append(view)
    return tuple(result)


def gather_map(parts):
    """返回定长 gather 行数及去补齐索引。补齐只用于传输已计算的 TopK。"""
    need(len(parts)==TP and parts[0].first==0 and all(p.rows>0 for p in parts)
         and all(p.stop==q.first for p,q in zip(parts,parts[1:])), '分片行区间不连续')
    pitch = max(p.rows for p in parts)
    return pitch, tuple(rank*pitch+j for rank,p in enumerate(parts) for j in range(p.rows))


def _entries(words, begin, stop, capacity):
    enabled = []
    for j,i in enumerate(range(begin,stop,8)):
        rec = tuple(words[i:i+8])
        if rec[0]:
            need(rec[0]==1 and j==len(enabled) and j<capacity, '使能标志、顺序或核数错误')
            enabled.append(rec)
        else:
            need(not any(rec), '禁用位置必须清零')
    return enabled


def decode(meta, cu, ends, *, allow_idle=False):
    """重建按请求、簇号排列的实际 S2 覆盖，并逐槽核验 LI 写和 LD 读。"""
    tiles = geometry(cu,ends)
    need(isinstance(meta,(tuple,list)) and len(meta)==SIZE and integers(meta[:USED]),
         '原生 metadata 需要 1024 字，前 864 字应为非负 int32')
    li = _entries(meta,0,LD,AIC)
    ld = _entries(meta,LD,USED,AIV)
    need(len(li)==AIC or (allow_idle and li),'仅支持原生 24 个活动 AIC')
    where = {(t.request,t.index):i for i,t in enumerate(tiles)}
    finish = (len(ends),0,0)
    def cursor(p):
        if p==finish:
            return len(tiles),0
        i = where.get(p[:2])
        need(i is not None and p[2]<tiles[i].width, '请求、簇或 S2 块越界')
        return i,p[2]

    edges = [[0] for _ in tiles]
    slots = [[] for _ in tiles]
    written,previous = 0,(0,0,0)
    for core,entry in enumerate(li):
        start,stop,slot = entry[1:4],entry[4:7],entry[7]
        need(start==previous and slot==written, f'AIC {core} 区间或首个写槽不连续')
        i,left = cursor(start)
        j,right = cursor(stop)
        need((i,left)<(j,right), f'AIC {core} 为空或逆序')
        for k in range(i,j+int(right>0)):
            lo = left if k==i else 0
            hi = right if k==j else tiles[k].width
            need(edges[k][-1]==lo<hi<=tiles[k].width,'S2 重叠或漏块')
            edges[k].append(hi)
            if lo or hi<tiles[k].width:
                slots[k].append(written)
                written += 1
        need(written-slot<=2 and written<=2*AIC, 'LD 写槽越界')
        previous = stop
    need(previous==finish, '原计划提前结束')
    need(len(li)==min(AIC,sum(len(e)-1 for e in edges)), '有足够任务但存在闲置 AIC')
    spans = [[] for _ in tiles]
    next_row = [0]*len(tiles)
    last = -1
    for vector,(_,seq,idx,slot,n,offset,size,pad) in enumerate(ld):
        i = where.get((seq,idx))
        need(i is not None and i>=last and pad==0, f'AIV {vector} LD 坐标、次序或保留字异常')
        need(2<=n==len(slots[i]) and slots[i]==list(range(slot,slot+n)),
             f'AIV {vector} LD 读槽次序或数量不符')
        need(offset==next_row[i] and 0<size<=tiles[i].rows-offset, f'AIV {vector} 子行范围异常')
        spans[i].append((offset,size))
        next_row[i] += size
        last = i
    for i,t in enumerate(tiles):
        need(edges[i][-1]==t.width and next_row[i]==(t.rows if slots[i] else 0),
             f'请求 {t.request} 第 {t.index} 簇覆盖不完整')
    return tuple(PathInfo(t,tuple(e),tuple(g)) for t,e,g in zip(tiles,edges,spans,strict=True))


def _build(paths, view):
    local = geometry(view.cu,view.ends)
    words = [0]*SIZE
    items,weights,forced = [],[],set()
    spill,vector = 0,0
    for t,obj in zip(local,paths,strict=True):
        pos = obj.tile
        need((pos.request,pos.first,pos.rows,pos.end)==(view.requests[t.request],t.first+view.first,t.rows,t.end),
             '局部请求或行簇未正确映射')
        count = len(obj.edges)-1
        for offset,size in obj.groups:
            need(vector<AIV,'LD 核不足')
            i = LD+vector*8
            words[i:i+8] = [1,t.request,t.index,spill,count,offset,size,0]
            vector += 1
        for lo,hi in zip(obj.edges,obj.edges[1:]):
            if lo:
                forced.add(len(items))
            items.append((t.request,t.index,lo,spill))
            columns = min(hi*S2,t.end//2)-lo*S2
            weights.append(12*t.rows*(hi-lo)+10*((columns+63)//64))
            spill += int(count>1)
    need(spill<=2*AIC,'分片工作区不足')
    cuts = partition(weights,forced,min(AIC,len(items)))
    for core,(i,j) in enumerate(zip(cuts,cuts[1:])):
        stop = (len(view.ends),0,0) if j==len(items) else items[j][:3]
        words[core*8:core*8+8] = [1,*items[i][:3],*stop,items[i][3]]
    return words


def verify(native, cu, ends, parts, *, allow_idle=False):
    source = decode(native,cu,ends)
    need(isinstance(parts,(list,tuple)) and len(parts)==TP,'分片数必须为八')
    joined = []
    for p,expected in zip(parts,views(cu,ends,allow_idle=allow_idle),strict=True):
        need(isinstance(p,Shard) and View(**{k:getattr(p,k) for k in vars(expected)})==expected,
             '片视图与源请求不一致')
        local = decode(p.meta,p.cu,p.ends,allow_idle=allow_idle)
        need(not any(p.meta[USED:]), '导出尾部非零')
        for row in local:
            tile = row.tile
            req = p.requests[tile.request]
            a = tile.first+p.first
            need((a-cu[req])%S1==0 and a+tile.rows<=cu[req+1], '局部簇跨越原请求边界')
            global_tile = Tile(req,(a-cu[req])//S1,a,tile.rows,tile.end)
            joined.append(PathInfo(global_tile,row.edges,row.groups))
    need(tuple(joined)==source,'原生簇、可见位置、S2 边界或 LD 行序发生变化')
    gather_map(parts)


def convert(native, cu, ends, *, allow_idle=False):
    """输出八份独立元数据，保持每个请求本身的四行边界及末尾实际行数。"""
    paths = decode(native,cu,ends)
    shards = []
    for v in views(cu,ends,allow_idle=allow_idle):
        chosen = tuple(p for p in paths if v.first<=p.tile.first<v.stop)
        shards.append(Shard(**vars(v),meta=_build(chosen,v)))
    verify(native,cu,ends,shards,allow_idle=allow_idle)
    return tuple(shards)


def record(row, *, allow_idle=False):
    need(isinstance(row,dict) and all(k in row for k in ('cu','ends','meta')),'采集记录不完整')
    cu,ends = row['cu'],row['ends']
    geometry(cu,ends)
    need(type(row.get('ratio',2)) is int and row.get('ratio',2)==2, '仅支持 C2')
    for key,actual in [('keys',[e//2 for e in ends]),('residual',[e%2 for e in ends])]:
        if key in row:
            need(integers(row[key]) and list(row[key])==actual,f'采集字段 {key} 与终点不同')
    return convert(row['meta'],cu,ends,allow_idle=allow_idle)
