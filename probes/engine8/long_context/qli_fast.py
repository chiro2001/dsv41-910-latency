"""C2 单路 CPU 调度。输入为真实 TND 前缀和、未压缩终点、原生 metadata 的前 864 字。"""
from bisect import bisect_right, bisect_left
from collections import namedtuple
from functools import lru_cache
from itertools import accumulate

USED, SIZE = 864, 1024


def _guard(ok, msg):
    if not ok:
        raise ValueError(msg)


class FastShard(namedtuple('FastShardBase','first rows requests cu ends trim keys residual max_query_len meta')):
    __slots__ = ()

    @property
    def stop(self):
        return self.first+self.rows


@lru_cache(maxsize=32)
def _row_layout(cu):
    """仅缓存形状。边界和去补齐索引与原生 S2 切点、键长、请求内容无关。"""
    n = cu[-1]
    cuts = [0]
    for rank in range(1,8):
        # 找到目标所在请求，比较该请求中左右相邻的两个合法边界。
        num = n*rank
        req = bisect_right(cu,num//8)-1
        left = cu[req]+4*((num//8-cu[req])//4)
        right = min(cu[req+1],left+4)
        cuts.append(left if num-left*8<=right*8-num else right)
    cuts.append(n)
    lens = tuple(b-a for a,b in zip(cuts,cuts[1:]))
    pitch = max(lens)
    remap = tuple(i*pitch+j for i,k in enumerate(lens) for j in range(k))
    return tuple(cuts),pitch,remap


@lru_cache(maxsize=128)
def _local_geometry(cu,rank):
    cuts,pitch,remap = _row_layout(cu)
    a,b = cuts[rank:rank+2]
    reqs = tuple(range(bisect_right(cu,a)-1,bisect_left(cu,b)))
    relative = (0,)+tuple(min(cu[i+1],b)-a for i in reqs)
    trim = tuple(max(0,cu[i+1]-b) for i in reqs)
    # 每个局部簇记录原请求号、原簇号、局部请求/簇号、有效查询行数和末端扣减量。
    tiles = []
    for local,i in enumerate(reqs):
        start,stop = max(a,cu[i]),min(b,cu[i+1])
        for j,row in enumerate(range(start,stop,4)):
            size = min(4,stop-row)
            tiles.append((i,(row-cu[i])//4,local,j,size,cu[i+1]-row-size))
    return a,b,reqs,relative,trim,tuple(tiles),pitch,remap


def _read_native(cu,ends,raw):
    """只遍历 24 个核的端点。严格递增的半开区间覆盖整批。"""
    finish = (len(ends),0,0)
    prefix = (0,0,0)
    split = {}
    written = 0
    for pos in range(0,192,8):
        head = raw[pos+1:pos+4]
        tail = raw[pos+4:pos+7]
        _guard(raw[pos]==1 and head==prefix and head<tail and raw[pos+7]==written,
               'AIC 使能、区间或首个 LD 槽错误')
        seq,tile,right = tail
        if tail!=finish:
            _guard(seq<len(ends),'AIC 请求号越界')
            rest = cu[seq+1]-cu[seq]-4*tile
            _guard(rest>0,'AIC 行簇越界')
            if right:
                keys = (ends[seq]-max(0,rest-4))//2
                _guard(right*2048<keys,'AIC S2 边界超出可见键')
                pair = seq,tile
                if pair not in split:
                    split[pair] = (min(4,rest),[])
                split[pair][1].append(right)
        # 核内最多有头尾两个部分片段。头尾同属一簇时只写一槽。
        if head[2]:
            written += 1
            if right and head[:2]!=tail[:2]:
                written += 1
        elif right:
            written += 1
        prefix = tail
    _guard(prefix==finish and written<=48 and not any(raw[192:288]),'AIC 终点或非活动核异常')
    # split 的插入次序由严格有序的 AIC 端点决定，LD 必须逐簇逐子行读取全部槽。
    cursor,slot = 288,0
    result = {}
    for pair,(rows,cuts) in split.items():
        lo = cursor
        count = len(cuts)+1
        done = 0
        while done<rows:
            _guard(cursor<672,'AIV 越界')
            enable,seq,tile,base,n,offset,size,pad = raw[cursor:cursor+8]
            _guard(enable==1 and (seq,tile)==pair and base==slot and n==count
                   and offset==done and 0<size<=rows-done and pad==0,
                   'LD 顺序、读槽或子行范围错误')
            done += size
            cursor += 8
        result[pair] = cuts,lo,cursor
        slot += count
    _guard(written==slot and not any(raw[cursor:]),'LD 槽数或非活动核异常')
    return result


def _partition(weights,forced,cores):
    """先最小化最大成本，再最小化成本平方和。平局时优先靠右的最近前驱。"""
    n = len(weights)
    _guard(len(forced)<cores<=n,'强制切点与活动核数不相容')
    if cores==n:
        return tuple(range(n+1))
    sums = [0,*accumulate(weights)]
    lo,hi = max(max(weights),(sums[n]+cores-1)//cores),sums[n]
    while lo<hi:
        mid = (lo+hi)//2
        load = groups = 0
        for i,w in enumerate(weights):
            if i in forced or load+w>mid:
                groups += 1
                load = 0
            load += w
        if groups<cores:
            hi = mid
        else:
            lo = mid+1
    # 从终点反向计算尾段至少需要的核数，用它剪除当前核数下不可能抵达终点的前驱。
    minimum = [n]*(cores+1)
    start = n
    for k in range(cores-1,-1,-1):
        stop = start
        while start and sums[stop]-sums[start-1]<=lo:
            start -= 1
            if start in forced:
                break
        minimum[k] = start
    # 对同一核数，终点向右移动后，最右最优前驱不会左移。
    # 对 i<i'，两条候选费用之差随终点前缀和递增。合法前驱区间也只向右移动。
    legal = [0]
    lowest = 0
    for j in range(1,n+1):
        if j-1 in forced:
            lowest = j-1
        while sums[j]-sums[lowest]>lo:
            lowest += 1
        legal.append(lowest)
    parents = []
    prev = [None]*(n+1)
    prev[0] = 0
    left = right = 0
    for step in range(1,cores+1):
        out = [None]*(n+1)
        parent = [None]*(n+1)
        first = max(left+1,minimum[step])
        last = min(n-cores+step,bisect_right(sums,sums[right]+lo)-1)
        candidate = left
        for j in range(first,last+1):
            best = None
            limit = sums[j]
            if candidate<legal[j]:
                candidate = legal[j]
            for i in range(candidate,j if j<=right else right+1):
                old = prev[i]
                if old is not None:
                    work = limit-sums[i]
                    score = old+work*work
                    if best is None or score<=best:
                        best,candidate = score,i
            out[j] = best
            parent[j] = candidate
        while last>=first and out[last] is None:
            last -= 1
        _guard(last>=first,'没有可行的完整调度')
        left,right,prev = first,last,out
        parents.append(parent)
    points = [n]
    for parent in reversed(parents):
        points.append(parent[points[-1]])
    return points[::-1]


def fast_plan(key,rank,*,allow_idle=False):
    """接收 describe() 的 key，返回本路视图、统一通信行距和去补齐索引。"""
    _guard(type(rank) is int and 0<=rank<8 and type(allow_idle) is bool,'路号或闲核开关错误')
    _guard(isinstance(key,tuple) and len(key)==3,'需要 (cu, ends, raw864)')
    cu,ends,raw = key
    _guard(type(cu) is tuple and type(ends) is tuple and type(raw) is tuple and
           1<=len(ends)<=8 and len(cu)==len(ends)+1 and len(raw)==USED,
           '计划键字段或长度错误')
    _guard(all(type(x) is int for x in cu+ends) and cu[0]==0 and
           (cu[-1]==2048 or (allow_idle and cu==(0,6,390))) and
           all(0<b-a<=e<=525440 and e>=2 for a,b,e in zip(cu,cu[1:],ends)),
           '请求长度或前缀和不合法')
    _guard(all(type(i) is int and 0<=i<2147483648 for i in raw),'metadata 字段不是非负 int32')
    a,b,reqs,relative,trim,tiles,pitch,remap = _local_geometry(cu,rank)
    subends = tuple(ends[i]-skip for i,skip in zip(reqs,trim))
    _guard(min(subends)>=2 and (len(tiles)>=24 or allow_idle),'局部键长度或行簇数不足')
    paths = _read_native(cu,ends,raw)
    meta = [0]*SIZE
    items,weights,forced = [],[],set()
    spill,vec = 0,288
    for req,old,r,idx,size,skip in tiles:
        visible = (ends[req]-skip)//2
        width = (visible+2047)//2048
        path = paths.get((req,old))
        if path is None:
            items.append((r,idx,0,spill))
            weights.append(12*size*width+10*((visible+63)//64))
            continue
        cuts,start,stop = path
        count = len(cuts)+1
        for j in range(start,stop,8):
            meta[vec:vec+8] = [1,r,idx,spill,count,raw[j+5],raw[j+6],0]
            vec += 8
        low = 0
        for high in (*cuts,width):
            if low:
                forced.add(len(items))
            items.append((r,idx,low,spill))
            weights.append(12*size*(high-low)+10*((min(high*2048,visible)-low*2048+63)//64))
            spill += 1
            low = high
    cuts = _partition(weights,forced,min(24,len(items)))
    for core,(i,j) in enumerate(zip(cuts,cuts[1:])):
        stop = (len(reqs),0,0) if j==len(items) else items[j][:3]
        meta[8*core:8*core+8] = [1,*items[i][:3],*stop,items[i][3]]
    view = FastShard(a,b-a,reqs,relative,subends,trim,tuple(e//2 for e in subends),
                     tuple(e%2 for e in subends),max(y-x for x,y in zip(relative,relative[1:])),meta)
    return view,pitch,remap
