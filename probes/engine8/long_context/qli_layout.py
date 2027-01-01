"""A3 C2 单会话、32 个查询头、Top512、右下因果。输入和输出均为 CPU 整数。"""
from dataclasses import dataclass
from itertools import accumulate

FULL, LOCAL, LANES = 2048, 256, 8
STEP, BLOCK = 4, 2048
CUBES, VECTORS = 24, 48
BASE, USED, SIZE = 36 * 8, (36 + 72) * 8, 1024


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def geometry(end, first, rows):
    need(all(type(i) is int for i in (end, first, rows)), '长度与偏移必须是整数')
    need(FULL <= end <= 525440 and rows in (FULL, LOCAL)
         and 0 <= first <= FULL-rows and first % rows == 0, '不支持的查询范围')
    # 每个四行簇使用其最后一行的因果可见长度。end 是整批的未压缩终点。
    return tuple((end-FULL + first + offset + STEP) // 2 for offset in range(0, rows, STEP))


@dataclass(frozen=True)
class Plan:
    visible: tuple  # 每个四行簇的压缩键数
    edges: tuple    # 每簇的 S2 块半开区间端点（包含 0 与尾端）
    groups: tuple   # LD 内按原生顺序的 (开始行, 行数)
    loads: tuple    # 逐 AIC 负载，仅用于诊断

    def signature(self):
        return tuple(zip(self.visible, self.edges, self.groups))


def _weight(keys, lo, hi):
    # 整块 128 行 × 2048 列，尾部按 64 列向上取整。只影响负载均衡。
    return 48 * (hi-lo) + 10 * ((min(hi*BLOCK, keys) - lo*BLOCK + 63)//64)


def _active(values, base, total, limit):
    result = []
    for i in range(total):
        entry = tuple(values[base+8*i:base+8*(i+1)])
        if entry[0] == 1:
            need(i == len(result) and i < limit, '活动核存在空洞或超过物理核数')
            result.append(entry)
        else:
            need(not any(entry), '禁用核存在非零字段或使能位异常')
    return result


def decode(meta, end, first=0, rows=FULL):
    """从实际核区间重演写槽和读槽，恢复每一簇的分片顺序。只读取前 864 字。"""
    visible = geometry(end, first, rows)
    need(isinstance(meta, (tuple,list)) and len(meta) == SIZE, 'metadata 长度须为 1024')
    need(all(type(x) is int and 0 <= x < 2**31 for x in meta[:USED]), '有效字段超出非负 int32')
    li = _active(meta, 0, 36, CUBES)
    ld = _active(meta, BASE, 72, VECTORS)
    need(len(li) == CUBES, '该协议需要 24 个活动 AIC')
    count = len(visible)
    widths = [(k + BLOCK-1)//BLOCK for k in visible]
    edges = [[0] for _ in range(count)]
    slots = [[] for _ in range(count)]
    loads = []

    def cursor(point):
        b, i, k = point
        if point == (1, 0, 0):
            return count, 0
        need(b == 0 and i < count and k < widths[i], '非法行或 S2 块坐标')
        return i, k

    previous = (0,0,0)
    written = 0
    for core, entry in enumerate(li):
        start, stop, base = entry[1:4], entry[4:7], entry[7]
        need(start == previous, f'AIC {core} 区间存在空洞或重叠')
        a, lo = cursor(start)
        b, hi = cursor(stop)
        need((a,lo) < (b,hi), f'AIC {core} 负载为空或逆序')
        need(base == written, f'AIC {core} 首个 LD 槽未按写入顺序分配')
        load = 0
        for i in range(a,b+int(hi>0)):
            left = lo if i == a else 0
            right = hi if i == b else widths[i]
            need(edges[i][-1] == left < right <= widths[i], '同一簇内分片丢失或多写')
            edges[i].append(right)
            load += _weight(visible[i],left,right)
            if left or right < widths[i]:
                slots[i].append(written)
                written += 1
        need(written - base <= 2 and written <= 2*CUBES, 'LD 槽越界')
        previous = stop
        loads.append(load)
    need(previous == (1,0,0), '未走完整个查询范围')
    groups = [[] for _ in range(count)]
    next_row = [0]*count
    last = -1
    for vector, (_,bn,i,base,n,begin,length,pad) in enumerate(ld):
        need(bn == 0 and last <= i < count and pad == 0, f'AIV {vector} 行簇或保留字异常')
        need(2 <= n == len(slots[i]) and slots[i] == list(range(base,base+n)),
             f'AIV {vector} 归并槽数或顺序错误')
        need(begin == next_row[i] and 0 < length <= STEP-begin, f'AIV {vector} 行段非法')
        groups[i].append((begin,length))
        next_row[i] += length
        last = i
    for i, width in enumerate(widths):
        need(edges[i][-1] == width, '未覆盖所有 S2 块')
        need(next_row[i] == (STEP if slots[i] else 0), f'第 {i} 簇的 LD 行覆盖不全')
    return Plan(visible, tuple(map(tuple,edges)), tuple(map(tuple,groups)), tuple(loads))


def record(row):
    """校验采集描述并解析。first 相对全批首行，keys 为本片末行可见的压缩键数。"""
    need(isinstance(row,dict) and all(type(row.get(k)) is int for k in
         ('end','first','rows','ratio','keys','residual')) and 'meta' in row, '缺少记录字段')
    end, first, rows = row['end'],row['first'],row['rows']
    need(row['ratio'] == 2 and divmod(end-FULL+first+rows,2) == (row['keys'],row['residual']),
         '压缩键数或余数与片位置不同')
    return decode(row['meta'],end,first,rows)


def partition(weights, forced, cores=CUBES):
    """固定所有跨核 S2 切点。先二分最小可行的单核上界，再最小化该上界下的平方和。"""
    n = len(weights)
    need(0 < cores <= n and all(w > 0 for w in weights)
         and all(0 < i < n for i in forced) and len(forced)<cores, '无法保留指定的分片')
    prefix = [0, *accumulate(weights)]
    def needed(cap):
        groups = 1
        current = 0
        for i,w in enumerate(weights):
            if i in forced or current+w > cap:
                groups += 1
                current = 0
            current += w
        return groups
    lo, hi = max(max(weights), (prefix[-1]+cores-1)//cores), prefix[-1]
    while lo < hi:
        mid = (lo+hi)//2
        if needed(mid) <= cores:
            hi = mid
        else:
            lo = mid+1
    # predecessors[j] 枚举不跨越强制边界的最后一个分组，按合法负载截断。
    predecessors = [[] for _ in range(n+1)]
    for j in range(1,n+1):
        for i in range(j-1,-1,-1):
            weight = prefix[j]-prefix[i]
            if weight > lo:
                break
            predecessors[j].append((i,weight*weight))
            if i in forced:
                break
    previous = {0:0}
    parents = []
    for k in range(1,cores+1):
        nxt, parent = {}, {}
        for j in range(k,n-cores+k+1):
            for i,price in predecessors[j]:
                if i not in previous:
                    continue
                cost = previous[i] + price
                if j not in nxt or cost < nxt[j]:
                    nxt[j],parent[j] = cost,i
        parents.append(parent)
        previous = nxt
    need(n in previous, '无法用规定核数完整覆盖')
    cuts = [n]
    for step in reversed(parents):
        cuts.append(step[cuts[-1]])
    return tuple(reversed(cuts))


def _assemble(visible, edges, groups):
    items, weights, forced = [], [], set()
    vec = []
    # 一个分片是不可再拆的工作单元。只允许在两个不同簇之间新增核边界。
    spill = 0
    for i, (keys, path, spans) in enumerate(zip(visible,edges,groups,strict=True)):
        n = len(path)-1
        for begin,length in spans:
            vec.append([1,0,i,spill,n,begin,length,0])
        for left,right in zip(path,path[1:]):
            if left:
                forced.add(len(items))
            items.append((i,left,spill))
            weights.append(_weight(keys,left,right))
            spill += int(n>1)
    need(len(vec)<=VECTORS and spill<=2*CUBES, '局部 LD 空间不足')
    cuts = partition(weights, forced)
    words = [0]*SIZE
    for core,(a,b) in enumerate(zip(cuts,cuts[1:])):
        i,k,slot = items[a]
        stop = (1,0,0) if b == len(items) else (0,*items[b][:2])
        words[8*core:8*core+8] = [1,0,i,k,*stop,slot]
    for j,entry in enumerate(vec):
        words[BASE+8*j:BASE+8*j+8] = entry
    return words


def verify(native, end, parts):
    """重读八片，逐簇核对可见长度、每个切点和 LD 每个子行段的原始顺序。"""
    source = decode(native,end)
    need(isinstance(parts,(tuple,list)) and len(parts)==LANES, '必须有八个分片')
    joined = []
    for rank, words in enumerate(parts):
        part = decode(words,end,rank*LOCAL,LOCAL)
        need(not any(words[USED:]), '导出 tail 必须清零')
        joined.extend(part.signature())
    expected = source.signature()
    need(len(joined)==len(expected), '全批总行数错误')
    for i,(actual, original) in enumerate(zip(joined,expected)):
        need(actual==original, f'原批第 {i} 簇的可见长度、S2 切点或 LD 次序变化')


def convert(native, end):
    """将实际全批记录转换为 8 份独立的 1024 字列表，按 TP 路号排序。"""
    plan = decode(native,end)
    result = []
    for rank in range(LANES):
        i = rank * (LOCAL//STEP)
        indices = slice(i, i+LOCAL//STEP)
        result.append(_assemble(plan.visible[indices], plan.edges[indices], plan.groups[indices]))
    verify(native,end,result)
    return result
