"""CPU 合成与旧布局回归。不读取设备，不在测试中写入任何文件。"""
from dataclasses import replace
import unittest

import qli_mixed as m


def fixture(cu,ends):
    # 直接按序列构造 23 个核间边界，强制覆盖请求边界、尾部、首簇与多段 LD。
    tiles = []
    for seq,end in enumerate(ends):
        n = cu[seq+1]-cu[seq]
        for i in range(0,n,4):
            rows = min(4,n-i)
            keys = (end-n+i+rows)//2
            tiles.append((seq,i//4,rows,(keys+2047)//2048))
    size = len(tiles)
    cuts = {(i,0) for i,(_,k,_,_) in enumerate(tiles) if i and not k}
    for i in sorted({0,1,2,63,64,65,size//2,size-1} | {i for i,t in enumerate(tiles) if t[2]<4}):
        if i<size:
            width = tiles[i][-1]
            for col in {1,width//2,width-1}:
                if 0<col<width and len(cuts)<23:
                    cuts.add((i,col))
    for j in range(1,30):
        if len(cuts)==23:
            break
        cuts.add((j*size//30,0))
    assert len(cuts)==23
    pts = [(0,0),*sorted(cuts),(size,0)]
    coord = lambda i,k: (len(ends),0,0) if i==size else (*tiles[i][:2],k)
    meta = [0]*1024
    spill,v = 0,288
    for core,((a,lo),(b,hi)) in enumerate(zip(pts,pts[1:])):
        meta[core*8:core*8+8] = [1,*coord(a,lo),*coord(b,hi),spill]
        spill += bool(lo)
        if hi and (not lo or a!=b):
            seq,idx,rows,_ = tiles[b]
            count = sum(i==b and k>0 for i,k in cuts)+1
            spans = [(0,rows)] if rows==1 else [(0,1),(1,rows-1)]
            for start,num in spans:
                meta[v:v+8] = [1,seq,idx,spill,count,start,num,0]
                v += 8
            spill += 1
    assert v<=672
    return meta


def flattened(meta,cu,offset):
    s2 = [(offset+cu[meta[i+4]]+meta[i+5]*4,meta[i+6]) for i in range(0,192,8) if meta[i+6]]
    ld = [(offset+cu[meta[i+1]]+meta[i+2]*4,*meta[i+4:i+7]) for i in range(288,672,8) if meta[i]]
    return s2,ld


class Mixed(unittest.TestCase):
    def replay(self,cu,ends,idle=False):
        native = fixture(cu,ends)
        native[864:] = [None]*160
        parts = m.record(dict(cu=cu,ends=ends,meta=native),allow_idle=idle)
        source,ld = flattened(native,cu,0)
        split,groups = [],[]
        nonpad = []
        pitch,remap = m.gather_map(parts)
        for p in parts:
            cuts,tasks = flattened(p.meta,p.cu,p.first)
            split.extend(cuts)
            groups.extend(tasks)
            self.assertFalse(any(p.meta[672:]))
            self.assertEqual(len(p.meta),1024)
            if not idle:
                self.assertEqual(sum(p.meta[:192:8]),24)
            nonpad.extend(range(p.first,p.stop))
            nonpad.extend([None]*(pitch-p.rows))
            for i,r in enumerate(p.requests):
                start = ends[r]-cu[r+1]+p.first+p.cu[i]
                self.assertEqual(start,p.ends[i]-(p.cu[i+1]-p.cu[i]))
                self.assertEqual(ends[r]-p.trim[i],p.ends[i])
                self.assertEqual(divmod(p.ends[i],2),(p.keys[i],p.residual[i]))
        self.assertEqual([nonpad[i] for i in remap], list(range(cu[-1])))
        self.assertEqual((split,groups),(source,ld))
        return parts

    def test_mixed(self):
        parts = self.replay([0,6,2048],[131087,130689])
        self.assertEqual([p.rows for p in parts],[254]+[256]*6+[258])
        self.assertEqual(parts[0].requests,(0,1))
        self.assertEqual(parts[0].cu,(0,6,254))
        self.assertEqual(parts[0].max_query_len,248)
        self.assertEqual(parts[0].trim,(0,1794))
        self.assertEqual(parts[-1].requests,(1,))
        self.assertEqual(parts[-1].cu,(0,258))
        self.assertEqual(m.gather_map(parts)[0],258)

    def test_shapes(self):
        for cu,ends in (([0,1,4,15,2048],[211,142,17052,131073]),
                        ([0,6,4096],[131091,131072]),([0,6,3072],[131074,62001]),
                        ([0,2048,3072],[131072,1024]),([0,6,1282],[131074,131072]),
                        ([0,2048],[12258]),([0,2048],[525439])):
            with self.subTest(cu=cu,ends=ends):
                self.replay(cu,ends)
        p = self.replay([0,7,2048],[524287,130688])
        self.assertEqual(p[0].trim[1]%2,1)
        self.assertEqual(p[0].residual[1],1)

    def test_short(self):
        cu,ends = [0,6,390],[131313,131072]
        with self.assertRaises(ValueError):
            m.convert(fixture(cu,ends),cu,ends)
        parts = self.replay(cu,ends,True)
        self.assertTrue(any(sum(p.meta[:192:8])<24 for p in parts))
        self.assertEqual(m.gather_map(parts)[0],52)

    def test_bad_inputs(self):
        cu,ends = [0,6,2048],[131078,131072]
        for c,e in (([1,6,2048],ends),([0,0,2048],ends),(cu,[1,5000]),
                    (cu,[132000,525441]),(cu,[1,2,3]),([0,2048],[True])):
            with self.assertRaises(ValueError):
                m.geometry(c,e)
        native = fixture(cu,ends)
        for i,x in ((1,1),(7,1),(15,10),(191,23),(189,5000),(190,1),(192,1),
                    (288,0),(289,1),(290,3),(291,1),(292,3),(293,2),(294,4),
                    (295,10),(300,10),(302,4),(672,1),(863,True)):
            bad = native.copy()
            bad[i] = x
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.convert(bad,cu,ends)
        for change in (dict(ratio=1),dict(keys=[1,2]),dict(residual=[1,1])):
            with self.assertRaises(ValueError):
                m.record(dict(cu=cu,ends=ends,meta=native,**change))

    def test_semantic_reject(self):
        cu,ends = [0,6,2048],[131078,131072]
        w = fixture(cu,ends)
        ps = m.convert(w,cu,ends)
        for param in (dict(ends=(131078,131072)),dict(requests=(1,0)),dict(trim=(0,2))):
            with self.assertRaises(ValueError):
                m.verify(w,cu,ends,(replace(ps[0],**param),*ps[1:]))
        ps[-1].meta[-1] = 1
        with self.assertRaises(ValueError):
            m.verify(w,cu,ends,ps)
        ps[-1].meta[-1] = 0
        # 仅修改第二段 LD 分界，保持片内区间、读写槽和总行数合法。
        z = ps[0].meta
        z[14] = z[19] = z[14]-1
        m.decode(z,ps[0].cu,ps[0].ends)
        with self.assertRaises(ValueError):
            m.verify(w,cu,ends,ps)
