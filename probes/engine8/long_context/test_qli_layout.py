"""纯 CPU 构造合法 LI/LD 记录及定向损坏样例，不使用设备日志生成测试数据。"""
from itertools import combinations
import random
import unittest
import qli_layout as l


def fixture(end=524288, inside=None):
    # 直接以核起止坐标生成，独立于布局生成器和动态规划。
    if inside is None:
        inside = [(0, 2),(0, 3),(0, 5),(0, 10),(63,20),(64,1),(127,50),
                  (200,41),(200,70),(201,4),(260,33),(510,52),(511,49)]
    points = list(inside)
    for k in range(1,512):
        if len(points) == 23:
            break
        i = (k*21)%512
        if i and (i,0) not in points:
            points.append((i,0))
    points = [(0,0), *sorted(points),(512,0)]
    result = [0]*1024
    spill = 0
    vec = 288
    for j,((i,k),(b,h)) in enumerate(zip(points, points[1:])):
        stop = (1,0,0) if b == 512 else (0,b,h)
        result[8*j:8*j+8] = [1,0,i,k,*stop,spill]
        if k:
            spill += 1
        if h and not (i==b and k):
            pieces = 1+sum(x==b and y>0 for x,y in points)
            for offset,size in ((0,2),(2,1),(3,1)):
                result[vec:vec+8] = [1,0,b,spill,pieces,offset,size,0]
                vec += 8
            spill += 1
    return result


class Tests(unittest.TestCase):
    def test_mix(self):
        for end in (524287,524288):
            native = fixture(end)
            # 模拟未定义尾部，禁止原样外发。解析器不得使用尾部作布局判断。
            native[864:] = [None]*160
            parts = l.convert(native,end)
            l.verify(native,end,parts)
            self.assertEqual(len(parts),8)
            for rank, w in enumerate(parts):
                self.assertEqual(len(w),1024)
                self.assertEqual(w[864:],[0]*160)
                self.assertFalse(any(w[192:288]+w[672:864]))
                part = l.decode(w,end,rank*256,256)
                self.assertEqual(len(part.loads),24)
                self.assertEqual(part.visible[-1], (end-2048+256*(rank+1))//2)
            first = l.decode(parts[0],end,0,256)
            self.assertEqual(first.edges[0],(0,2,3,5,10,128))
            self.assertEqual(first.groups[0],((0,2),(2,1),(3,1)))
            self.assertEqual(l.decode(parts[1],end,256,256).edges[0][1],1)

    def test_no_ld(self):
        for end in (2048,2049,8192,16385,20480):
            native = fixture(end,[])
            parts = l.convert(native,end)
            self.assertTrue(all(not any(w[288:]) for w in parts))
            self.assertEqual(sum(len(l.decode(p,end,rank*256,256).edges)
                                 for rank,p in enumerate(parts)),512)

    def test_record(self):
        row = dict(end=524287, first=0, rows=2048, ratio=2, keys=262143, residual=1, meta=fixture())
        self.assertEqual(l.record(row).visible[-1],262143)
        for key, x in [('ratio',1), ('first',256),('rows',256),('keys',262144),
                       ('residual',0), ('rows',2048.0),('end',1)]:
            with self.subTest(k=key),self.assertRaises(ValueError):
                l.record(dict(row, **{key:x}))

    def test_bad_inputs(self):
        original = fixture()
        for i,x in ((0,0),(1,1),(7,1),(8,0),(10,5),(11,3),(12,1),(15,0),
                    (24*8,1),(288,0),(289,1),(290,12),(291,2),(292,4),(293,1),
                    (294,0),(295,1),(298,3),(300,6),(301,1),(302,4),
                    (288+48*8,1),(863,1),(5,False),(111,-1),(113,2**31)):
            bad = original.copy()
            bad[i] = x
            with self.subTest(field=i), self.assertRaises(ValueError):
                l.convert(bad,524288)
        for short in ([],original[:-1],original+[0]):
            with self.assertRaises(ValueError):
                l.convert(short,524288)
        for end in (2047,525441,1.0,False):
            with self.assertRaises(ValueError):
                l.convert(original,end)
        # 一个合法核间边界不能跑到该簇可见宽度之外。
        with self.assertRaises(ValueError):
            l.convert(original,2048)

    def test_semantic_reject(self):
        a = fixture()
        parts = l.convert(a,524288)
        # 这里改变切点同时修改前后两核，单片几何自洽，跨片还原必须拒绝。
        parts[0][6] = parts[0][11] = 1
        l.decode(parts[0],524288,0,256)
        with self.assertRaises(ValueError):
            l.verify(a,524288,parts)
        parts = l.convert(a,524288)
        # 完整覆盖行 0..3，但改变同一分片内 LD 行分配。
        parts[0][294], parts[0][301], parts[0][302] = 1,1,2
        l.decode(parts[0],524288,0,256)
        with self.assertRaises(ValueError):
            l.verify(a,524288,parts)
        with self.assertRaises(ValueError):
            l.verify(a,524288,parts[:-1])

    def test_balance_exhaustive(self):
        randomizer = random.Random(1017)
        for _ in range(100):
            n = randomizer.randint(4,11)
            k = randomizer.randint(2,n)
            w = [randomizer.randint(1,12) for _ in range(n)]
            forced = set(randomizer.sample(range(1,n),randomizer.randrange(k)))
            def metric(cuts):
                loads = [sum(w[i:j]) for i,j in zip(cuts,cuts[1:])]
                return max(loads),sum(x*x for x in loads)
            valid = [(0,*x,n) for x in combinations(range(1,n),k-1) if forced.issubset(x)]
            actual = l.partition(w,forced,k)
            self.assertIn(actual, valid)
            self.assertEqual(metric(actual),min(map(metric,valid)))


if __name__ == '__main__':
    unittest.main()
