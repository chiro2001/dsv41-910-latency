import random
import unittest

import qli_layout as layout
import qli_mixed as mixed
from qli_fast import _partition, fast_plan
from test_qli_mixed import fixture

FIELDS = ('first','stop','rows','cu','ends','requests','trim','keys','residual','max_query_len','meta')


def capture(cu=(0,6,2048),ends=(131078,131071)):
    return cu,ends,tuple(fixture(cu,ends)[:864])


class Plans(unittest.TestCase):
    def test_balance(self):
        rnd = random.Random(3101)
        for _ in range(1500):
            n = rnd.randint(5,90)
            k = rnd.randint(1,min(24,n))
            cap = rnd.choice([1,4,64,50000])
            weights = [rnd.randint(1,cap) for _ in range(n)]
            forced = set(rnd.sample(range(1,n),rnd.randrange(k)))
            self.assertEqual(tuple(_partition(weights,forced,k)),layout.partition(weights,forced,k))

    def test_shapes(self):
        for cu,ends in (((0,6,2048),(131078,2042)),((0,2048),(131071,)),
                        ((0,1,5,2048),(2,4095,524287)),((0,10,16,1048,2048),(40000,6781,5502,8801)),
                        ((0,3,15,24,255,256,511,1793,2048),(10,23,11,8000,1210,1800,4022,524288)),
                        ((0,6,390),(131313,131072))):
            key = capture(cu,ends)
            idle = cu[-1]==390
            parts = mixed.convert(key[2]+(0,)*160,cu,ends,allow_idle=idle)
            pitch,remap = mixed.gather_map(parts)
            for rank,want in enumerate(parts):
                got,p,m = fast_plan(key,rank,allow_idle=idle)
                self.assertEqual((p,m),(pitch,remap))
                for field in FIELDS:
                    self.assertEqual(getattr(got,field),getattr(want,field),field)
                got.meta[0] = 0
                self.assertEqual(fast_plan(key,rank,allow_idle=idle)[0].meta[0],1)

    def test_reject(self):
        cu,ends,raw = capture()
        for bad in (None,(cu,ends),(tuple([0,2048]),ends,raw),(cu,ends,raw[:-1]),(cu,ends,raw+(0,)),
                    (cu,ends,list(raw)),(cu,(False,131071),raw),((0,0,2048),ends,raw),((0,6,2047),ends,raw),
                    ((0,6,2048),(5,2042),raw),((0,6,2048),(525441,2042),raw),
                    ((0,6,2048),(131078,2042),raw),capture((0,6,390),(131313,131072))):
            with self.assertRaises(ValueError):
                fast_plan(bad,7)
        for rank in (8,-1,1.0,False):
            with self.assertRaises(ValueError):
                fast_plan((cu,ends,raw),rank)
        # 即使损坏位置只影响另外一路，也必须在本路验证时拒绝。
        for i,v in ((0,0),(1,1),(4,10),(5,2222),(6,888),(7,1),(8,2),(11,0),(12,1),(15,99),
                    (190,666),(191,0),(192,1),(250,-1),(287,1),(288,0),(289,1),(290,50),(291,2),
                    (292,13),(293,1),(294,10),(295,1),(671,1),(672,1),(862,True),(863,2**31)):
            bad = raw[:i]+(v,)+raw[i+1:]
            self.assertNotEqual(bad[i],raw[i]) if v is not True else None
            with self.subTest(word=i),self.assertRaises(ValueError):
                fast_plan((cu,ends,bad),7)
