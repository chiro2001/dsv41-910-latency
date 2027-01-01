from copy import deepcopy
import unittest

from qli_compare import compare, load, validate


class IndexTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load('qli_order.csv')
        cls.native=load('native_calls.csv')

    def test_timing(self):
        data=list(compare(self.rows,self.native))
        self.assertEqual(len(data),6)
        for i in (0,3):
            first=data[i]
            self.assertEqual(first[5],1.)
            self.assertEqual([r[2]for r in data[i:i+3]],['baseline','query','local'])
            self.assertAlmostEqual(first[3]*first[4],first[1]*256,places=3)

    def test_faults(self):
        for key,value in [('packet_words','0'),('mixed','0'),('sorted_rows','192'),
                          ('period','-1'),('mode','check'),('accepted','0'),('free_mib','1023'),
                          ('common_ms','99999'),('first_ttft_ms','nan'),('elapsed_s','0')]:
            rows=deepcopy(self.rows)
            self.assertEqual(rows[-3]['arm'],'local')
            rows[-3][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate(rows,self.native)

    def test_missing_control(self):
        with self.assertRaises(ValueError):
            validate(self.rows[1:],self.native)
