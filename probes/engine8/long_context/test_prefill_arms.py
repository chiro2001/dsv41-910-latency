import unittest

from prefill_arms import compare,load


class ArmTest(unittest.TestCase):
    def setUp(self):
        self.rows=load('prefill_pairs.csv')
        self.ref=load('native_calls.csv')

    def test_skip_warmup(self):
        original=list(compare(self.rows,self.ref))
        self.assertEqual([r[0]for r in original],['baseline','query','finalize','both'])
        for row in self.rows:
            if row['period']=='-1':
                row.update(elapsed_s='2', max_ttft_ms='1000', max_decode_s='1')
        self.assertEqual(original,list(compare(self.rows,self.ref)))

    def test_reject_invalid(self):
        for field,value in [('mode','check'),('case',1),('index_parts',1),('free_mib',500),
                            ('tp_calls',0),('max_decode_s','inf'),('accepted',0)]:
            mod=[*self.rows]
            mod[-1]=dict(mod[-1],**{field:value})
            with self.subTest(field=field),self.assertRaises(ValueError):
                list(compare(mod,self.ref))
