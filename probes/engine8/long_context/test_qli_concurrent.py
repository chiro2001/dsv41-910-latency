import unittest

from qli_concurrent import evaluate, load


class TestConcurrent(unittest.TestCase):
    def setUp(self):
        self.rows=load('qli_pairs.csv')
        self.native=load('native_calls.csv')

    def evaluate(self):
        return list(evaluate(self.rows,self.native))

    def test_no_check(self):
        actual=self.evaluate()
        self.rows[1]['elapsed_s']=self.rows[0]['elapsed_s']
        for k in ('ttft_1_ms','ttft_2_ms','decode_1_s','decode_2_s','common_s'):
            self.rows[1][k]=self.rows[0][k]
        self.assertEqual(actual,self.evaluate())

    def test_fail_closed(self):
        for field,value in [('input','8192'),('mode','check'),('calls','384'),('accepted','406'),
                            ('mixed','189'),('decode_1_s','nan'),('common_s','-32'),('free_mib','1023')]:
            with self.subTest(field=field):
                old=self.rows[4][field]
                self.rows[4][field]=value
                with self.assertRaises(ValueError):
                    self.evaluate()
                self.rows[4][field]=old
