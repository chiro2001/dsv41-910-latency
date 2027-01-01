from unittest import TestCase
from .results import compare, coverage, cross, read


class Summary(TestCase):
    def test_table(self):
        coverage(read('same.csv'))
        cross(read('cross.csv'))
        rows=list(compare(read('segments.csv')))
        self.assertEqual([r[0] for r in rows],[2048,2048,4096,4096])
        self.assertTrue(all(r[-3]==16 for r in rows))

    def test_reject(self):
        for name,key,value,fn in [('same','different','1',coverage),('same','elements','100',coverage),
                                  ('cross','path','new',cross),('segments','workers','7',compare),
                                  ('segments','arm','A',compare),('segments','wall_us','nan',compare)]:
            rows=read(name+'.csv')
            rows[1][key]=value
            with self.subTest(name=name,key=key),self.assertRaises(ValueError):
                list(fn(rows))
