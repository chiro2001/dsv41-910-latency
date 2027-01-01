"""公开表的正反例。仅使用同目录 CSV 与标准库。"""
import io
import unittest
from unittest.mock import Mock
if __package__:
    from . import chunk_diff as c
else:
    import chunk_diff as c


class ChunkDiff(unittest.TestCase):
    def setUp(self):
        self.a=c.read(c.HERE/'chunk_checks.csv',c.CHECKS)
        self.b=c.read(c.HERE/'chunk_generation.csv',c.OUTPUT)

    def reject(self):
        with self.assertRaises(ValueError):
            c.calculate(self.a,self.b)

    def test_two_orders(self):
        result=c.calculate(self.a[::-1],self.b)
        first=result['observation']
        self.assertEqual((first['stage'],first['first'],first['changed_rows']),('attention_output',128,3840))
        self.assertEqual(first['changed_elements_min'],11338582)
        self.assertEqual((result['position'],result['stages']),(0,['expert_input','mix']))
        self.assertEqual([r['first'] for r in result['indices']],[12,1033,-1])
        self.assertEqual([r['first'] for r in result['sampling']],[131071,131075,131072])
        self.assertEqual([(r['first_output'],r['first_burst']) for r in result['outputs']],[(-1,4),(3,1)])
        self.a[4].update(first=-1,changed_rows=0,changed_elements_min=0,changed_elements_max=0)
        self.assertEqual(c.calculate(self.a,self.b)['observation']['stage'],'expert_input')

    def test_missing_or_duplicate(self):
        last=self.a.pop()
        self.reject()
        self.a.append(self.a[-1])
        self.reject()
        self.a[-1]=last
        self.a[0]['copies']=7
        self.reject()

    def test_wrong_position(self):
        self.a[9]['first']=4  # 抽样间隙
        self.reject()
        self.a[9]['first']=0
        self.a[4]['first']=257  # 剩余位置不足以覆盖差异行
        self.reject()
        self.a[4]['first']=128
        self.a[0]['first']=0
        self.reject()

    def test_invalid_range(self):
        self.a[14]['changed_elements_max']=0
        self.reject()
        self.a[14]['changed_elements_max']=self.a[14]['elements']+1
        self.reject()

    def test_generation(self):
        self.b[1]['first_output']=0
        self.reject()
        self.b[1]['first_output']=3
        self.b[1]['first_burst']=-1
        self.reject()
        self.b[1]['first_burst']=1
        self.b[1]['accepted_2048']=1
        self.reject()

    def test_non_numeric(self):
        mock=Mock()
        mock.open.return_value=io.StringIO('n\n=1+1\n')
        with self.assertRaises(ValueError):
            c.read(mock,['n'])


if __name__=='__main__':
    unittest.main()
