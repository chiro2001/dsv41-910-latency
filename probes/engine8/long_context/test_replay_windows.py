import unittest
from replay_windows import summarize


def fixture():
    for i in range(1,5):
        row=dict(input=8192,sessions=1,chunk=i,prefill_rows=2048,decode_rows=0,prefill_reqs=1,
                 decode_reqs=0,path='skip',valid=0,physical=0,written=2048,head_route='A2A',
                 tail_route='-',detail=0,sampled=8,host_head_us=87000,host_tail_us=930,
                 frame_us=90000,head_us=89000,tail_us=1000,cache_us=900,late_us='',
                 before_late_us='',after_late_us='')
        if i==2:
            row.update(detail=1,head_us=110000,frame_us=111000)
        if i==3:
            for k in ('frame','head','tail','cache'):row[k+'_us']=''
            row['sampled']=0
        if i==4:
            row.update(path='compact',valid=128,physical=128,tail_route='MC2',tail_us=111000,
                       frame_us=200000,late_us=109000,before_late_us=1500,after_late_us=500)
        yield row


class TestReplayWindows(unittest.TestCase):
    def test_nested(self):
        skipped,compact=list(summarize(fixture()))
        self.assertEqual(skipped[9:12],(3,1,1))
        self.assertEqual(skipped[14:17],(90.,89.,1.))
        self.assertEqual(compact[14:],(200.,89.,111.,.9,109.,1.5,.5))

    def test_invalid(self):
        for key,bad in [('frame_us',210000),('cache_us',2000),('late_us',''),
                        ('valid',129),('sampled',7),('chunk',3),('prefill_rows',2047),
                        ('head_us','nan'),('detail',3)]:
            table=list(fixture())
            table[-1][key]=bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                list(summarize(table))
        with self.assertRaises(ValueError):
            list(summarize(list(fixture())[:-1]))
