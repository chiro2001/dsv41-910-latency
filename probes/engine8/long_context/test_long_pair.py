from unittest import TestCase
from long_pair import compare,proof
from test_compact_compare import data


class Dynamic(TestCase):
    def setUp(self):
        self.runs=[]
        self.requests=[]
        for idx,r in enumerate(x for x in data()if x['candidate']!='graph'):
            active=r['candidate']=='joint'
            self.runs.append(dict(r,case=8+idx,input=524288,memory_ref=3073,
                         observed=49,ceiling=525440,used_max=524400,qslis=196,
                         exit_elements=49*250908,different=0,plans=512*active,reused=1024*active,
                         shards=1536*active,mixed=3*50*active,replays=49*active))
            self.requests.extend([
                dict(run=1,case=8+idx,position=1,ttft_ms=9000,first_second_ms=40,decode_ms=66*255,bursts=58),
                dict(run=1,case=8+idx,position=2,ttft_ms=22000,first_second_ms=0,decode_ms=7*255,bursts=59)])
            self.runs[-1]['elapsed_s']*=3

    def test_pair(self):
        r=list(compare(self.runs,self.requests))
        self.assertEqual(r[1][6:9],(1.25,1.25,1.25))
        self.assertEqual(r[0][10:13],(15500,22000,66))
        proof(dict(self.runs[0],sessions=8,memory_ref=3069,used_max=524553))

    def test_bad(self):
        for k,v in [('case',4),('memory_ref',3069),('qslis',195),('different',1),
                    ('ceiling',133120),('used_max',524287),('used_max',524554),('observed',48),('replays',48),
                    ('mixed',140),('plans',511),('exit_elements',0),('mode','check')]:
            bad=[self.runs[0],dict(self.runs[1],**{k:v}),*self.runs[2:]]
            with self.subTest(k=k),self.assertRaises(ValueError):
                list(compare(bad,self.requests))
