from unittest import TestCase
from compact_latency import aggregate, p95
from test_compact_compare import data


class TestLatency(TestCase):
    def setUp(self):
        self.runs=list(data())
        self.requests=[]
        for r in self.runs:
            self.requests.extend([
                dict(run=1,case=r['case'],position=1,ttft_ms=9000,first_second_ms=91,
                     decode_ms=66*255,bursts=58),
                dict(run=1,case=r['case'],position=2,ttft_ms=22000,first_second_ms=0,
                     decode_ms=7*255,bursts=59)])
            r['elapsed_s']+=2

    def test_ranks(self):
        self.assertEqual(p95(range(20)),18)
        rows=list(aggregate(self.runs,self.requests))
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[2],(1,2,'joint',4,15500,22000,66,91,1,1,1))

    def test_refuse(self):
        for k,v in [('ttft_ms',8990),('decode_ms',17500),('first_second_ms',-1),
                    ('bursts',59),('case',9),('position',2),('ttft_ms','nan')]:
            with self.subTest(k=k),self.assertRaises(ValueError):
                list(aggregate(self.runs,[dict(self.requests[0],**{k:v}),*self.requests[1:]]))
        with self.assertRaises(ValueError):
            list(aggregate(self.runs,self.requests+[dict(self.requests[0],case=99)]))
