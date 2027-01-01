from unittest import TestCase
from compact_compare import compare


def data(b=2):
    arms=['graph','joint'] if b==2 else ['joint']
    for j,k in enumerate(['baseline',*arms,*reversed(arms),'baseline'],11 if b==2 else 7):
        active=k!='baseline'
        yield dict(run=1,case=j,sessions=b,candidate=k,mode='on' if active else 'control',
            replays=(64 if b==2 else 147)*active,shards=3*64*b*(k=='joint'),mixed=3*51*b*(k=='joint'),
            elapsed_s=24.0 if active else 30.0,ttft_min_ms=9000,ttft_max_ms=22000,
            tpot_min_ms=7,tpot_max_ms=66,common_ms=100,intervals=115,
            gap_median_ms=94,gap_p95_ms=200,gap_max_ms=280,drafts=109,proposed=545,
            verified=545,accepted=400,peak_ratio=1.005,free_mib=1540)


class Tests(TestCase):
    def test_both(self):
        rows=list(data())+[dict(v,run=2)for v in data(4)]
        result=list(compare(rows))
        self.assertEqual([r[1:3]for r in result],[(2,'graph'),(2,'joint'),(4,'joint')])
        self.assertEqual(result[0][5:9],(1.25,1.25,1.25,6))

    def test_failures(self):
        for k,v in [('case',3),('candidate','graph'),('mode','check'),('replays',63),
                    ('shards',0),('mixed',2),('accepted',1),('ttft_max_ms','NaN'),
                    ('peak_ratio',1.021),('free_mib',1023)]:
            rows=list(data())
            rows[2][k]=v
            with self.subTest(field=k),self.assertRaises(ValueError):list(compare(rows))
        with self.assertRaises(ValueError):list(compare(list(data())[:-1]))
