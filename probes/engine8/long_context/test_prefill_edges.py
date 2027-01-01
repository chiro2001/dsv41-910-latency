from unittest import TestCase
from prefill_edges import report, STAGES


def fixture():
    for n in (8192,131072,524288):
        for c in ('device','host'):
            t=10 if c=='device' else 11
            yield dict(input=n,clock=c,frames=n//2048,with_spec=1,native_ttft_ms=1000,
                       trace_ttft_ms=1100,total_ms=10*t,**{s+'_ms':t for s in STAGES})


class TestEdges(TestCase):
    def test_domains(self):
        out=list(report(list(fixture())))
        self.assertEqual(out[0],(8192,'device',4,1.1,2.5,22.5,90,10,10))
        self.assertEqual(out[1][4:6],(2.75,24.75))

    def test_reject(self):
        for k,bad in [('frames',5),('with_spec',0),('clock','device'),('gap_ms',-1),
                      ('total_ms',109),('body_ms','nan'),('native_ttft_ms',1010)]:
            rows=list(fixture())
            rows[1][k]=bad
            with self.subTest(k=k),self.assertRaises(ValueError):list(report(rows))
        with self.assertRaises(ValueError):list(report(list(fixture())[:-2]))
