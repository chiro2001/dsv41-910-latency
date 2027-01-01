from unittest import TestCase
from prefill_windows import validate, PAIRS
from test_prefill_edges import fixture


def windows():
    for n in (8192,131072,524288):
        frames=n//2048-1
        for a,b in PAIRS:
            row=dict(input=n,begin=a,end=b,frames=frames)
            for clock in ('device','host'):
                for measure in ('min','median','max','sum'):
                    row[f'{clock}_{measure}_ms']=.01*(frames if measure=='sum' else 1)
            yield row


class TestWindows(TestCase):
    def test_ok(self):
        self.assertTrue(validate(list(fixture()),list(windows())))

    def test_reject(self):
        for key,v in [('frames',4),('begin','unknown'),('host_min_ms',.2),
                      ('device_median_ms',-1),('host_sum_ms',1),('device_max_ms','nan')]:
            data=list(windows())
            data[0][key]=v
            with self.subTest(k=key),self.assertRaises(ValueError):validate(list(fixture()),data)
        with self.assertRaises(ValueError):validate(list(fixture()),list(windows())[:-1])
