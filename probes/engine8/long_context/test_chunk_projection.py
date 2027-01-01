import unittest
from chunk_projection import report, STAGES


def clean():
    return [dict(run=1,split_ar=0,path='split',stage=s,copies=8,type='bfloat16',
                 elements=4096*5120,changed_copies=0,first_min=-1,first_max=-1,last_min=-1,last_max=-1,
                 rows_min=0,rows_max=0,elements_min=0,elements_max=0,
                 max_abs=0,rel_l2_max=0,new_rows_max=0)for s in STAGES]


class TestProjection(unittest.TestCase):
    def test_boundary(self):
        rows=clean()
        self.assertEqual(list(report(rows))[0][3],'none')
        rows[9].update(changed_copies=8,first_min=128,first_max=128,last_min=3967,last_max=3967,rows_min=3840,rows_max=3840,
                       elements_min=4000,elements_max=4500,max_abs=.125,rel_l2_max=.001,new_rows_max=3840)
        self.assertEqual(list(report(rows))[0][3:7],('ar_out',0,3840,3840))
        self.assertEqual(list(report(rows))[0][-4:],(768,256,0,128))
        rows[8].update(changed_copies=1,first_max=0,last_max=1,rows_max=2,elements_max=2)
        self.assertEqual(list(report(rows))[0][3],'ar_in')

    def test_reject(self):
        for key,value in [('first_max',0),('changed_copies',8),('copies',7),('elements',4096),
                          ('max_abs','NaN'),('new_rows_max',1),('rows_min',-1),('stage','missing')]:
            rows=clean()
            rows[9][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):list(report(rows))
        with self.assertRaises(ValueError):list(report(clean()[:-1]))
