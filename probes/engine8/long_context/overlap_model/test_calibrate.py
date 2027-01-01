from unittest import TestCase
from .calibrate import read,select,fit,summary


class Calibration(TestCase):
    def test_shapes(self):
        a=select(read('windows.csv'))
        b=select(read('costs.csv'))
        for k,rows in a.items():
            self.assertEqual(len(fit(*k,rows,b[k])),k[1]//2048-2)
            for field,value in [('gap',-1),('layer',3),('a','nan'),('cut_us',45)]:
                with self.subTest(field=field),self.assertRaises(ValueError):
                    fit(*k,[dict(rows[0],**{field:value}),*rows[1:]],b[k])
            with self.assertRaises(ValueError):fit(*k,rows,b[k][:-1])

    def test_competition(self):
        rows=list(summary(2,5,100))
        for r in rows:
            self.assertLess(r[8],0)
            self.assertAlmostEqual(r[8],-(100*r[4]+5*r[5])/1e6)
