from unittest import TestCase

from session_windows import windows,divide,read


class Windows(TestCase):
    def setUp(self):
        self.row = dict(elapsed_s=1,common_ms=50)
        self.req = [dict(position=1,ttft_ms=300,decode_ms=550),
                    dict(position=2,ttft_ms=780,decode_ms=195)]

    def test_overlap(self):
        self.assertEqual(divide(self.row,self.req,500), (300,500,0,50,145,5,1000))
        self.req[0]['decode_ms'] = 250
        self.assertEqual(divide(dict(self.row,common_ms=0),self.req,500),
                         (300,250,250,0,195,5,1000))

    def test_bounds(self):
        for gap in (-1,100,510,600,float('nan')):
            with self.assertRaises(ValueError):
                divide(self.row,self.req,gap)

    def test_paired_clocks(self):
        points = read('first_windows.csv')
        rows = list(windows(points))
        self.assertEqual(len(rows),4)
        for r in rows:
            self.assertAlmostEqual(sum(r[3:-1]),r[-1],places=5)
        for invalid in (points[:-1],points + points[:1]):
            with self.assertRaises(ValueError):
                list(windows(invalid))
