from unittest import TestCase

from front_compare import ARMS, compare, read


class FrontTests(TestCase):
    def setUp(self):
        self.rows=read('front_runs.csv')
        self.requests=read('front_requests.csv')

    def test_directions(self):
        output=list(compare(self.rows,self.requests))
        self.assertEqual([r[0]for r in output],['baseline',*ARMS])
        self.assertEqual(output[0][3:6],(1,1,1))
        self.assertEqual(output[1][6:9],(0,0,0))
        for row in output:
            self.assertAlmostEqual(row[1]*row[2],512,places=4)
            self.assertAlmostEqual(row[8],output[1][1]-row[1],places=5)

    def test_coverage(self):
        for i,key,value in [(0,'issued',1),(2,'issued',127),(3,'gathers',2540),
                            (4,'terminal',19),(4,'mixed',193),(4,'run',5),
                            (1,'mode','check'),(0,'sessions',4),(0,'elapsed_s','inf')]:
            rows=[r.copy() for r in self.rows]
            rows[i][key]=value
            with self.subTest(field=key),self.assertRaises(ValueError):
                list(compare(rows,self.requests))
        with self.assertRaises(ValueError):list(compare(self.rows,self.requests[1:]))
