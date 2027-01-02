import unittest
from dataclasses import replace

from side_limits import INDEX, MHC, evaluate, read, windows


class SideTest(unittest.TestCase):
    def setUp(self):
        self.points = list(windows())
        self.edges = list(read('side_limits.csv'))

    def test_valid(self):
        scores, streams = evaluate(self.edges, self.points)
        self.assertEqual(len(streams), 30)
        self.assertEqual(len(scores), 8)
        self.assertEqual([(r[0], r[8], r[10]) for r in scores if r[5] == 8],
                         [(256, 75.301737, 57.209029), (1024, 91.031173, 73.86706)])
        self.assertTrue(all(r[3:5] == [1048576, 2] for r in scores))
        for row in scores:
            entries = [x for x in streams if x[0] == row[2] and x[2] == row[5]]
            self.assertEqual(row[8], min(x[5] for x in entries))
            self.assertEqual(row[10], min(x[6] for x in entries))

    def test_mhc(self):
        edges = list(read('mhc_limits.csv'))
        points = list(windows('mhc', MHC))
        scores, streams = evaluate(edges, points, MHC)
        self.assertEqual(len(streams), 15*len(MHC))
        self.assertEqual(scores[0][8], 203.531856)
        self.assertEqual(scores[3][10], 57.223344)
        with self.assertRaises(ValueError):
            evaluate(edges, self.points, MHC)
        with self.assertRaises(ValueError):
            evaluate(self.edges, points, MHC)

    def test_index(self):
        data = list(windows('ix', INDEX))
        scores, streams = evaluate(list(read('ix_limits.csv')), data, INDEX)
        self.assertEqual(len(streams), 15)
        self.assertEqual([r[5] for r in scores], [1, 2, 4, 8])
        for row in scores:
            self.assertEqual(row[3:5], [1048576, 2])
            self.assertEqual(row[8], min(s[5] for s in streams if s[2] == row[5]))
            self.assertEqual(row[10], min(s[6] for s in streams if s[2] == row[5]))
        with self.assertRaises(ValueError):
            evaluate(list(read('mhc_limits.csv')), data, INDEX)

    def test_bad_links(self):
        for field in ({'run': 3220}, {'limit': 131328}, {'batch_accepted': 0}):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(self.edges, [replace(self.points[0], **field), *self.points[1:]])
        for data in (self.edges[1:], self.edges + self.edges[:1]):
            with self.assertRaises(ValueError):
                evaluate(data, self.points)
