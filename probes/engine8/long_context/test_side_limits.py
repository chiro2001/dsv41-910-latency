import unittest
from dataclasses import replace

from side_limits import evaluate, read, windows


class SideTest(unittest.TestCase):
    def setUp(self):
        self.points = list(windows())
        self.edges = list(read('side_limits.csv'))

    def test_valid(self):
        scores, streams = evaluate(self.edges, self.points)
        self.assertEqual(len(streams), 15*len({s.output for s in self.points}))
        self.assertEqual(len(scores), 4*len({s.output for s in self.points}))
        self.assertTrue(all(r[3:5] == [1048576, 2] for r in scores))
        for row in scores:
            entries = [x for x in streams if x[0] == row[2] and x[2] == row[5]]
            self.assertEqual(row[8], min(x[5] for x in entries))
            self.assertEqual(row[10], min(x[6] for x in entries))

    def test_bad_links(self):
        for field in ({'run': 3220}, {'limit': 131328}, {'batch_accepted': 0}):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(self.edges, [replace(self.points[0], **field), *self.points[1:]])
        for data in (self.edges[1:], self.edges + self.edges[:1]):
            with self.assertRaises(ValueError):
                evaluate(data, self.points)
