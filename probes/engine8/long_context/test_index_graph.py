import unittest

from index_graph import summarize


class IndexGraph(unittest.TestCase):
    def setUp(self):
        self.rows = [(b, o, l, 8, 44, 44*b, (8-b)*44, (8-b)*44, 0, 0, (8-b)*12, (8-b)*6, 0, 0, 0)
                     for b, o in ((8, 1), (8, 2), (5, 1), (6, 1), (7, 1)) for l in (2, 8, 14)]

    def test_counts(self):
        data = list(summarize(self.rows))
        self.assertEqual(data[0], [5, 1, 3, 44, 3960, 3960*512, 0, 0, 2376, 108, 54])
        self.assertEqual(data[-1], [8, 2, 3, 44, 6336, 6336*512, 0, 0, 0, 0, 0])

    def test_coverage(self):
        for item in (self.rows[1:], self.rows[:-3], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                list(summarize(item))
        for i in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14):
            row = list(self.rows[0])
            row[i] += 1
            with self.subTest(field=i), self.assertRaises(ValueError):
                list(summarize([row, *self.rows[1:]]))

    def test_expose_active_errors(self):
        row = list(self.rows[-1])
        row[8:10] = [1, 1]
        data = list(summarize([*self.rows[:-1], row]))
        self.assertEqual(data[2][6:8], [1, 1])
