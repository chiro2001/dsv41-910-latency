import unittest

from graph_pair import compare, read, FIELDS


class Pairs(unittest.TestCase):
    def setUp(self):
        self.rows = list(read('graph_pair_same.csv', FIELDS))

    def test_null(self):
        result = list(compare(self.rows))
        self.assertEqual(sum(r['matched'] for r in self.rows), 66)
        self.assertEqual(result[0][0:4], [1, 'span', 31.749892, 31.761462])
        self.assertEqual(result[4][-2:], [0.212646, -0.046101])
        self.assertEqual(result[-1][2:4], [0.77773, 0.79235])

    def test_invalid(self):
        for i, k, value in ((0, 'frames', 1), (8, 'matched', 7), (13, 'arm', 1),
                            (13, 'frames', 44), (14, 'emit_sum_ns', 0), (15, 'select_ns', 0)):
            with self.subTest(case=i, key=k), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows[i] = dict(rows[i], **{k: value})
                list(compare(rows))

    def test_coverage(self):
        for rows in (self.rows[1:], self.rows + [self.rows[-1]], self.rows[::-1]):
            with self.assertRaises(ValueError):
                list(compare(rows))
