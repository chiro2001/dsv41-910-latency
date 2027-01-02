import unittest
from index_frames import read, summary


class Coverage(unittest.TestCase):
    def test_first_bad(self):
        source = list(read())
        self.assertEqual(len(source), 484)
        by_layer = {(r[0], r[1]): r for r in summary(reversed(source))}
        self.assertEqual(by_layer[4, 32], (4, 32, 44, 15, 1, 299, 0, 0, 1, 11))
        self.assertTrue(all(by_layer[8, j][4] == 0 for j in (2, 8, 14)))
        self.assertEqual(sum(r[9] for r in by_layer.values() if r[0] == 8), 1006)

    def test_reject(self):
        source = list(read())
        for rows in (source[1:], source + source[-1:]):
            with self.assertRaises(ValueError):
                list(summary(rows))
        for field, value in enumerate((3, 0, 99, 7, 1, 2, 1, 4, 2)):
            row = list(source[0])
            row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                list(summary([row] + source[1:]))
