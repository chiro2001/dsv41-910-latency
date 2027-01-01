import unittest
import csv
from memory import GIB, ROOT, compare, matrix, payload, snapshots


class MemoryTests(unittest.TestCase):
    def test_snapshots(self):
        records = snapshots()
        for run, expected in [(303, (57.06, 56.85, 45867)), (2888, (58.54, 58.29, 38888))]:
            for r in records[run]:
                self.assertEqual((float(r['reserved_gib']), float(r['allocated_gib']),
                                  int(r['reported_tokens'])), expected)
                self.assertEqual(float(r['weights_gib']), 52.65)

    def test_matrix(self):
        with (ROOT / 'capacity.csv').open() as f:
            self.assertEqual(list(csv.reader(f)), [list(map(str, r)) for r in matrix()])
        self.assertEqual(len(list(matrix())), 9)
        self.assertEqual(payload(131072, 8), 8 * payload(131072, 1))
        self.assertGreater(payload(524288, 8), 11 * GIB)
        self.assertLess(payload(524288, 8, partitions=8), 2 * GIB)
        self.assertGreater(payload(524288, 8, partitions=8), payload(524288, 1))

    def test_page_boundary(self):
        at = payload(131072, 1, output=122)
        self.assertEqual(at, payload(131072, 1, output=121))
        self.assertEqual(payload(131072, 1, output=123)-at, (3*64+128)*(1024+128+2))
        with self.assertRaises(ValueError):
            payload(2**20, 1)
        with self.assertRaises(ValueError):
            payload(131072, 8, partitions=3)

    def test_compare_matches_rank(self):
        a = [dict(die=i, process_bytes=100 if i == 2 else 110, free_mib=1200) for i in range(8)]
        b = [dict(x) for x in a]
        b[2]['process_bytes'] = 103
        b[4]['free_mib'] = 1010
        delta, free = compare(a, list(reversed(b)))
        self.assertAlmostEqual(delta, .03)
        self.assertEqual(free, 1010)
        with self.assertRaises(ValueError):
            compare(a, b[:-1]+[b[0]])


if __name__ == '__main__':
    unittest.main()
