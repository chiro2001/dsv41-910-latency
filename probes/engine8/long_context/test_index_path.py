import unittest

from index_path.entry import LAYERS, ROWS, verify_capture, verify_counts
from index_path.report import compare, load, report


class IndexTest(unittest.TestCase):
    def test_project(self):
        rows = list(report('project', load('project')))
        self.assertEqual(len(rows), 12)
        self.assertEqual([x[10] for x in rows if x[4] == 2], [18] * 4)
        self.assertTrue(all(x[5:7] == [0, 18] and x[7] <= x[8] for x in rows))

    def test_gather(self):
        rows = list(report('gather', load('gather')))
        self.assertEqual(len(rows), 136)
        self.assertEqual(sum(x[3] == 1048576 for x in rows), 48)
        for x in rows:
            self.assertEqual(x[5], int(x[3] != 8192))
            self.assertEqual(x[6], 30)
            if x[4] == x[5]:
                self.assertEqual(x[9:], [0, 0])

    def test_delta(self):
        rows = list(compare(load('gather')))
        self.assertEqual(len(rows), 16)
        for b, ratio, length, mode, old, short, new, delta, cost in rows:
            self.assertEqual(mode, 5 if b < 4 else 4)
            self.assertGreater(cost, 0)
            self.assertEqual(delta > 0, b == 1)
            self.assertEqual(delta, round((new / old - 1) * 100, 3))
            self.assertEqual(cost, round((new / short - 1) * 100, 3))

    def test_engine_sites(self):
        sites = [[r, l] for r in ROWS for l in LAYERS]
        verify_capture([sites] * 8)
        for bad in (sites[1:], sites[::-1], sites[:-1] + sites[:1]):
            with self.assertRaises(ValueError):
                verify_capture([sites] * 7 + [bad])
        with self.assertRaises(ValueError):
            verify_capture([sites] * 7)

    def test_engine_counts(self):
        sites = [[r, l] for r in ROWS for l in LAYERS]
        rows = [[r, *([0] * 6), r] for r, _ in sites]
        self.assertEqual(verify_counts(sites, rows), {r: r for r in ROWS})
        for j in range(8):
            bad = rows[0].copy()
            bad[j] += 1
            with self.assertRaises(ValueError):
                verify_counts(sites, [bad, *rows[1:]])
        with self.assertRaises(ValueError):
            verify_counts(sites, rows[:-1])
        with self.assertRaises(ValueError):
            verify_counts(sites, rows[:1] + rows[8:9] + rows[2:])

    def test_matrix(self):
        for op in ('gather', 'project'):
            rows = list(load(op))
            for invalid in (rows[:-1], rows + rows[:1], rows[1:] + rows[1:2]):
                with self.assertRaises(ValueError):
                    list(report(op, invalid))
            for col, val in [(0, '5'), (1, '3'), (2, '123'), (3, '5'), (4, '0'), (5, '-1'),
                             (6, '0'), (7, 'nan'), (7, '0'), (7, '-1'), (7, 'inf')]:
                with self.subTest(op=op, col=col, val=val):
                    changed = rows[0].copy()
                    changed[col] = val
                    with self.assertRaises(ValueError):
                        list(report(op, [changed, *rows[1:]]))
