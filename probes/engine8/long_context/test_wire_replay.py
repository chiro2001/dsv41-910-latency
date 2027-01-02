import itertools
import unittest

from split_sweep import ORDER
from wire_replay import report, FIELDS


class WireReplay(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for key in itertools.product(('main', 'draft'), (1, 2, 4, 8), (2, 3), (0, 1), ('a2a', 'rs')):
            # 跨次路由不一致时仍能比较同一帧的两个臂。
            self.rows.append(dict(zip(FIELDS, [*key, int(key[2] == 2), 8, 4, 0,
                                                *(10000 - 500 * v for v in ORDER)], strict=True)))

    def test_valid(self):
        out = list(report(self.rows))
        self.assertEqual(len(out), 64)
        self.assertTrue(all(x[5:] == [10., 9.5, 10., 9.5, .5, 6, 1] for x in out))

    def test_boundaries(self):
        for k, v in [('ns_1', 0), ('errors', 1), ('ranks', 7), ('repeats', 3), ('project', 2),
                     ('same_route', 0), ('variant', 'other')]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                list(report([dict(self.rows[0], **{k:v}), *self.rows[1:]]))
        with self.assertRaises(ValueError):
            list(report(self.rows[1:]))
        with self.assertRaises(ValueError):
            list(report(self.rows + self.rows[:1]))

    def test_one_frame_bad_p95(self):
        self.rows[0]['ns_1'] = 10000
        dropped = [v for v in report(self.rows) if not v[-1]]
        self.assertEqual([v[:5] for v in dropped], [['main', 1, f, 0, 'a2a'] for f in (2, 3)])
