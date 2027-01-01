import unittest
from seven_checks import check, load, summary, roles


class TestSevenChecks(unittest.TestCase):
    def test_supported(self):
        rows = list(summary(load()))
        self.assertEqual(rows[0][3:], [16058112, 0, -1, -1, -1, -1, 1])
        self.assertIn([3167, 13, 64, 16058112, 1127482, 33, 0, 7, 0, 0], rows)

    def test_reject(self):
        good = load()[0]
        for change in (dict(copies=7), dict(count0=5), dict(diff2=-1), dict(first_frame=2),
                       dict(diff1=1, first_frame=64, first_exit=1, first_offset=28),
                       dict(diff1=2, first_frame=64, first_exit=1, first_offset=27),
                       dict(diff2=2, first_frame=64, first_exit=1, first_offset=24),
                       dict(verified=561)):
            with self.subTest(change), self.assertRaises(ValueError):
                check(dict(good, **change))

    def test_repeat(self):
        with self.assertRaises(ValueError):
            list(summary(load()*2))

    def test_first_row_and_overflow(self):
        r = {(n, case): nums for n, case, *nums in roles(load())}
        self.assertEqual(r[3129, 5], [0]*5)
        self.assertEqual(r[3167, 13], [1127482, 0, 1, 0, 1])
        self.assertEqual(r[3165, 6], [20454990, 16332930, 1, 466, 1])

    def test_partial_frame(self):
        row = dict(load()[0], diff1=5, first_frame=64, first_exit=1, first_offset=23)
        self.assertEqual(next(roles([row]))[2:], [5, 1, 4, 1, 1])
        row.update(diff1=1, first_offset=0)
        self.assertEqual(next(roles([row]))[2:], [1, 1, 0, 1, 0])
        row.update(diff1=1, first_offset=27, diff2=5121)
        self.assertEqual(next(roles([row]))[2:], [5122, 1, 1, 1, 1])
