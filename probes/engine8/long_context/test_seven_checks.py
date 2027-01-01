import unittest
from seven_checks import check, load, summary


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
