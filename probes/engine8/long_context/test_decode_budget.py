import unittest

from decode_budget import budget, required


class TestDecodeBudget(unittest.TestCase):
    def test_window(self):
        saving, step, speed = required(1300., 900., 30)
        self.assertAlmostEqual(saving, 300.)
        self.assertAlmostEqual(step, 10.)
        self.assertAlmostEqual(speed, 1.5)
        for ms, count in ((0., 0), (200., 5), (300., 5)):
            self.assertEqual(required(1300., ms, count)[1:], (None, None))
        for ms, count in ((10., 0), (0., 2), (1310., 2)):
            with self.assertRaises(ValueError):
                required(1300., ms, count)

    def test_reference(self):
        header, *cells = budget()
        self.assertEqual(len(cells), 10)
        for r in cells:
            if r[2] == 'cold':
                self.assertEqual(r[-2:], (None, None))
            else:
                self.assertAlmostEqual(r[5] - r[6] + r[6] / r[-1], r[5] / 1.30, delta=.1)
                self.assertGreater(r[-1], 1.30)
