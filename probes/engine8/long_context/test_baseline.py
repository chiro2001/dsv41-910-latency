import unittest

import baseline
import emission


class TestBaseline(unittest.TestCase):
    def test_native_matrix(self):
        header, *data = baseline.summary()
        self.assertEqual(len(data), 10)
        for length in (131072, 524288):
            cold, = [x for x in data if x[1:3] == (length, 'cold')]
            self.assertEqual(cold[3:5], (8, 1))
            self.assertEqual(float(cold[10]), 0.)
            warm = [x for x in data if x[1:3] == (length, 'warm')]
            self.assertEqual([x[3] for x in warm], [1, 2, 4, 8])
            self.assertTrue(all(x[4] == 2 and float(x[10]) > 0 for x in warm))
            self.assertTrue(all(float(x[9]) > float(x[8]) for x in warm))
        self.assertTrue(all(x[-1] == 0 for x in data))

    def test_common_intervals(self):
        rates = list(emission.report())
        self.assertGreaterEqual(len(rates), 12)
        self.assertTrue(all(r[3] and r[4] and r[5] for r in rates))
        row = next(emission.rows())
        with self.assertRaises(ValueError):
            emission.validate(dict(row, all_active=row['deliveries'] + 1))
        with self.assertRaises(ValueError):
            emission.validate(dict(row, stable_tokens=0))
