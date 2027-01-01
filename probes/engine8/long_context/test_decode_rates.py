import unittest
from decode_rates import compare, rows


class DecodeRates(unittest.TestCase):
    def test_position(self):
        data = {(x[0], x[3], x[4]): x for x in compare(rows())}
        first = data[3186, 1, 'joined']
        last = data[3186, 2, 'joined']
        self.assertAlmostEqual(first[7], 15.1014384)
        self.assertAlmostEqual(first[8], 22.895899)
        self.assertAlmostEqual(last[9], 2.2502791)
        self.assertGreater(first[9], last[9])
        for r in data.values():
            self.assertAlmostEqual(r[7]*r[5], 255000, places=2)
            self.assertAlmostEqual(r[8]*r[6], 255000, places=2)

    def test_exclusions(self):
        raw = list(rows())
        key, native, ms = raw[0]
        for bad in ([], raw[1:], raw*2, [(key, native, 0)] + raw[1:],
                    [(key, not native, ms)] + raw[1:]):
            with self.assertRaises(ValueError):
                list(compare(bad))
