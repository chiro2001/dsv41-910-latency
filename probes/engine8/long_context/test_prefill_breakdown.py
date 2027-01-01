import unittest
from prefill_breakdown import load, breakdown


class TestProfile(unittest.TestCase):
    def test_columns(self):
        result = list(breakdown(load()))
        self.assertEqual(len(result), 8)
        self.assertEqual([row[2] for row in result], [0, 0, 0, 128] * 2)
        self.assertTrue(all(0 < row[9] < row[8] < 1 for row in result))
        self.assertEqual(result[-1][4], '')

    def test_strict(self):
        data = list(load())
        for invalid in (data[:-1], [*data, data[2]]):
            with self.assertRaises(ValueError):
                list(breakdown(invalid))
        for mutation in (dict(tail_rows=128), dict(select_c2_source_us=0), dict(ffn_us=1),
                         dict(detail=0), dict(max_us=float('nan'))):
            with self.assertRaises(ValueError):
                list(breakdown([*data[:2], dict(data[2], **mutation), *data[3:]]))
