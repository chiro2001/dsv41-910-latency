import unittest
from chunk_same_input import read, summary


class SameInputTests(unittest.TestCase):
    def test_order(self):
        rows = list(summary(read()))
        self.assertEqual([r[3] for r in rows], [20568] * 3)
        self.assertEqual([r[6] for r in rows], [380, 146, 310])
        self.assertEqual([r[7] for r in rows], [23140, 24246, 22030])

    def test_protection(self):
        for key in ('native_ref.ordered', 'local_ref.raw', 'local_native.lengths',
                    'shared_raw', 'ref_causal', 'local_causal', 'layer', 'copies', 'first_changed'):
            with self.subTest(key=key):
                rows = read()
                rows[0][key] = '1'
                with self.assertRaises(ValueError):
                    list(summary(rows))

    def test_coverage(self):
        rows = read()
        with self.assertRaises(ValueError):
            list(summary(rows[:-1]))
        rows[-1]['changed_rows'] = '0'
        with self.assertRaises(ValueError):
            list(summary(rows))
