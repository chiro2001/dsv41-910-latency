import unittest
import gate_replay as g


class GateReplayTest(unittest.TestCase):
    def test_observed(self):
        self.assertEqual(g.summarize(g.load()), dict(output=62, rotation=0, h2=112, k2=200,
                         product=205, inv_h=77, inv_k=114, dot=218, gate=181))

    def test_reject_mismatch(self):
        for field in ('native_copy', 'resident_copy', 'native_probe', 'rotation'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = g.load()
                rows[0][field] = '1'
                g.summarize(rows)

    def test_denominators(self):
        rows = g.load()
        for change in (rows[1:], rows + rows[:1], [dict(rows[0], gate='25')] + rows[1:],
                       [dict(rows[0], gate='0', output='1')] + rows[1:],
                       [dict(rows[0], product='-1')] + rows[1:]):
            with self.assertRaises(ValueError):
                g.summarize(change)

    def test_rounding_hides_float_changes(self):
        rows = g.load()
        self.assertTrue(any(int(x['gate']) and not int(x['output']) for x in rows))
        for x in rows:
            x['output'] = '0'
        self.assertGreater(g.summarize(rows)['gate'], 0)
