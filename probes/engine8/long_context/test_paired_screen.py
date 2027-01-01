import unittest
from paired_screen import generate, load, screen, HEADER


class TestPairedScreen(unittest.TestCase):
    def test_mixed_gate(self):
        rows = [dict(zip(HEADER, row, strict=True)) for row in generate('compact')]
        b4, = [r for r in rows if r['sessions'] == 4]
        self.assertLess(b4['gap_ms'], 0)
        self.assertGreater(b4['ratio'], 1.30)
        self.assertEqual(b4['directional'], 0)
        self.assertEqual(b4['constraints'], 1)
        self.assertEqual(b4['min_common_ms'], 0)

    def test_tpot(self):
        rows = [dict(zip(HEADER, row, strict=True)) for row in generate('scatter')]
        s = {(r['sessions'],r['candidate']): r for r in rows}
        self.assertEqual(s[1,'scatter']['constraints'], 0)
        self.assertTrue(69 < s[2,'scatter']['gap_ms'] < 70)
        self.assertEqual(s[2,'scatter']['requests'], 4)

    def test_long(self):
        r, = list(generate('long'))
        self.assertEqual(r[1], 524288)
        self.assertAlmostEqual(r[7], 1.236399, places=6)

    def test_invalid(self):
        rows, req = load('long_runs'), load('long_requests')
        for runs, requests in ((rows+rows[:1], req), (rows, req[:-1]), (rows[1:], req),
                               ([dict(rows[0],free_mib=1000),*rows[1:]],req)):
            with self.assertRaises(ValueError):
                list(screen(runs, requests))
