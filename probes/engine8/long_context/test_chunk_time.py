import unittest
from chunk_time import OUTPUT, load, summary


class TestTime(unittest.TestCase):
    def test_original(self):
        result = {r[0]: dict(zip(OUTPUT, r, strict=True)) for r in summary(load())}
        self.assertEqual(result[3171]['ratio'], '')
        self.assertEqual(result[3171]['first_output'], 8)
        self.assertAlmostEqual(result[3174]['ratio'], 1.1905984)
        self.assertAlmostEqual(result[3174]['gap_ms'], 869.738, places=3)
        self.assertEqual(result[3174]['latency_ok'], 1)

    def test_long(self):
        rows = {r[0]: dict(zip(OUTPUT, r, strict=True)) for r in summary(load())}
        r = rows[3176]
        self.assertEqual(r['input'], 524288)
        self.assertAlmostEqual(r['ratio'], 1.3703564)
        self.assertAlmostEqual(r['gap_ms'], -1971.5016, places=3)
        self.assertGreater(min(r['forward'], r['reverse']), 1.30)
        self.assertEqual(r['latency_ok'], 1)
        self.assertLess(r['tpot95_ms'], r['native_tpot95_ms'])

    def test_missing(self):
        for rows in ([], load()[:4], load()[1:], load()*2):
            with self.assertRaises(ValueError):
                list(summary(rows))

    def test_guard(self):
        for i, k, value in ((0,'elapsed_s','10'), (3,'checked_rows','1'), (3,'exact','0'),
                            (4,'ttft_ms','nan'), (4,'tpot_ms','100'), (5,'budget','2048'),
                            (5,'ref_halves','192'), (5,'layers','639'), (6,'copies','7'),
                            (7,'accepted','201'), (7,'bursts','60'), (7,'peak_ratio','1.1')):
            rows = load()
            rows[i][k] = value
            with self.subTest(k=k, i=i), self.assertRaises(ValueError):
                list(summary(rows))
