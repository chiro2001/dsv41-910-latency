import unittest

import qli_engine as engine


class QliEngineTest(unittest.TestCase):
    def setUp(self):
        self.rows = engine.load('qli_calls.csv')
        self.native = engine.load('native_calls.csv')

    def result(self):
        return list(engine.summarize(self.rows, self.native))

    def test_order(self):
        row = self.result()[0]
        self.assertEqual(row[:2], (3098, 131072))
        self.assertAlmostEqual(row[4], 1.0444, places=4)
        self.rows[4], self.rows[5] = self.rows[5], self.rows[4]
        with self.assertRaises(ValueError):
            self.result()

    def test_check_excluded(self):
        expected = self.result()
        self.rows[1].update(elapsed_s='101', ttft_ms='99000', decode_s='2')
        self.assertEqual(expected, self.result())

    def test_incomplete(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.result()

    def test_gates(self):
        for k, value in [('accepted', '201'), ('custom_calls', '191'),
                         ('elapsed_s', 'nan'), ('mode', 'on'), ('input', '2048')]:
            with self.subTest(k=k):
                saved = self.rows[1][k]
                self.rows[1][k] = value
                with self.assertRaises(ValueError):
                    self.result()
                self.rows[1][k] = saved
        for row in self.rows:
            row['free_mib'] = '1000'
        with self.assertRaises(ValueError):
            self.result()
