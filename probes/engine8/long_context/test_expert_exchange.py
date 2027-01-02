import unittest
import numpy as np

from expert_exchange import read, summary, quantize, fold, expand


class Exchange(unittest.TestCase):
    def test_rounding(self):
        a = np.array([[1., .5, -.5, 0.], [-2., 1., 0., 1.5]], dtype=np.float32)
        q, s = quantize(a)
        self.assertEqual(q.tolist(), [[127, 64, -64, 0], [-127, 64, 0, 95]])
        self.assertTrue(np.array_equal(s, np.float32(1.) / np.array([127, 63.5], np.float32)))
        for source in (a.astype(np.float64), a + np.float32(1e-5), a*0):
            with self.assertRaises(ValueError):
                quantize(source)

    def test_sequence(self):
        v = np.array([[[0x4c00], [0xcc00], [0x3f80]]], np.uint16)
        w = np.ones((1, 3), np.float32)
        self.assertEqual(expand(fold(v, w)).item(), 1)
        self.assertEqual(expand(fold(v[:, ::-1], w)).item(), 0)
        v.fill(0x3f80)
        w[0] = [1, 1/256, 0]
        self.assertEqual(fold(v, w).item(), 0x3f80)
        w[0, 1] *= 3
        self.assertEqual(fold(v, w).item(), 0x3f82)

    def test_counts(self):
        rows = list(read())
        table = list(summary(rows))
        self.assertEqual([r[1] for r in table], [16, 14, 2])
        self.assertEqual(table[0][2:4], [44550, 39168000])
        self.assertEqual([r[2] for r in table[1:]], [38610, 5940])
        for key in ('routes', 'outputs', 'ties', 'diff_seq', 'scale_inv', 'quant_ratio'):
            bad = [dict(r) for r in rows]
            bad[0][key] += 1
            with self.assertRaises(ValueError):
                list(summary(bad))
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                list(summary(bad))
