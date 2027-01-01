import unittest
from scatter_probe import plan


class TestAddressPlan(unittest.TestCase):
    def test_paged_spans(self):
        regimes = set()
        high = set()
        for spec, sizes in plan():
            self.assertEqual(len(set(sizes)), len(sizes))
            for n in sizes:
                regimes.add((n, spec.width, spec.flat))
                for i in range(3):
                    coords = spec.coords(n, i)
                    self.assertEqual(len(coords), n)
                    seen = set()
                    for p, q in coords:
                        if p < 0:
                            self.assertEqual((p, q), (-1, -1))
                            continue
                        start, count = spec.span(p, q)
                        self.assertNotIn(start, seen)
                        seen.add(start)
                        self.assertLessEqual(start + count, spec.stride * spec.blocks)
                        if start >= 2**32:
                            high.add((spec.width, spec.flat))
                    if i == 2:
                        self.assertFalse(seen)
        self.assertEqual(high, {(512, False), (128, False), (512, True)})
        for b in (1, 2, 4, 8):
            self.assertIn((5 * b, 512, True), regimes)
            for w in (128, 512):
                self.assertIn((6 * b, w, False), regimes)
                self.assertIn((3 * b, w, False), regimes)

    def test_out_of_bounds(self):
        spec, _ = next(plan())
        for p, q in ((-1, -1), (spec.blocks, 0), (0, spec.page)):
            with self.assertRaises(ValueError):
                spec.span(p, q)

    def test_recorded_coverage(self):
        from scatter_report import summary
        _, *data = summary()
        self.assertEqual(len(data), 16)
        self.assertEqual([sum(row[i] for row in data) for i in range(5, 10)],
                         [70, 210, 2330, 1864, 248])
        self.assertEqual(max(row[-1] for row in data), 6860483583)
