import unittest
import geometry as g


class TestGeometry(unittest.TestCase):
    def test_slots(self):
        for opt in g.OPTIONS:
            opt.check()
            self.assertEqual(len(list(opt.views())), 54)
        self.assertEqual(g.BASE.pages, 540928)
        self.assertEqual(g.PAIR.strides, (131072, 147712, 73856, 73856))
        self.assertEqual(g.PAIR.pages, 426496)
        self.assertEqual(g.PAIR.demand(525440, 2048), 4856)
        self.assertEqual(len(list(g.table())), 25)

    def test_tradeoff(self):
        def size(x, limit):
            return x.demand(limit, 2048) * x.pages
        self.assertLess(size(g.PAIR, 525440), size(g.BASE, 525440))
        self.assertGreater(size(g.PAIR, 8192), size(g.BASE, 8192))
        self.assertAlmostEqual(size(g.PAIR, 132224) / size(g.BASE, 132224), .999, places=4)
        misplaced = g.Layout(2, g.BASE.order, 1)
        self.assertGreater(misplaced.pages, g.PAIR.pages)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            g.Layout(2, (20, 20, 2, 14), 1)
        with self.assertRaises(ValueError):
            g.BASE.demand(0, 512)

    def test_engine_estimates(self):
        for layout, pages, size, reported in (
                (g.BASE, 31755, 17177168640, 3724407),
                (g.PAIR, 40274, 17176699904, 4357819)):
            self.assertEqual(pages * layout.pages, size)
            self.assertEqual(pages * 525440 // layout.demand(525440, 2048), reported)
