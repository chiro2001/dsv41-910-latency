from unittest import TestCase
from w2_anchor import plan
from w2_anchor_path import build, finish


class AnchorPath(TestCase):
    def test_closure(self):
        route = list(range(36))
        src = plan(route, "compact")[0]
        c = [[1, 2, 4+i%2, 6, 8, 11, 14, 16, 17+i/24] for i in range(24)]
        model = build(src, c)
        self.assertAlmostEqual(finish(src, c, model), c[-1][-1])
        self.assertAlmostEqual(finish(src, c, model, .5), c[-1][-1])
        with self.assertRaises(ValueError):
            finish(src[:-1]+[[]], c, model)
        with self.assertRaises(ValueError):
            finish(src[:-1]+[src[0]], c, model)
        c[0][4] = 100
        with self.assertRaises(ValueError):
            build(src, c)
