from unittest import TestCase
from w1_last import blocks, layout


class W1Last(TestCase):
    def test_columns(self):
        for m, count in enumerate((19, 18, 18, 18, 18, 20)):
            work = list(layout(m))
            self.assertEqual(len(work), count)
            self.assertEqual(len(set(t[0] for t in work)), count)
            for e in (0, 1):
                ranges = [(c, w) for _, x, c, w in work if x == e]
                cols = sorted(i for c, w in ranges for i in range(c, c+w))
                self.assertEqual(cols, list(range(1152)))
                for expert in (0, 47, 48, 191):
                    read = sorted(i for c, w in ranges for i in blocks(expert, c, w))
                    self.assertEqual(read, list(range(1440*expert, 1440*(expert+1))))
            if m in (1, 2, 3, 4):
                self.assertEqual(sum(c < 576 < c+w for _, _, c, w in work), 2)
