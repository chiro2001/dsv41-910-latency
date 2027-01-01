from pathlib import Path
import unittest

from flat_pairs import control_for, first, parent
from verify import table


class TestVectorScope(unittest.TestCase):
    def test_groups(self):
        for n in (2454, 2464):
            self.assertEqual(parent(n), 2397)
            with self.assertRaises(ValueError):
                control_for(n, n)
        for k in (2442, 2448):
            # 保持搬运指令相同，只改变触发位置。
            self.assertEqual([control_for(2454, k+j) for j in range(6)],
                             [2397, 2397, 2397, k, k+2, k+3])
        self.assertEqual(first(2464), 2458)
        for i in range(3):
            self.assertEqual(control_for(2464, 2458+i), 2397)
            self.assertEqual(control_for(2464, 2461+i), 2458+i)

    def test_layout(self):
        fields = ("build lifetime folded_barrier aiv_bytes aiv_saved_bytes "
                  "aic_main_words_changed aic_index_words_changed aic_head_words_changed")
        rows = table(Path(__file__).resolve().parent, "vector-scope-2463.csv", fields)
        self.assertEqual(len(rows), 6)
        for i, r in enumerate(rows):
            self.assertEqual((r["build"], r["lifetime"], r["folded_barrier"]),
                             (2458+i, i % 3, i // 3))
            self.assertEqual(r["aiv_bytes"] + r["aiv_saved_bytes"], 98448)
            self.assertGreater(r["aiv_saved_bytes"], 0)
            self.assertEqual([r[k] for k in fields.split()[-3:]],
                             [1, 0, 1] if i % 3 == 0 else [28, 6, 1])
