import unittest
import numpy as np
from work_map import layout


class TestMap(unittest.TestCase):
    def test_all_counts(self):
        rng = np.random.default_rng(280)
        batch = np.full((37, 36), 255, dtype=np.int32)
        for n in range(37):
            batch[n, :n] = rng.choice(192, n, replace=False)
        a, b = layout(batch)
        for n, labels in enumerate(batch):
            experts = sorted(set(labels)-{255})
            tasks = [[] for _ in range(24)]
            for j in range(0, n, 4):
                group = experts[j:j+4]
                count = len(group)
                widths = {1: [64]*18, 2: [128, 128, 128, 128, 64]*2}.get(count, [192]*6)
                for k, expert in enumerate(group):
                    self.assertEqual(sum(widths), 1152)
                    for l, width in enumerate(widths):
                        tasks[k*len(widths)+l].append((expert, width, sum(widths[:l])))
            for i, task in enumerate(tasks):
                self.assertEqual(a['jobs'][n, i], len(task))
                self.assertEqual(a['local_jobs'][n, i], sum(e < 48 for e, _, _ in task))
                self.assertEqual(a['first_eid'][n, i], task[0][0] if task else 255)
                if task:
                    self.assertEqual(tuple(a[k][n, i] for k in ('last_eid', 'last_w', 'col')), task[-1])
            self.assertTrue((b['n_experts'][n] == sum(e < 48 for e in experts)).all())

    def test_repeat_and_wrap(self):
        e = np.tile([7, 11, 1, 50, 255, 255], 6)
        a, b = layout(e)
        self.assertTrue((a["waves"] == 1).all())
        self.assertTrue((b["max_expert_m"] == 12).all())
        np.testing.assert_array_equal(b["head_row"][::3], [0, 6, 12, 0, 0, 0, 0])
        np.testing.assert_array_equal(b["last_eid"][::3], [11, 1, 7, 11, 11, 11, 11])
        for bad in [e[:-1], e.astype(float), e*2, np.zeros(36, int), e-256]:
            with self.assertRaises(ValueError):
                layout(bad)


if __name__ == '__main__':
    unittest.main()
