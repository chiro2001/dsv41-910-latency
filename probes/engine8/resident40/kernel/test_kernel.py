import unittest

import numpy as np

from direct_w2 import check_activations, merge, plan
from exchange import gather_post, gather_vocab, panels, peers, waves
from probes.engine8.gather_boundary.cases import bf16, fp32


class Routing(unittest.TestCase):
    def test_mixed_owners(self):
        route = np.arange(36, dtype=np.int32).reshape(6, 6)
        route[:, 2] = 383
        rows, tags, tasks = plan(route)
        np.testing.assert_array_equal(rows[:, 2], np.arange(30, 36))
        self.assertTrue(np.all(tags[-6:] == (383 << 8) + 6))
        self.assertEqual((tasks[0].owner, tasks[0].row, tasks[0].hits), (7, 30, 6))
        a, b, ordered = plan(route, rotate=False)
        np.testing.assert_array_equal(a, rows)
        np.testing.assert_array_equal(b, tags)
        self.assertEqual(ordered[0].expert, 0)
        self.assertEqual([task.cube for task in tasks], [n % 24 for n in range(62)])
        cells = np.zeros((36, 2), dtype=int)
        markers = np.zeros((8, 36, 3), dtype=np.int32)
        for task in tasks:
            cells[task.row:task.row + task.hits, task.column // 320] += 1
            for row in range(task.row, task.row + task.hits):
                markers[task.owner, row] = (15, row, task.expert)
        self.assertTrue(np.all(cells == 1))
        check_activations(tasks, markers, 15)
        for field in range(3):
            damaged = markers.copy()
            damaged[7, 35, field] -= 2
            with self.assertRaises(ValueError):
                check_activations(tasks, damaged, 15)

    def test_repeated_expert_across_tokens(self):
        route = np.tile(np.array([383, 0, 241, 238, 191, 5]), (6, 1))
        rows, _, tasks = plan(route)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(tasks[0].expert, 0)
        np.testing.assert_array_equal(rows[:, 1], np.arange(6))
        for invalid in (-1, 384, 5):
            route[0, 0] = invalid
            with self.assertRaises(ValueError):
                plan(route)


class W2(unittest.TestCase):
    def setUp(self):
        self.route = np.tile(np.array([3, 1, 2, 4, 5, 0]), (6, 1))
        self.scores = np.ones((6, 6), dtype=np.float32)
        self.raw = np.zeros((36, 2, 640), dtype=np.float16)
        self.bias = np.zeros((384, 640), dtype=np.float32)
        self.scale = np.ones(36, dtype=np.float32)
        self.shared = np.zeros((8, 6, 640), dtype=np.float32)

    def run_merge(self):
        return fp32(merge(self.route, self.scores, self.raw, self.bias, self.scale, bf16(self.shared)))

    def test_topk_order(self):
        # 按选择顺序求和保留末尾的 1，若按物理行顺序加则得到 0。
        self.bias[[3, 1, 2], :] = np.array([2**26, -(2**26), 1])[:, None]
        self.assertTrue(np.all(self.run_merge() == 1))

    def test_tree_rounding(self):
        self.shared[:3] = np.array([1, 1 / 256, -1])[:, None, None]
        self.assertTrue(np.all(self.run_merge() == 0))
        self.shared[1] *= 3
        self.assertTrue(np.all(self.run_merge() == 1 / 64))

    def test_packed_halves_and_scales(self):
        self.scores.fill(0)
        self.scores[:, 0] = 0.501
        self.raw[18:24, 0] = 1
        self.raw[18:24, 1] = 0.5
        self.bias[3] = 0.5
        self.scale[18:24] = np.arange(1, 7)
        self.assertTrue(np.all(self.run_merge() == 8.5 * np.arange(1, 7)[:, None]))
        self.scale[0] = np.nan
        with self.assertRaises(ValueError):
            self.run_merge()


class Exchange(unittest.TestCase):
    def test_post(self):
        shards = np.arange(8 * 6 * 640, dtype=np.uint16).reshape(8, 6, 640)
        stamps = np.array([[(7, rank, i) for i in range(30)] for rank in range(8)])
        expected = np.concatenate(list(shards), axis=1)
        np.testing.assert_array_equal(gather_post(shards, stamps, 7), expected)
        for field in range(3):
            stale = stamps.copy()
            stale[5, 26, field] -= 2
            with self.assertRaises(ValueError):
                gather_post(shards, stale, 7)

    def test_head_coverage(self):
        usage = np.zeros((6, 16160), dtype=np.uint8)
        for vector, wave, rows, columns in waves():
            usage[rows, columns] += 1
            self.assertEqual(rows.start, vector % 2 * 3)
            self.assertEqual(columns.stop - columns.start, 256 if wave < 2 else
                             (96 if vector >= 46 else 192 if vector < 26 else 128))
        self.assertTrue(np.all(usage == 1))
        for col in range(0, 16160, 64):
            self.assertEqual(sorted(panels(col)), list(range(20)))
        self.assertEqual(panels(768), list(reversed(range(20))))
        self.assertEqual(panels(16128), panels(0))

    def test_wave_peers(self):
        for vector in range(48):
            steps = [list(peers(rank, vector)) for rank in range(8)]
            for rank, plan in enumerate(steps):
                self.assertEqual({src for _, src in plan}, set(range(8)) - {rank})
                for i, (dest, _) in enumerate(plan):
                    self.assertEqual(steps[dest][i][1], rank)

    def test_gather(self):
        rng = np.random.default_rng(17)
        logits = rng.integers(65536, size=(8, 6, 16160), dtype=np.uint16)
        stamps = np.full((8, 48, 3), 8)
        expected = np.concatenate(list(logits), axis=1)
        for rank in range(8):
            np.testing.assert_array_equal(gather_vocab(rank, logits, stamps, 8), expected)
        stamps[0, 47, 2] -= 2
        with self.assertRaises(ValueError):
            gather_vocab(1, logits, stamps, 8)


if __name__ == "__main__":
    unittest.main()
