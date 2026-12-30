"""四路局部图回放的逐帧检查。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from quad_audit import compare


class QuadAudit(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.routes = {}
        # 前四路有 30 个命中，但每层只有 5 个不同专家。
        # 后四路有 6 个不同专家，故选后四路，命中位于相对第 2 路。
        for length in (128, 2048):
            file = self.root / f"{length}.npy"
            layer = np.array([[0, 1, 2, 3, 4, 288+i] for i in range(6)], np.int32)
            np.save(file, np.tile(layer, (16, 40, 1, 1)), allow_pickle=False)
            self.routes[length] = file
        for rank in range(4):
            rows = [[n, i, (i+1)*240 if rank == 2 else 0,
                     [[2., 2., 3., 2., 2., 2.], [1., 1., 1., 2., 1., 1.]]]
                    for n in (128, 2048) for i in range(16)]
            self.write(rank, rows)

    def write(self, rank, rows):
        (self.root / f"times-{rank}.jsonl").write_text(
            "".join(json.dumps(r)+"\n" for r in rows))

    def test_statistics(self):
        result, = compare([self.root], self.routes)
        for n in (128, 2048):
            self.assertEqual(result[n][1], dict(n=16, mean_ms=1., p95_ms=1., delta_us=-1000., wins=16))

    def test_all_shards(self):
        rows = list(map(json.loads, (self.root / "times-0.jsonl").read_text().splitlines()))
        for rank, count in enumerate([1200, 0, 0, 0, 0, 0, 240, 0]):
            self.write(rank, [[n, i, (i+1)*count, arms] for n, i, _, arms in rows])
        result, = compare([self.root], self.routes, 8)
        self.assertEqual(result[2048][1]["wins"], 16)
        self.assertRaises(ValueError, compare, [self.root], self.routes, 6)
        self.write(6, rows)
        with self.assertRaisesRegex(ValueError, "命中增量"):
            compare([self.root], self.routes, 8)
        self.write(7, [[n, i, (i+1)*240, arms] for n, i, _, arms in rows])
        with self.assertRaisesRegex(ValueError, "输入路由"):
            compare([self.root], self.routes, 8)

    def test_bad_sample(self):
        path = self.root / "times-2.jsonl"
        original = path.read_text()
        for pos, value in ((1, 2), (2, 239), (3, [[2.]*6, [2.]*6]),
                           (3, [[2.]*6, [0.]*6]), (3, [[2.]*6, [1.]*5])):
            with self.subTest(pos=pos, value=value):
                rows = list(map(json.loads, original.splitlines()))
                rows[0][pos] = value
                self.write(2, rows)
                self.assertRaises(ValueError, compare, [self.root], self.routes)

    def test_route_mismatch(self):
        file = self.routes[2048]
        sample = np.load(file, allow_pickle=False)
        sample[0, 0, :, 5] -= 48
        np.save(file, sample)
        self.assertRaises(ValueError, compare, [self.root], self.routes)
        sample[0, 0, 0, 0] = 1
        np.save(file, sample)
        self.assertRaises(ValueError, compare, [self.root], self.routes)


if __name__ == "__main__":
    unittest.main()
