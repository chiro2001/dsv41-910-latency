"""合成负例、历史回放和首轮名单复核。"""
import csv
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from compare import compare, select
from tiering import (
    CASES, CONTROLS, FIELDS, audit_pair, combine, history, plan, promote,
    ranking, read_batches, rounds, work,
)


def frame(gains, samples=None):
    n = samples or rounds(len(gains) + len(CONTROLS))
    data = {}
    for build, gain in {600: -20, 813: -10, 1030: 0, **gains}.items():
        series = gain if isinstance(gain, tuple) else (gain,) * 4
        data[build] = {case: (Decimal(100-x), Decimal(120-x), n)
                       for case, x in zip(CASES, series)}
    return data


class Tiering(unittest.TestCase):
    def test_explore_pool(self):
        first = ranking({77: frame({1: 11, 2: 10, 3: 9, 4: 8, 5: 7, 6: 6})})
        x = promote(first, 101, 77, k=1, explore_pool=[5, 6])
        self.assertEqual(x["top"], [1])
        self.assertEqual(set(x["explore"] + x["extra"]), {5, 6})
        self.assertEqual(len(x["builds"]), 6)

    def test_no_fallback_exploration(self):
        first = ranking({77: frame({1: 10, 2: 9, 3: 8, 4: 7})})
        x = promote(first, 5, 77, k=1, explore_pool=[1])
        self.assertEqual(x["explore"], [])
        self.assertEqual(x["builds"], [1, 600, 813, 1030])
        y = promote(first, 5, 77, k=1, explore_pool=[1, 4], protect=[4], audit=True)
        self.assertEqual(y["explore"], [])
        self.assertEqual(set(y["builds"]), set(first))

    def test_bad_explore_pool(self):
        first = ranking({77: frame({1: 10, 2: 9, 3: 8, 4: 7})})
        for pool in ([1, 1], [1, 99]):
            with self.assertRaises(ValueError):
                promote(first, 5, 77, k=1, explore_pool=pool)

    def test_order(self):
        f = frame({42: (2, 3, 3, 4), 41: (2, 4, 3, 3), 2: 2, 9: (1, 20, 20, 20)})
        scores = ranking({1: f})
        self.assertEqual(list(scores)[:5], [41, 42, 2, 9, 1030])
        self.assertEqual(scores[41]["average"], 3)
        self.assertEqual(next(iter(ranking({1: frame({55: -1})}))), 1030)

    def test_seed_weight_and_tail(self):
        x = frame({7: (9, 9, 8, 7)}, 40)
        y = frame({7: (1, 1, 2, 3)}, 4)
        y[7][CASES[0]] = Decimal(99), Decimal(155), 4
        r = ranking({21: x, 23: y})[7]
        self.assertEqual((r["floor"], r["worst"], r["p95"], r["worst_p95"]), (5, 1, -13, -35))

    def test_leakage_and_miss(self):
        x = frame({b: b for b in range(1, 11)})
        y = frame({b: 80 if b == 1 else 0 for b in range(1, 11)})
        before = plan({1: x}, 10, [2])
        report = audit_pair(10, {1: x, 2: y})
        self.assertEqual(report["joint"]["rank"], 10)
        self.assertEqual(report["joint"]["sets"]["top5"]["regret"], Decimal("35.5"))
        self.assertEqual(report["other"]["sets"]["top5"]["regret"], 80)
        y[10] = y[1]
        self.assertEqual(plan({1: x}, 10, [2]), before)
        self.assertEqual(audit_pair(10, {1: x, 2: y})["joint"]["rank"], 1)

    def test_retention(self):
        data = {1: frame({b: b for b in range(1, 16)})}
        p = plan(data, 23, [3], protect=(1, 2))
        self.assertTrue(CONTROLS | {1, 2} <= set(p["controls"]))
        self.assertEqual(p["top"], [15, 14, 13, 12, 11])
        self.assertEqual(len(p["builds"]), 12)
        self.assertEqual(len(set(p["explore"] + p["extra"])), 2)
        self.assertEqual(p["samples"], 12)
        self.assertEqual(len(plan(data, 23, [3], audit=True)["builds"]), 18)
        self.assertEqual(plan({1: frame({1: 1, 2: 2})}, 4, [2])["samples"], 10)
        with self.assertRaises(ValueError):
            promote(ranking(data), 23, 1, protect=(88,))

    def test_combine(self):
        data = {1: frame({b: b for b in range(1, 12)})}
        p = plan(data, 24, [3, 5])
        f = {b: data[1][b] for b in p["builds"]}
        self.assertEqual(next(iter(combine(data, {3: f, 5: f}, p))), 11)
        with self.assertRaises(ValueError):
            combine(data, {3: f, 5: f}, p, base=600)
        for follow in ({3: f}, {1: f, 3: f}, {3: f, 5: data[1]}, {3: {}, 5: f}):
            with self.assertRaises(ValueError):
                combine(data, follow, p)
        for invalid in ([], [1], [3, 3], [-1]):
            with self.assertRaises(ValueError):
                plan(data, 24, invalid)
        with self.assertRaises(ValueError):
            plan({1: f, 2: f}, 24, [3])

    def test_even_cost_and_audit(self):
        self.assertEqual([rounds(n) for n in (8, 9, 10)], [8, 18, 10])
        f = frame({1: 1, 2: 2}, 20)
        self.assertEqual(work(f, list(f)[:4], True), work(f, list(f)[:4])*8/20)
        self.assertEqual(work(f, []), 0)
        self.assertEqual(work(f, f, True), work(f, f))
        result = history({1: {1: f, 2: f}}, audit_every=1)
        self.assertEqual(result["lower_first"]["work"]["keep3"]["saved_pct"], 0)
        with self.assertRaises(ValueError):
            history({1: {1: f}})
        with self.assertRaises(ValueError):
            ranking({1: f, 2: frame({1: 1})})

    def test_bad_csv(self):
        rows = [[10, b, l, 1, m, n, t, p, 100-t]
                for b, d in frame({4: 5}).items() for (m, l), (t, p, n) in d.items()]
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)

            def load(records):
                with (folder/"quick-test.csv").open("w", newline="", encoding="utf-8") as target:
                    writer = csv.writer(target)
                    writer.writerow(FIELDS.split())
                    writer.writerows(records)
                return read_batches(folder)

            self.assertEqual(load(rows)[10][1], frame({4: 5}))
            for bad in (rows[:-1], rows + [rows[0]], rows[4:],
                        [r[:5]+[3]+r[6:] for r in rows],
                        [r[:2]+[512]+r[3:] for r in rows]):
                with self.assertRaises(ValueError):
                    load(bad)
            for col, value in ((6, "nan"), (7, -1), (8, 100), (4, "unknown"), (5, 0)):
                bad = [r[:] for r in rows]
                bad[0][col] = value
                with self.assertRaises(ValueError):
                    load(bad)

    def test_compare_consistency(self):
        folder = Path(__file__).resolve().parent
        batches = read_batches(folder)
        frames = select(folder, batches)
        for run, batch in batches.items():
            if len(batch) != 2:
                continue
            group = {k: v for k, v in frames.items() if k[0] == run}
            for scope in [batch, *({s: data} for s, data in batch.items())]:
                data = {k: v for k, v in group.items() if k[1] in scope}
                for b, score in ranking(scope).items():
                    _, gains, worst = compare(data, 1030, b)
                    expected = (min(gains[:4]), sum(gains[:4])/4, min(gains[4:]), *worst)
                    for x, y in zip(score.values(), expected):
                        self.assertAlmostEqual(float(x), y, places=7)

    def test_history_snapshot(self):
        source = read_batches(Path(__file__).resolve().parent)
        old = {n: b for n, b in source.items() if n <= 1691}
        self.assertEqual(len(old), 50)
        h = history(old)
        self.assertEqual(h["skipped"], {1489: 4, 1640: 1})
        for key, one, other in (("lower_first", 38, 48), ("higher_first", 43, 42)):
            x = h[key]
            self.assertEqual(x["batches"], 48)
            self.assertEqual(x["joint"]["top1"]["hits"], one)
            self.assertEqual(x["joint"]["top5"]["hits"], 48)
            self.assertEqual(x["other"]["top5"]["hits"], other)
            self.assertLess(x["joint"]["top5"]["worst_p95"], 0)


if __name__ == "__main__":
    unittest.main()
