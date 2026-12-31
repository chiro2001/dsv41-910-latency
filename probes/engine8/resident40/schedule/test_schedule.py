import unittest
from collections import Counter
from dataclasses import replace
from itertools import product
from xml.etree import ElementTree

from demo import report
from interleave import RankLog, score, williams
from pipeline import Task, critical_path, replay


class RotationTests(unittest.TestCase):
    def test_all_predecessors_and_positions(self):
        for n in range(2, 65):
            names = [str(i) for i in range(n)]
            plan = williams(names)
            count = 1 + n % 2
            width = 2 * n + 1
            self.assertEqual(len(plan), width * n * count)
            pairs = Counter()
            positions = Counter()
            for rep in range(n * count):
                block = plan[rep * width:(rep + 1) * width]
                order = [item.name for item in block[1::2]]
                self.assertCountEqual(order, names)
                self.assertEqual(block[0], (rep, order[0], "warmup"))
                if rep % 2:
                    self.assertEqual(order, previous[::-1])
                previous = order
                for j, name in enumerate(order):
                    self.assertEqual(block[2*j + 1], (rep, name, "mixed"))
                    self.assertEqual(block[2*j + 2], (rep, name, "steady"))
                    pairs[block[2*j].name, name] += 1
                    positions[j, name] += 1
            self.assertEqual(pairs, dict.fromkeys(product(names, names), count))
            self.assertEqual(positions, dict.fromkeys(product(range(n), names), count))

    def test_invalid_names(self):
        for names in ([], ["a"], ["a", "a"]):
            with self.assertRaises(ValueError):
                williams(names)


NAMES = ("ref", "candidate")


def frame(seed=1, index=0, gain=3):
    logs = []
    checks = ((b"route", b"output"),) * 2
    for rank in range(8):
        events = []
        for call in williams(NAMES):
            us = None
            if call.mode != "warmup":
                # 对照在路 0 最慢，候选在路 7 最慢。候选混排两轮分别为 12 和 12。
                if call.name == "ref":
                    us = (10, 20)[call.round] if rank == 0 else 1
                elif rank == 7:
                    us = 15 - gain + (call.mode == "steady")
                else:
                    us = 1
            events.append((call, us))
        logs.append(RankLog(rank, (128, seed, index), b"input", b"route",
                            checks, checks, tuple(events)))
    return logs


class ScoreTests(unittest.TestCase):
    def test_max_before_pairing(self):
        scores = score(NAMES, [frame()])
        mixed = scores["candidate", 128, "mixed"]
        self.assertEqual((mixed["wins"], mixed["pairs"]), (1, 2))
        self.assertEqual(mixed["median_pair_us"], 3)
        self.assertEqual(mixed["p95_gain_by_frame_us"], 7.5)
        self.assertEqual(scores["candidate", 128, "steady"]["paired_gain_us"], 2)

    def test_weight_by_seed(self):
        rows = [frame(), frame(index=1), frame(seed=2, gain=-3)]
        result = score(NAMES, rows)["candidate", 128, "mixed"]
        self.assertEqual(result["seed_gain_us"], {1: 3, 2: -3})
        self.assertEqual(result["seed_equal_weight_us"], 0)
        self.assertEqual(result["paired_gain_us"], 1)

    def test_incomplete_or_duplicate(self):
        logs = frame()
        for batch in ([], [logs[:-1]], [logs, logs], [logs[1:] + [logs[1]]]):
            with self.assertRaises(ValueError):
                score(NAMES, batch)

    def test_mismatch(self):
        log, *rest = frame()
        wrong = (log.before[0], (b"route", b"wrong"))
        for change in (dict(inputs=b"other"), dict(route=b"other"), dict(after=wrong),
                       dict(frame=(128, 9, 0)), dict(before=wrong, after=wrong),
                       dict(events=log.events[:-1]), dict(events=log.events[::-1])):
            with self.assertRaises(ValueError):
                score(NAMES, [[replace(log, **change), *rest]])

    def test_invalid_samples(self):
        log, *rest = frame()
        for bad in (None, True, 0, -1, float("inf"), float("nan")):
            events = list(log.events)
            events[1] = (events[1][0], bad)
            with self.assertRaises(ValueError):
                score(NAMES, [[replace(log, events=tuple(events)), *rest]])


class ReplayTests(unittest.TestCase):
    def test_edges_and_critical_path(self):
        spans = replay(lambda task: 1, prefetch=True)
        for layer, rank in product(range(40), range(8)):
            gate = spans[Task(layer, rank, "门控")]
            self.assertEqual(gate.parents, (Task(layer, rank, "POST"),))
            recv = spans[Task(layer, rank, "收齐")]
            self.assertEqual(recv.parents, tuple(Task(layer, r, "发布头") for r in range(8)))
            if layer:
                read = spans[Task(layer, rank, "读权重")]
                stage = "出口" if layer in (1, 14) else "W2"
                self.assertEqual(read.parents, (Task(layer - 1, rank, stage),))
        for item in spans.values():
            self.assertEqual(item.start, max((spans[p].end for p in item.parents), default=0))
        path = critical_path(spans)
        self.assertEqual(len(path), max(s.end for s in spans.values()))
        self.assertEqual(path[-1].stage, "出口")

    def test_cross_rank_wait(self):
        spans = replay(lambda t: 30 if t == Task(2, 6, "准备") else 1)
        self.assertEqual(spans[Task(2, 0, "收齐")].start, spans[Task(2, 6, "发布头")].end)
        self.assertIn(Task(2, 6, "准备"), critical_path(spans))

    def test_embedded_charts(self):
        page = "\n".join(report())
        charts = page.split("<svg ")[1:]
        self.assertEqual(len(charts), 40)
        for text in charts:
            svg = ElementTree.fromstring("<svg " + text.split("</svg>")[0] + "</svg>")
            self.assertEqual(len(svg.findall("text")), 8)
            self.assertTrue(all(float(rect.get("width")) > 0 for rect in svg.findall("rect")))


if __name__ == "__main__":
    unittest.main()
