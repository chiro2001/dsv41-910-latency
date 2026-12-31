"""用合成入口、计数和样本检验配对协议。"""

import hashlib
import unittest

from step_ledger import audit_pair


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def fixture(mode):
    requests, single = [], []
    epoch = 2
    for length, limit in ((128, 512), (2048, 0)):
        for i, seed in enumerate(range(77, 81)):
            steps = 48 + i
            drafts = steps - i % 2
            epoch += steps
            counters = {"vllm:spec_decode_num_drafts": drafts,
                        "vllm:spec_decode_num_accepted_tokens": 255 - drafts,
                        "vllm:spec_decode_num_draft_tokens": drafts * 5}
            args = dict(prompt=length, seed=seed, tokens=256, temperature=1)
            output = digest((seed, length))
            details, coverage = [], []
            for rank in range(8):
                rows = [dict(t=length, k=0, new=1, draft_graph=5)]
                rows.extend(dict(t=6, k=5, new=0, target_graph=6, draft_graph=5, graph_limit=limit)
                            for _ in range(steps))
                rows.append(dict(t=0, k=0, new=0))
                joint = dict(mode=mode, seen=epoch, project=epoch, gather=epoch, epoch=epoch,
                             proof=[0, 0, epoch, epoch] if mode == "check" else [], lanes=48, errors=0)
                ga = dict(joint=steps, calls=0, errors=0, preflight=3,
                          joint_refs=steps if mode == "check" else 0,
                          generation=3 + (epoch if mode == "check" else 0))
                details.append(dict(rank=rank, rows=rows, sha256=digest("library"), epochs=[epoch] * 72,
                                    joint=joint, ga=ga, epoch_other_nonzero=0, fault_nonzero=0,
                                    fallbacks=0, instrumented=mode == "check"))
                coverage.append(dict(eligible=steps, joined=steps, single=steps-1, fallback=0,
                                     checked=0, audited=0, captures=0, table_checks=0))
            requests.append(dict(**args, prompt_sha256=digest(length), output_sha256=output,
                                 counters=counters, ttft_ms=10+i, details=details))
            single.append(dict(**args, sha256=output, counters=counters.copy(), mode="single",
                               library_sha256=digest("library"), instrumented=False,
                               coverage=coverage, step_ms=[1+i] * (steps-7)))
    return dict(sha256=digest("library"), start_epoch=2, requests=requests), single


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.check, _ = fixture("check")
        self.on, self.single = fixture("on")
        self.rank = self.on["requests"][1]["details"][7]

    def audit(self):
        return audit_pair(self.check, self.on, self.single)

    def test_pooled_intervals_and_acceptance(self):
        self.single.reverse()  # 按请求键配对
        self.single[-1]["step_ms"][:9] = range(5, 14)
        report = self.audit()
        self.assertEqual(report[128]["n"], 170)
        self.assertEqual(report[128]["p95_ms"], 5)
        long = report[2048]
        expected = (41+42*2+43*3+44*4) / 170
        self.assertAlmostEqual(long["mean_ms"], expected)
        self.assertAlmostEqual(long["normalized_tps"], 4661 / expected)
        self.assertAlmostEqual(long["acceptance"], 4*255 / (48+48+50+50))
        self.assertEqual(long["ttft_ms"], 11.5)

    def test_rank_failures(self):
        for key, bad in (("rank", 1), ("fallbacks", 1), ("fault_nonzero", 1),
                         ("epoch_other_nonzero", 1), ("instrumented", True),
                         ("epochs", [0]*72), ("epochs", self.rank["epochs"][:-1]),
                         ("sha256", digest("different"))):
            with self.subTest(key=key):
                old = self.rank[key]
                self.rank[key] = bad
                with self.assertRaises(ValueError):
                    self.audit()
                self.rank[key] = old

    def test_missing_graph(self):
        self.rank["rows"][4]["target_graph"] = None
        with self.assertRaisesRegex(ValueError, "图回退"):
            self.audit()

    def test_reference_proof(self):
        joint = self.check["requests"][0]["details"][3]["joint"]
        joint["proof"][0] = 1
        with self.assertRaisesRegex(ValueError, "证明"):
            self.audit()

    def test_reference_in_timing(self):
        self.rank["ga"]["joint_refs"] = 1
        with self.assertRaisesRegex(ValueError, "joint_refs"):
            self.audit()

    def test_distinct_library(self):
        self.check["sha256"] = digest("another")
        with self.assertRaisesRegex(ValueError, "设备库"):
            self.audit()

    def test_wrong_output(self):
        self.on["requests"][0]["output_sha256"] = digest("wrong")
        with self.assertRaisesRegex(ValueError, "输出"):
            self.audit()

    def test_duplicate_or_missing_requests(self):
        self.check["requests"].pop()
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            self.audit()
        self.check, _ = fixture("check")
        self.single[-1] = self.single[0]
        with self.assertRaisesRegex(ValueError, "重复"):
            self.audit()

    def test_invalid_timing(self):
        row = self.single[0]
        for key, bad in (("library_sha256", digest("other")), ("instrumented", True),
                         ("mode", "check-single"), ("step_ms", row["step_ms"][3:-3]),
                         ("step_ms", [float("nan")]*41), ("step_ms", [0]*41)):
            with self.subTest(key=key):
                old = row[key]
                row[key] = bad
                with self.assertRaises(ValueError):
                    self.audit()
                row[key] = old

    def test_single_coverage_or_counter_mismatch(self):
        row = self.single[0]
        row["coverage"][4]["checked"] = 1
        with self.assertRaisesRegex(ValueError, "checked"):
            self.audit()
        row["coverage"][4]["checked"] = 0
        row["counters"]["vllm:spec_decode_num_accepted_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "接受"):
            self.audit()
