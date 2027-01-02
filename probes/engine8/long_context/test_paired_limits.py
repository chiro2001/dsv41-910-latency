from dataclasses import replace
import unittest

from paired_limits import boundary, load, read, report


class CapacityTest(unittest.TestCase):
    def test_cases(self):
        scores = list(report(read(), load))
        self.assertEqual(len(scores), 8)
        self.assertTrue(all(r[3:5] == [1048576, 2] for r in scores))
        self.assertTrue(all(r[-1] == 0 for r in scores))
        self.assertEqual(scores[0][8], 180.586849)
        self.assertEqual(scores[-1][10], 70.861517)

    def test_failures(self):
        for k, v in (('run', 3069), ('input', 131072), ('sent', 255), ('limit', 524288),
                     ('paired', 0), ('preemptions', 1), ('cached', 42), ('verified', 567),
                     ('rejected_sizes', 1), ('min_free_mib', 1023), ('peak_growth_ppm', 20001)):
            rows = list(read())
            rows[2][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                boundary(rows)
        rows = list(read())
        for data in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                boundary(data)

    def test_mismatched_streams(self):
        for field in ({'limit': 525440}, {'batch_accepted': 211}):
            def bad(output):
                for r in load(output):
                    yield replace(r, **field) if r.run == 3220 and r.sessions == 1 else r
            with self.assertRaises(ValueError):
                list(report(read(), bad))

    def test_threshold(self):
        # 每个单流样本的 255 个 token 在 425 ms 内发出恰好为 600 token/s。
        def time_at(offset):
            def fake(k):
                for r in load(k):
                    if r.run == 3220 and r.sessions == 1:
                        r = replace(r, elapsed_ns=425000000+offset, joint_ns=425000000+offset)
                    yield r
            return list(report(read(), fake))[0][-1]
        self.assertEqual(time_at(0), 1)
        self.assertEqual(time_at(1), 0)
