import unittest

import numpy as np

from tail_context import ContextHandoff, project, take_rows


def states():
    # 不同层、行和列有独立位型。额外一行不得转入投影。
    return [np.arange(7*5120, dtype=np.uint16).reshape(7, 5120) + i for i in range(3)]


def combine(x):
    # 人造投影使三层都影响结果。
    a, b, c = np.split(x, 3, axis=1)
    return project(x, lambda _: (a + b + c)[:, :640],
                   lambda y: np.concatenate([y + i for i in range(8)], 1),
                   lambda y: y ^ 0x8000, lambda y: y[:, :1536].copy())


class TestRows(unittest.TestCase):
    def test_both_tables(self):
        full = np.arange(6*129280, dtype=np.uint16).reshape(6, -1)
        local = full[:, 16160:32320].copy()
        for dtype in (np.int32, np.int64):
            idx = np.array([-6, 0, 3, 1, -1, 4], dtype=dtype)
            for x, result in zip((local, full), take_rows(local, full, idx)):
                self.assertFalse(np.shares_memory(x, result))
                np.testing.assert_array_equal(result, np.stack([x[i] for i in (0, 0, 3, 1, 5, 4)]))
            for bad in (-7, 6):
                idx[-1] = bad
                with self.assertRaises(IndexError):
                    take_rows(local, full, idx)
        with self.assertRaises(ValueError):
            take_rows(local, full, np.arange(12)[::2])


class TestContext(unittest.TestCase):
    def setUp(self):
        self.aux = states()
        self.log = []

        def submit(x):
            self.log.append("submit")
            return combine(x)

        def join(ticket):
            self.log.append("join")
            return ticket

        self.q = ContextHandoff(submit, join)

    def test_prefill_full_last(self):
        q, aux = self.q, self.aux
        staged = np.concatenate([x[:6] for x in aux], 1)
        self.assertIsNone(q.stage_prefill(lambda: None, 0))
        pre = q.stage_prefill(lambda: staged, 6)
        q.after_gather(1, aux)
        self.log.append("sample")
        full = q.consume(1, [x[:6] for x in aux], 6, 6, original=lambda _: pre)
        for x, y in zip(pre, full):
            np.testing.assert_array_equal(x, y)
        q.after_gather(2, aux)
        self.assertIsNone(q.consume(2, aux, 6, 0, original=lambda _: pre))
        with self.assertRaises(ValueError):
            q.verify(2, 2, 1)
        with self.assertRaises(ValueError):
            q.after_gather(3, aux)
        positions = np.arange(40, 48)
        slots = np.arange(24).reshape(3, 8) + 1
        cache = np.zeros((25, 3), np.uint16)

        def store(context, kv, pos, targets):
            self.assertIs(context, pre[0])
            self.assertIs(kv, pre[1])
            np.testing.assert_array_equal(pos, np.arange(40, 46))
            for layer, indices in enumerate(targets):
                cache[indices, layer] = kv[:, layer]

        q.write_last(positions, slots, [2, 0, 1], store)
        expected = np.zeros_like(cache)
        for layer, start in enumerate((17, 1, 9)):
            expected[start:start+6, layer] = pre[1][:, layer]
        np.testing.assert_array_equal(cache, expected)
        self.assertEqual(self.log, ["submit", "join", "submit", "sample", "join", "submit", "join"])
        proof = [0, 0, 0, 2, 3, 3, 3, 0, 2, 1, 1]
        q.verify(2, 2, 1, proof=proof)
        for i in range(len(proof)):
            bad = proof.copy()
            bad[i] ^= 1
            with self.assertRaises(ValueError):
                q.verify(2, 2, 1, proof=bad)
        with self.assertRaises(ValueError):
            q.write_last(positions, slots, [2, 0, 1], store)

    def test_mismatch(self):
        q, aux = self.q, self.aux
        q.after_gather(1, aux)
        with self.assertRaises(ValueError):
            q.after_gather(2, aux)
        for args in ((1, aux, 5, 0), (1, aux, 6, 5), (2, aux, 6, 6),
                     (1, aux[::-1], 6, 6), (1, aux, 6, 0)):
            with self.assertRaises(ValueError):
                q.consume(*args)
        aux[-1][5, -1] ^= 1
        with self.assertRaisesRegex(ValueError, "辅助状态"):
            q.consume(1, aux, 6, 6)

    def test_original_bits(self):
        for graph, field in ((6, 0), (6, 1), (0, 0), (0, 1)):
            q = ContextHandoff(combine, lambda x: x)
            q.after_gather(1, self.aux)
            ref = combine(np.concatenate([x[:6] for x in self.aux], 1))
            ref[field][5, -1] ^= 1
            with self.assertRaisesRegex(ValueError, "逐位不一致"):
                q.consume(1, self.aux, 6, graph, original=lambda _: ref)
