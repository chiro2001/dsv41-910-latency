import unittest

import numpy as np

from tail_draft import (
    VOCAB, draft_chain, guarded_prefix, prepare, unpack_gate, verify_transition,
)


def frame(n=2, p=126):
    return prepare(np.arange(p, p+6, dtype=np.int64), [1, 2, 3, 4, 5],
                   list(range(1, n)) + [42], 6-n, np.arange(64, dtype=np.int32),
                   123, 0.75, stride=256)


class TestDraft(unittest.TestCase):
    def test_reject_everywhere(self):
        for n in range(1, 7):
            x = frame(n)
            self.assertEqual(x.ids.tolist(), [42] + [128799]*4)
            self.assertEqual(x.context_positions.tolist(), list(range(126, 126+n)) + [0]*(6-n))
            self.assertEqual(x.context_slots.tolist(), [-1, -1] + [
                i + 256 if i+2 < n else -1 for i in range(4)])
            self.assertEqual(x.sample_positions.tolist(), list(range(127+n, 132+n)))
        self.assertEqual(frame().query_slots.tolist(), list(range(256, 261)))
        x = frame(5, 8186)
        self.assertEqual(x.query_positions.tolist(), [8191]*5)
        self.assertEqual(x.query_slots.tolist(), [63*256+127, -1, -1, -1, -1])
        self.assertEqual(x.sample_positions.tolist(), list(range(8192, 8197)))
        self.assertEqual(x.length, 8192)
        with self.assertRaises(ValueError):
            prepare(np.arange(6), [1]*5, [2, 3], 4, np.arange(64), 0, 1)

    def test_chain(self):
        base = np.zeros((5, VOCAB), np.uint16)
        base[:, :2] = (0x3f80, 0x3f81)
        table = np.zeros((VOCAB, 256), np.uint16)
        table[42, 0] = 100
        table[:4, 0] = [101, 102, 103, 104]
        out = np.full((1, 5), -1, np.int64)
        cache = np.full((1, 5, VOCAB), 1, np.uint16)

        def bias(i, emb):
            self.assertEqual(emb[0], 100+i)
            delta = np.zeros(VOCAB, np.uint16)
            delta[:2] = 0x3b80  # 2^-8，刚好是此区间 BF16 相邻值间距的一半。
            return delta

        def sample(row, temp, seed, pos, step):
            self.assertEqual((temp, seed, pos), (0.75, 123, 129+step))
            self.assertEqual(row.ctypes.data, cache[0, step].ctypes.data)
            self.assertEqual(out[0, :step].tolist(), list(range(step)))
            return step

        draft_chain(frame(), base, table, bias, sample, cache, out)
        self.assertEqual(out.tolist(), [[0, 1, 2, 3, 4]])
        self.assertEqual(cache[0, :, :2].tolist(), [[0x3f80, 0x3f82]] * 5)
        self.assertFalse(cache[:, :, 2:].any())

    def test_prefix_brackets(self):
        # 左到右累加会丢掉所有半 ULP，树内先合并小值可保留一部分。
        mass = np.full(1024, 2**-24, np.float32)
        mass[0] = 1
        fast, path = guarded_prefix(mass, 0.5)
        self.assertEqual(path, "fast")
        tree, path = guarded_prefix(mass, 1.)
        self.assertEqual(path, "tree")
        self.assertNotEqual(tree[-1], np.cumsum(mass)[-1])
        self.assertFalse(np.array_equal(fast, tree))

        def scan(x):
            if len(x) == 1:
                return x
            a, b = np.split(x, 2)
            first = scan(a)
            return np.concatenate([first, scan(b) + first[-1]])

        local = np.stack([scan(x) for x in mass.reshape(32, 32)])
        local[1:] += scan(local[:, -1])[:-1, None]
        np.testing.assert_array_equal(tree.view(np.uint32), local.ravel().view(np.uint32))
        for bad in (-0., -1., 1.5, 2**-130):
            mass[-1] = bad
            with self.assertRaises(ValueError):
                guarded_prefix(mass, 1.)
            self.assertEqual(guarded_prefix(mass, 1., backend_scan=np.cumsum)[1], "backend")

    def test_transition(self):
        tx = [[2, 1, 0, 0, 0, 0] for _ in range(5)]
        checks = [[3, 3, 0, 0, 0, 0, 1, 0] for _ in range(5)]
        self.assertEqual(verify_transition(3, [1]*5, tx, checks), 2)
        for row in (tx[-1], checks[-1]):
            for i in range(len(row)):
                row[i] += 4
                with self.assertRaises(ValueError):
                    verify_transition(3, [1]*5, tx, checks)
                row[i] -= 4

    def test_gate(self):
        ids = [16, 3, 127] * 5
        payload = ids + [0] + [1]*5 + [0]*3 + [0, 19, 255]*5 + [0] + [1, 8, 0, 0]*5 + [0]*4
        self.assertEqual(unpack_gate(payload, 1), ids)
        self.assertEqual(unpack_gate(np.array(payload, np.int32), 1), ids)
        for index in range(15, 64):
            changed = payload.copy()
            changed[index] ^= 1
            with self.assertRaises(ValueError):
                unpack_gate(changed, 1)
