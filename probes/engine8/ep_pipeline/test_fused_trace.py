import unittest
import numpy as np

from fused_trace import extract, summarize


def stream(length=128, rounds=10, delay=0):
    t = 0
    rows = []

    def emit(name, duration=1):
        nonlocal t
        rows.append((float(t), name, duration))
        t += duration

    for _ in range(rounds):
        for j in range(40):
            if j not in {0, 1, 2, 8, 14, 20} and (length == 128 or j not in {24, 28, 32, 36}):
                emit("Z9bridge147ILi6E")
            emit("lx_wo8b")
            emit("Z9gate165_2ILb1E")
            emit("Z7pair_upILj1233E")
            emit("Z8quad_act")
            emit("Z4sd84")
            emit("Z11lx_ep8_gemmILj2304")
            t += delay
            emit("ZN6epjoin10lx_ep8_sumILi6E")
        emit("prepare6")
        for _ in range(3):
            emit("lx_wo8b")
            emit("Z11lx_ep8_gemmILj2304")
    return rows


class FusedTrace(unittest.TestCase):
    def test_trim_and_ties(self):
        for length in (128, 2048):
            fast = extract(stream(length), length)
            slow = extract(stream(length, delay=4), length)
            self.assertEqual(fast.shape, (3, 40, 9))
            result = summarize([fast]*6 + [slow]*2)
            self.assertEqual(result["slow_lanes"], 240)
            self.assertAlmostEqual(result["slow_excess_us"]["w2_to_combine"], 3.)
            self.assertEqual(result["slow_w2_kernel_excess_us"], 0)
            self.assertEqual(result["to_wo_b_us"]["cross_step"], 7.)
            self.assertEqual(result["to_wo_b_us"]["short_bridge"], int(length == 128))

    def test_missing_or_wrong(self):
        for name in ("prepare6", "Z4sd84", "Z8quad_act", "Z9bridge147ILi6E",
                     "lx_wo8b", "Z11lx_ep8_gemmILj2304"):
            s = stream()
            del s[[i for i, v in enumerate(s) if v[1] == name][4]]
            with self.assertRaises(ValueError, msg=name):
                extract(s, 128)
        with self.assertRaises(ValueError):
            extract(stream(128), 2048)
        with self.assertRaises(ValueError):
            extract(stream(rounds=7), 128)

    def test_invalid_ranks(self):
        x = extract(stream(), 128)
        for samples in [[x]*7, [x]*7+[x[1:]], [x]*7+[np.full_like(x, np.nan)]]:
            with self.assertRaises(ValueError):
                summarize(samples)

    def test_crossing_shared_branch(self):
        rows = [(t, k, 7 if k == "Z4sd84" else d) for t, k, d in stream()]
        with self.assertRaises(ValueError):
            extract(rows, 128)


if __name__ == "__main__":
    unittest.main()
