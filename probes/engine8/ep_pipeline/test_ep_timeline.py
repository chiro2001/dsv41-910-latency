"""Offline tests for synthetic routing, marker order and diagnostic source generation."""
import unittest

import numpy as np

import adaptive
import layout
import mix
import pair_layout
import replay_layout
import route_clock
import route_report
import timeline


class TestPipeline(unittest.TestCase):
    def test_branches(self):
        for trace in (True, False):
            code = mix.source(trace)
            self.assertEqual('#define EP_TRACE 1' in code, trace)
            self.assertEqual(code.count('<<<24,nullptr,stream>>>'), 6)
            self.assertIn('clock.mark(11+2*i)', code)
        self.assertIn('if(split)', adaptive.source())
        route = route_clock.source()
        self.assertIn('r.finish(log,54,0)', route)
        self.assertIn('r.finish(log,18,0)', route)
        self.assertIn('r.finish(log,0,mask)', route)

    def test_mask_and_transfer(self):
        # All 36 distinct, including bit 31 in each low half.
        x = np.arange(12, 48, dtype=np.int32).reshape(1, 1, 6, 6).repeat(40, axis=1)
        order = layout.calibrate(x)
        v = {str(c): layout.prepare(x, order, c)[0] for c in (0, 2, 3, 8)}
        replay_layout.validate(v)
        v['2'][0, 0, 36] ^= 1
        with self.assertRaises(ValueError):
            replay_layout.validate(v)
        plan = pair_layout.prepare(x, order, 3)
        self.assertTrue(np.all(plan[0, 2, ..., 48] == -3))
        self.assertTrue(np.all(plan[1, 2, ..., 48] == 3))
        self.assertTrue(np.all(plan[0, 2, ..., 49] == 33))
        self.assertTrue(np.all(plan[1, 2, ..., 49] == 0))
        # Six hits for one expert must stay local, never truncate the rows.
        x[:] = np.arange(6)
        plan = pair_layout.prepare(x, layout.calibrate(x), 3)
        self.assertTrue(np.all(plan[:, 2, ..., 48] == 0))
        x[..., 0] = x[..., 1]
        with self.assertRaises(ValueError):
            layout.validate(x)

    def test_lane_ranges(self):
        for wide in (False, True):
            rows = []
            for i in range(72):
                seq = list(range(8 if i < 24 else 11))
                if i >= 68:
                    pos = 11 if wide else 9
                    seq[pos:pos] = list(range(11, 15))
                row = [None]*16
                for t, col in enumerate(seq+[15]):
                    row[col] = t
                rows.append(row)
            frame = timeline.read_frame(rows, wide)
            self.assertEqual(timeline.metrics(frame), [1]*7)
            self.assertEqual(len(timeline.export(frame, 50)['traceEvents']), 808)
            rows[68][12] = -1
            with self.assertRaises(ValueError):
                timeline.read_frame(rows, wide)

    def test_independent_origins(self):
        x = np.zeros((8, 40, 2, 74, 6), np.int64)
        for g, a, b in [(slice(18), 3, 30), (slice(18, 54), 33, 43), (slice(54, 74), 44, 64)]:
            x[..., g, 1] = a
            x[..., g, 4] = b
        x[..., 0, 5] = 0x800000008001
        x[..., 1:5] += 123456*np.arange(8)[:, None, None, None, None]
        n, times = route_report.measure(x)
        self.assertTrue((n == 3).all())
        self.assertTrue((times["total"] == 61).all())
        self.assertTrue((times["gap1"] == 3).all())
        x[2, 0, 0, 54, 1] -= 10
        with self.assertRaises(ValueError):
            route_report.measure(x)


if __name__ == '__main__':
    unittest.main()
