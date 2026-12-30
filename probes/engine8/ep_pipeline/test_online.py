import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from online_data import expected, paired_inputs, words
from online_engine import planner, route, scatter
from online_report import summary
from migration_report import audit
from stage_migration import patch_peer, patch_trace


class TestOnline(unittest.TestCase):
    def test_schedules(self):
        ids = np.arange(36).reshape(6, 6)
        ids.ravel()[35] = 48
        hot = np.array([[1, 0, 2], [47, 45, 3]])
        for side in range(2):
            inputs = words(ids, hot, 0, side)
            np.testing.assert_array_equal(inputs[:36], ids.ravel())
            self.assertEqual(inputs[60], 1+(2<<16))
            self.assertEqual(inputs[62], 0)
            self.assertEqual(inputs[63], side)
        owner = expected(ids, hot, 0, 0)
        helper = expected(ids, hot, 0, 1)
        self.assertEqual(owner[48], -3)
        self.assertEqual(owner[49], 32)
        self.assertEqual(helper[48], 3)
        self.assertEqual(helper[49], 1)
        self.assertEqual(helper[35], 0)
        self.assertEqual(helper.view(np.uint64)[18], 7<<48)
        self.assertEqual(owner.view(np.uint64)[18], 56)
        np.testing.assert_array_equal(owner[:3], [52, 51, 53])
        np.testing.assert_array_equal(helper[:3], [49, 48, 50])

    def test_replay(self):
        rng = np.random.default_rng(31)
        routes = np.array([rng.choice(384, 6, replace=False) for _ in range(3*40*6)]).reshape(3, 40, 6, 6)
        a, b = [paired_inputs(routes[:1], routes[1:], i) for i in range(2)]
        self.assertEqual(a.shape, (2, 4, 40, 64))
        np.testing.assert_array_equal(a[:, 3, :, 48], -b[:, 3, :, 48])
        self.assertTrue((np.abs(a[:, 3, :, 48]) <= 4).all())
        for i, side in enumerate((a, b)):
            raw, plan = side[:, 2], side[:, 3]
            np.testing.assert_array_equal(raw[..., 63], i)
            for j in range(6):
                mask = plan[..., 36+2*j:38+2*j].copy().view(np.uint64)[..., 0]
                codes = plan[..., j*6:j*6+6]
                bits = np.where(codes < 51, np.uint64(1) << (codes.astype(np.uint64) & 63), 0)
                np.testing.assert_array_equal(mask, bits.sum(-1))

    def test_generation(self):
        code = route()
        self.assertEqual(code.count('spare.SetGlobalBuffer'), 2)
        self.assertIn('v&128u', code)
        self.assertIn('hits|=128', code)
        self.assertIn('DataCopy(a,src,48)', planner())
        self.assertIn('table.GetValue(8+partner)', scatter())
        here = Path(__file__).resolve().parent
        peer = patch_peer((here.parent/'fast8/peer.py').read_text())
        trace = patch_trace((here.parents[2]/'runner/trace910.py').read_text())
        compile(peer, 'peer', 'exec')
        compile(trace, 'trace', 'exec')
        self.assertIn('14 if i==(r^1)', peer)
        self.assertIn('EP_MIGRATION_CHECK', trace)

    def test_reject_unaligned(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = dict(steps=2, checks=5, moved=2, aligned=40, generation=28,
                        times=[[4, 4], [4, 5], [3, 4], [2, 3], [3, 4]])
            for i in range(2):
                (path/f'rank{i}.json').write_text(json.dumps(data))
            self.assertEqual(summary(path)['wins'], [2, 1])
            data['aligned'] = 0
            for i in range(2):
                (path/f'rank{i}.json').write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                summary(path)

    def test_eight_rank_audit(self):
        def worker(rank, epoch):
            return dict(rank=rank, hooks=dict(
                peer8=dict(merged=120, errors=0, diff=0),
                bitmap910=dict(w1_grid=24, layers=40, captures=dict(produce=120, consume=120)),
                migration=dict(epochs=epoch, layers=40, calls=40*epoch, errors=[0]*4,
                               rows=[epoch if rank == 1 else 0]+[0]*39)))

        def record(epoch):
            return dict(prompt=128, details=[worker(r, epoch) for r in reversed(range(8))])

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/'canary.json').write_text(json.dumps(record(1)))
            (path/'requests.jsonl').write_text(json.dumps(record(2)))
            events = path/'prepare-events.jsonl'
            events.write_text(json.dumps(record(3)))
            report = audit(path, True)
            self.assertEqual((report['returned'], report['verified'], report['records']), (3, 960, 24))
            with self.assertRaises(ValueError):
                audit(path, False)
            for change in (dict(epochs=4, calls=160), dict(rows=[5]*40), dict(errors=[0, 1, 0, 0])):
                bad = record(3)
                bad['details'][-1]['hooks']['migration'].update(change)
                events.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    audit(path, True)

    def test_clock(self):
        from return_report import report
        x = np.zeros((1, 8, 40, 4, 16), dtype=np.int64)
        x[..., :7] = np.arange(1, 8)
        x[:, 1, :, :, :7] += 90000
        x[..., 8] = 4
        x[:, 0, 0, :, 8] = 6
        x[:, 1, 0, :, 8] = 2
        x[:, 1, 0, 3, 4:7] += 70
        stats = report(x)
        self.assertEqual(stats['receiver']['last_wait'], [71, 71])
        self.assertEqual(stats['empty_pairs']['count'], 159)
        x[:, 0, 0, :, 8] = 5
        with self.assertRaises(ValueError):
            report(x)
