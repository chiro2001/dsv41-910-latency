"""Host-only evidence checks for the eight-rank sum probes."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2] / 'probes/engine8'


def load(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


order = load('sum_order', 'ep_scale/sum_order.py')
direct = load('direct_sum', 'direct_sum/launch.py')


class SumTests(unittest.TestCase):
    def test_order(self):
        probe = dict(sha='a', replay=0, diff=dict.fromkeys(
            ('adjacent','halves','even_odd','linear','fp32'), 0))
        rows = [{t: {k: deepcopy(probe) for k in
                 ('4096','67108864','random707','random1711','random3723')}
                 for t in ('6','5')} for _ in range(8)]
        self.assertTrue(order.summarize(rows)['6']['equal'])
        rows[7]['6']['4096']['diff']['adjacent'] = 4
        rows[7]['5']['random707']['replay'] = 1
        report = order.summarize(rows)
        self.assertFalse(report['6']['equal'])
        self.assertEqual(report['6']['worst_rank_diff']['4096']['adjacent'], 4)
        self.assertEqual(report['5']['replay_max'], 1)
        with self.assertRaises(ValueError):
            order.summarize(rows[:7])

    def test_timing(self):
        rows = [[dict(parts=p, rows=t, kind=1, us=[10+r]*32)
                 for p in (16,20) for t in (6,5)] for r in range(8)]
        result = direct.report(rows)['results']
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0]['rank_median_us'], 13.5)
        self.assertEqual(result[0]['slowest_median_us'], 17)
        for bad in (0, -1, float('nan'), float('inf')):
            rows[-1][2]['us'][7] = bad
            with self.assertRaisesRegex(ValueError, 'Invalid device timing'):
                direct.report(rows)
        with self.assertRaisesRegex(ValueError, 'Need all ranks'):
            direct.report(rows[:7])

    def test_isolated_graph(self):
        for t in (5, 6):
            rows = [[dict(parts=16, rows=t, kind=1, us=[3 + r] * 32)] for r in range(8)]
            result = direct.report(rows, isolate=t)['results']
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['slowest_median_us'], 10)
            for kwargs in ({}, dict(isolate=11-t), dict(isolate=t, sweep=True)):
                with self.assertRaises(ValueError):
                    direct.report(rows, **kwargs)
            rows[-1][0]['us'].pop()
            with self.assertRaises(ValueError):
                direct.report(rows, isolate=t)

    def test_publication_groups(self):
        rows = [[dict(parts=p, rows=t, kind=k, us=[10+r]*32)
                 for k in (1,7,4,2) for p in (16,20,24)
                 for t in (6,5) if p != 24 or t == 6] for r in range(8)]
        result = direct.report(rows, sweep=True)['results']
        self.assertEqual(len(result), 20)
        self.assertEqual([x['batch'] for x in result[4::5]], [1,7,4,2])
        with self.assertRaises(ValueError):
            direct.report(rows)
        rows[3][14]['kind'] = 7
        with self.assertRaises(ValueError):
            direct.report(rows, sweep=True)
