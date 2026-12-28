import json
import tempfile
import unittest
from pathlib import Path

from rank_skew import TAIL_EP, breakdown, existing
from rank_trace import summarize
from test_bench8 import synthetic_traces


class SkewTests(unittest.TestCase):
    def test_position_only(self):
        result = breakdown(summarize(synthetic_traces()), 8, 7)
        for key, expected in [('fixed',0),('position',.231),('step',0)]:
            self.assertAlmostEqual(result['all'][key], expected)
        self.assertIsNone(result['all']['fixed_rank'])

    def test_fixed_and_rotating(self):
        traces = synthetic_traces()
        # Preserve local cycle clocks. Change only the split between work and reduce.
        for rank, seq in enumerate(traces):
            for tick, (_, rows) in enumerate(seq):
                for i, (t,k,d) in enumerate(rows):
                    if k == 'hcom_allReduce':
                        delta = 2 if (rank == 2 or rank == (tick % 2)) else 5
                        rows[i] = (t+d-delta, k, delta)
        result = breakdown(summarize(traces), 8, 7)['all']
        self.assertEqual(result['fixed_rank'], 2)
        self.assertAlmostEqual(result['fixed'], .198)
        self.assertAlmostEqual(result['position'] + result['step'], 0)
        for _, rows in traces[2]:
            for i, (t,k,d) in enumerate(rows):
                if k == 'hcom_allReduce':
                    rows[i] = (t+d-5, k, 5)
        result = breakdown(summarize(traces), 8, 7)['all']
        self.assertAlmostEqual(result['step'], .132)
        self.assertAlmostEqual(result['fixed']+result['position']+result['step'], .231)

    def test_existing_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/TAIL_EP/'operators/128'
            path.mkdir(parents=True)
            trace = summarize(synthetic_traces())
            (path/'ranks.json').write_text(json.dumps(trace))
            meta = dict(profile=TAIL_EP,length=128,tokens=96,cycles=7,rank=0,rank_trace=True)
            meta['by_name'] = [dict(op='hcom_allGather', calls_per_step=4, mean_us_per_step=37),
                               dict(op='hcom_allGather__child', calls_per_step=4, mean_us_per_step=37)]
            (path/'summary.json').write_text(json.dumps(meta))
            self.assertEqual(existing(root, TAIL_EP, 128)['cycles'], 6)
            self.assertEqual(existing(root, TAIL_EP, 128)['rank0']['hcom_allGather'], (4, .037))
            trace['intervals'].pop()
            (path/'ranks.json').write_text(json.dumps(trace))
            with self.assertRaises(ValueError):
                existing(root, TAIL_EP, 128)
            with self.assertRaises(ValueError):
                existing(root, 'unknown', 128)
