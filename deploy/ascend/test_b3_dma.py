"""No torch, Docker or devices. Validate 06H scheduling, burst checks and container arguments."""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import b3_dma as dma


def synthetic():
    out = [dict(rank=i, soc='a2', checked=True, windows={k: {} for k in dma.PHASES})
           for i in range(dma.WORLD)]
    for j, (phase, owner, key) in enumerate(dma.schedule(), 1):
        for rank in range(8):
            if owner not in (None, rank):
                continue
            start = j*10**10 + rank*1000
            us = 17000 if rank == 4 and owner is None and key == 'graph2m' else 100
            stop = start + us * 1000 * dma.SAMPLES * dma.COPIES
            out[rank]['windows'][phase][key] = dict(start_ns=start, stop_ns=stop,
                                                     device_us=[us]*dma.SAMPLES)
    return out


class DMA(unittest.TestCase):
    def test_coverage_and_slow_rank(self):
        data = dma.summarize(synthetic())
        self.assertNotIn('_ns', json.dumps(data))
        for phase, row in data['phases'].items():
            if phase == 'solo':
                self.assertNotIn('host_overlap_fraction', row['graph2m'])
                self.assertEqual(row['graph2m']['p95_us'], [100]*8)
            else:
                self.assertEqual(row['graph2m']['slowest_p50'], [4])
                self.assertTrue(row['graph2m']['overlap_insufficient'])
                self.assertFalse(row['local2m']['overlap_insufficient'])
                self.assertEqual(row['graph2m']['p50_us'][4], 17000)
                self.assertEqual(row['graph2m']['wall_us'][4], 17000)

    def test_bad_data(self):
        for key, value in [('rank', 1), ('checked', False), ('soc', 'a3')]:
            rows = synthetic()
            rows[0][key] = value
            with self.assertRaises(ValueError):
                dma.summarize(rows)
        for samples in ([90]*15, [0]*16, [float('nan')]*16):
            rows = synthetic()
            rows[0]['windows']['solo']['graph2m']['device_us'] = samples
            with self.assertRaisesRegex(ValueError, 'samples'):
                dma.summarize(rows)

    def test_no_coincidence_or_bad_serial(self):
        rows = synthetic()
        rows[7]['windows']['parallel_1']['local2m']['start_ns'] += 12799990
        self.assertEqual(dma.summarize(rows)['phases']['parallel_1']['local2m']['host_overlap_fraction'], 0)
        rows[1]['windows']['solo']['graph2m']['start_ns'] = rows[0]['windows']['solo']['graph2m']['start_ns']
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            dma.summarize(rows)

    def test_all_workers_take_same_barriers(self):
        for rank in range(8):
            active = [(p, c) for p, owner, c in dma.schedule() if owner in (rank, None)]
            barriers = []
            stream, dst = Mock(), Mock()
            calls = {k: (Mock(), Mock()) for k in dma.CASES}
            events = [(Mock(), Mock()) for _ in range(dma.SAMPLES)]
            for a, b in events:
                a.elapsed_time.return_value = .8
            with patch.object(dma, 'make_inputs', return_value=(None, dst, calls, events)):
                result = dma.measure(None, stream, rank, lambda: barriers.append(1))
            self.assertEqual(len(barriers), len(list(dma.schedule()))*3)
            self.assertEqual(len(active), 15)
            self.assertEqual(dst.zero_.call_count, 15*(dma.WARM+dma.SAMPLES))
            for phase, key in active:
                self.assertEqual(result[phase][key]['device_us'], [100]*dma.SAMPLES)
                self.assertEqual(calls[key][0].call_count, 3*(dma.WARM+dma.SAMPLES))
                self.assertEqual(calls[key][1].call_count, 6)

    def test_offline_command_and_timeout(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)/'run'
            a = Namespace(devices='0,1,2,3,4,5,6,7', runtime='ascend', base_image=None,
                          docker='docker', timeout=300, output=out)
            cmd = dma.command(a, Path(work), out, 'job')
            self.assertIn('--pull=never', cmd)
            self.assertIn('ASCEND_VISIBLE_DEVICES='+a.devices, cmd)
            self.assertNotIn('/weights', str(cmd))
            self.assertIn('quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler',cmd)
            self.assertIn('quick-check 8 a2', cmd[-1])
            self.assertEqual((Path(work)/'deploy/ascend/quick910.py').read_bytes(),
                             Path(dma.__file__).read_bytes())
            with patch('subprocess.run', side_effect=[subprocess.TimeoutExpired('docker',300),None]) as run:
                with self.assertRaises(subprocess.TimeoutExpired):
                    dma.launch(a)
                launch,stop = run.call_args_list
                argv = launch.args[0]
                self.assertEqual(stop.args[0], ['docker','stop','--time','10',argv[argv.index('--name')+1]])
                self.assertFalse((out/'summary.json').exists())
                with self.assertRaisesRegex(ValueError,'fresh'):
                    dma.launch(a)


if __name__ == '__main__':
    unittest.main()
