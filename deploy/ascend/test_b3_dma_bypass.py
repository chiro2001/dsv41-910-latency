"""Unit tests for b3_dma_bypass.py summary and container command."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import b3_dma_bypass as mod


class TestDmaBypass(unittest.TestCase):
    def test_summarize_flags_spikes(self):
        rows = []
        for r in range(mod.WORLD):
            cases = {}
            for c in mod.CASES:
                if c == 'pin_after' and r == 2:
                    vals = [35000.0] * mod.SAMPLES
                else:
                    vals = [95.0 + r] * mod.SAMPLES
                cases[c] = dict(start_ns=10, stop_ns=20, device_us=vals)
            rows.append(dict(rank=r, soc='a2', checked=True, cases=cases, uva_pair_p50_us=20.0 + r * 0.5))
        res = mod.summarize(rows)
        self.assertEqual(res['cases']['pin_after']['slowest_rank'], 2)
        self.assertEqual(res['cases']['pin_after']['spikes_ge_1ms'], {'2': mod.SAMPLES})
        self.assertEqual(res['cases']['uva_kernel']['spikes_ge_1ms'], {})
        self.assertEqual(len(res['uva_pair_p50_us']), mod.WORLD)

    def test_command_layout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = Namespace(devices='0,1,2,3,4,5,6,7', base_image='repo/vllm-ascend:v0.35.0rc1-openeuler',
                          runtime='ascend', docker='docker', timeout=300)
            with patch('host.context') as ctx, patch('host.runtime_flags', return_value=['--dev']):
                (root / 'deploy/ascend').mkdir(parents=True)
                cmd = mod.command(a, root, root / 'out', 'test-bypass')
            ctx.assert_called_once_with(root)
            self.assertTrue((root / 'deploy/ascend/quick910.py').is_file())
            self.assertIn('quick-check', cmd[-1])

    def test_buffer_i32_view(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        buf = torch.empty((mod.COPIES, mod.SIZE), dtype=torch.uint8)
        v = buf.view(torch.int32).view(mod.COPIES, mod.SIZE // 4)
        self.assertEqual(tuple(v.shape), (mod.COPIES, mod.SIZE // 4))
        self.assertEqual(v.numel() * v.element_size(), buf.numel() * buf.element_size())


if __name__ == '__main__':
    unittest.main()
