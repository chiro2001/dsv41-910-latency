"""Offline tests, no driver or container required."""
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

import b3_clock as clock

SMI = """NPU ID   Chip ID   Chip Name     Chip Logic ID    Chip Phy-ID
2 0 910B3 0 0
2 1 MCU - -
6 1 Ascend910B3 3 3
"""


class TestClock(unittest.TestCase):
    def test_remap(self):
        self.assertEqual(clock.mapping(SMI, ['3', '0']), [(6, 1), (2, 0)])
        for smi in ('2 0 910B3 0 0', SMI.replace('0 0\n', '1 0\n'),
                    SMI+'1 1 910B3 0 1\n', SMI.replace('910B3', 'MCU')):
            with self.assertRaises(ValueError):
                clock.mapping(smi, ['0'])

    def test_samples(self):
        lib = Mock()
        def metric(card, chip, kind, out):
            self.assertEqual((card, chip), (6, 1))
            ctypes.cast(out, ctypes.POINTER(ctypes.c_uint))[0] = {7: 1000, 9: 1650, 13: 98}[kind]
            return 0
        lib.dcmi_get_device_frequency.side_effect = metric
        lib.dcmi_get_device_utilization_rate.side_effect = metric
        self.assertEqual(clock.sample(lib, (6, 1)), (1000, 1650, 98))
        lib.dcmi_get_device_frequency.side_effect = lambda *a: -1
        self.assertIsNone(clock.sample(lib, (6, 1)))

    def test_windows(self):
        seq = [(0, [(500, 1650, 0)]), (1, [(1200, 1650, 95)]),
               (1, [None]), (2, [(1500, 1650, 60)]), (3, [(500, 1650, 0)])]
        stats = clock.report(seq, 1)['ranks'][0]
        self.assertEqual(stats['including_startup']['idle_mhz'], {500: 2})
        self.assertEqual(stats['prepare_window']['busy_mhz'], {1200: 1})
        self.assertEqual(stats['prepare_window']['unknown'], 1)
        self.assertEqual(stats['prepare_window']['samples'], 2)
        self.assertEqual(clock.report([(0,[None])], 1)['status'], 'unknown')

    def test_unavailable(self):
        with tempfile.TemporaryDirectory() as d, patch.object(clock.subprocess, 'Popen', side_effect=OSError):
            with self.assertRaisesRegex(RuntimeError, 'original'):
                with clock.observe(['0'], Path(d)):
                    raise RuntimeError('original')
            self.assertEqual(json.loads((Path(d)/'clock.json').read_text())['status'], 'unknown')

    def test_timeout(self):
        child = Mock()
        child.communicate.side_effect = subprocess.TimeoutExpired('monitor', 3)
        with tempfile.TemporaryDirectory() as d, patch.object(clock.subprocess, 'Popen', return_value=child):
            with clock.observe(['0'], Path(d)):
                pass
            child.kill.assert_called_once()
            child.wait.assert_called_once()
            self.assertEqual(json.loads((Path(d)/'clock.json').read_text())['status'], 'unknown')

    def test_new_layout(self):
        text = """NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name
        3 0 2 2 Ascend910
        3 1 - - Mcu"""
        self.assertEqual(clock.mapping(text, ['2']), [(3, 0)])

    def test_logic_name_phy(self):
        for name in ('910B', '910B3', 'Ascend910'):
            text = f'NPU ID Chip ID Chip Logic ID Chip Name Chip Phy ID\n3 0 2 {name} 2'
            self.assertEqual(clock.mapping(text, ['2']), [(3, 0)])

    def test_legacy_layout(self):
        text = """NPU ID  Chip ID  Chip Logic ID  Chip Name
        3 0 2 Ascend 910B3
        3 1 - Mcu"""
        inventory = "| Chip  Phy-ID | Bus-Id |\n| 3 910B3 | OK |\n| 0 2 | other |"
        with patch.object(clock, 'smi', return_value=inventory):
            self.assertEqual(clock.mapping(text, ['2']), [(3, 0)])
        with patch.object(clock, 'smi', return_value=''):
            with self.assertRaises(ValueError):
                clock.mapping(text, ['2'])

    def test_observed_window(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'bench'/'fast-qb-wo-overlap-ep'/'prepare.jsonl'
            f.parent.mkdir(parents=True)
            f.write_text('{"mode":"audit"}\n{"step_ms":[1]}\n{"step_ms":')
            def wait(*args):
                if f.read_text().endswith(':'):
                    with f.open('a') as out:
                        out.write('[2]}\n')
                    return [], [], []
                return [True], [], []
            with patch.object(clock, 'smi', return_value=SMI), \
                    patch.object(clock.ctypes, 'CDLL') as lib, \
                    patch.object(clock, 'sample', return_value=(1200, 1650, 93)), \
                    patch.object(clock.select, 'select', side_effect=wait):
                lib.return_value.dcmi_init.return_value = 0
                r = clock.monitor(Path(d), ['3'])
            self.assertEqual(r['ranks'][0]['prepare_window']['samples'], 1)
