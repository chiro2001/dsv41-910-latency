import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from slot_probe import command, stage


class ProbeTests(unittest.TestCase):
    def test_no_weights_or_external_network(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)
            stage(dest)
            files = {str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()}
            self.assertEqual(files, {'runner/meta910.py', 'runner/slot910.py', 'env/base.sh',
                                     'deploy/ascend/slot_replay.py'})
            for soc in ('a2', 'a3'):
                a = SimpleNamespace(soc=soc, device=7, docker='docker', runtime='ascend',
                                    samples=64, batch=8, queue='both', base_image=None)
                cmd = command(a, root, 'slot')
                self.assertEqual(cmd[-2:], ['1','0'])
                self.assertIn('--network=none', cmd)
                self.assertIn('--pull=never', cmd)
                self.assertIn('ASCEND_VISIBLE_DEVICES=7', cmd)
                self.assertIn('BATCH=8', cmd)
                self.assertEqual(cmd.count('-v'), 1)
                self.assertIn(root+':/source:ro', cmd)
                base = cmd[cmd.index('--entrypoint')+2]
                self.assertTrue(base.endswith('-openeuler'))
                self.assertEqual('-a3-' in base, soc=='a3')
                subprocess.run(['bash','-n','-c',cmd[cmd.index('-c')+1]], check=True)
                a.queue='0'
                self.assertEqual(command(a, root, 'slot')[-2:], ['slot-probe', '0'])
