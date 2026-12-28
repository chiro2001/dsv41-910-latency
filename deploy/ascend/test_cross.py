"""CPU contract tests for paired DMA / host lookup diagnostic."""
from contextlib import redirect_stdout,redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cross910,feedback,host,placement910,quick910

class CrossoverTests(unittest.TestCase):
    def test_restore(self):
        saved=[{3,7}]
        def apply(pid,cpus):
            self.assertEqual(pid,0)
            saved[0]=cpus
        with patch.object(os,'sched_getaffinity',side_effect=lambda _: saved[0]), \
             patch.object(os,'sched_setaffinity',side_effect=apply):
            with self.assertRaisesRegex(RuntimeError,'exception'):
                with placement910.temporary_cpus({2,4}):
                    self.assertEqual(saved[0],{2,4})
                    raise RuntimeError('exception')
            self.assertEqual(saved[0],{3,7})

    def test_collect(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan='0,1'
            dest=Path(tmp)/'ab'
            def fake(cmd,**kwargs):
                self.assertTrue(cmd[-1].endswith('--host-path --host-nodes 0,1 --host-cross 1,0'))
                src=next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/source:ro'))
                self.assertTrue((src/'deploy/ascend/cross910.py').is_file())
                for rank in range(2):
                    times={k:[4.]*quick910.REPEATS for k in cross910.CASES}
                    row=dict(rank=rank,soc='a2',world=2,checked=True,times=times,stage_version=3,
                             host_node=rank,cross_node=1-rank,buffers={
                               k:dict(pinned=True,pages={'9':777}) for k in cross910.BUFFERS})
                    (dest/f'probe-{rank}.json').write_text(json.dumps(row))
            args=['host.py','quick-check','--host-path','--comm-world','2','--devices','0,1',
                  '--soc','a2','--runtime','ascend','--offline','--output',str(dest)]
            for error in (['--host-cross','1,0'],['--host-nodes',plan,'--host-cross','0,1'],
                          ['--host-nodes',plan,'--host-cross','1,0','--host-register']):
                with patch.object(sys,'argv',args+error),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    host.main()
            with patch.object(sys,'argv',args+['--host-nodes',plan,'--host-cross','1,0']), \
                 patch.object(host.subprocess,'run',side_effect=fake), \
                 patch.object(host,'revision',return_value='f'*40),redirect_stdout(io.StringIO()):
                host.main()
            data=feedback.quick([dest])
            self.assertTrue(data['host_cross'] and data['cpu_bound'])
            self.assertEqual(len(data['passes'][0]),27)
            self.assertEqual(len(data['pin_status'][0][0]),18)
            self.assertEqual(data['passes'][0]['dma2m_b_again']['p50_us'],[4.,4.])
            for key in ('pages','host_nodes','cross_nodes','vma_bytes'):
                self.assertNotIn(key,json.dumps(data))
            path=dest/'probe-0.json'
            row=json.loads(path.read_text())
            del row['times']['reg_b_again']
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'Rank evidence mismatch'):
                quick910.collect(dest,2,'a2',True)

if __name__=='__main__':
    unittest.main()
