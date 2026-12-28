import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from compile_summary import ACCEPTED, DRAFTS, summarize, validate

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2]/'runner'), *sys.path]):
    import compile910 as probe


class CompileTests(unittest.TestCase):
    def test_exact_shape_only(self):
        with tempfile.TemporaryDirectory() as d, patch.object(probe,'run_timed',return_value=0) as run:
            candidates = Path(d)/'candidates'
            candidates.mkdir()
            bad = candidates/'DynamicQuant_bfloat16_ND_5_5120_1.json'
            good = candidates/'DynamicQuant_bfloat16_ND_6_5120_52.json'
            def call():
                return probe.compile_one(d, candidates, '/compiler', 'dev', True)
            self.assertEqual(call(), 'refused')
            bad.touch()
            self.assertEqual(call(), 'refused')
            good.touch()
            self.assertEqual(call(), 'refused')
            bad.unlink()
            self.assertEqual(call(), 0)
            run.assert_called_once()
            cmd, = run.call_args.args
            self.assertEqual(cmd[cmd.index('-j')+1], '1')
            self.assertNotEqual(cmd[2], str(candidates))

    def test_timeout(self):
        with patch.object(probe,'LIMIT',0.05):
            self.assertEqual(probe.run_timed([sys.executable,'-c','import time; time.sleep(3)']), 'timeout')

    def test_config(self):
        with patch.dict(os.environ, DSV41_COMPILE_PROBE='static', LX_PATCH='abc', VLLM_DISABLE_COMPILE_CACHE='1'):
            with self.assertRaises(ValueError):
                probe.configure(dict(load_format='safetensors'))
            opts = dict(load_format='dummy', additional_config={})
            probe.configure(opts)
            self.assertFalse(opts['additional_config']['ascend_compilation_config']['enable_super_kernel'])
            self.assertEqual(os.environ['LX_PATCH'], 'abc,compile910')

    def test_coverage(self):
        events = [dict(mode='static',event=name,rank=r)
                  for name in ('installed','sample_equal','reselected') for r in range(8)]
        job = dict(mode='static',event='compiler',rank=0,status=0)
        self.assertEqual(validate(events+[job],'static'), [job])
        for bad in [events, events[:-1]+[job], events+[job,job]]:
            with self.assertRaises(ValueError):
                validate(bad,'static')

    def test_edges(self):
        rows = [dict(t=6,k=5,new=0,ns=i*1000000) for i in range(8)]
        calls = [dict(end_ns=i*1000000,hit=False,us=1,name='f') for i in (2,3,4)]
        data = [dict(rank=r,rows=rows,compiler=dict(hits=0,misses=3,active=True,calls=calls))
                for r in range(8)]
        report = summarize(dict(details=data, prompt=128, seed=77,
                                counters={ACCEPTED: 8, DRAFTS: 2}, output_sha256="test"))
        self.assertEqual((report['misses'],report['retained_misses']), (24,8))

    def test_no_listener(self):
        for mode in ('control','one'):
            events = [dict(mode=mode,event='installed',listener=False,rank=i) for i in range(8)]
            if mode=='one':
                events.extend(dict(mode=mode,event=e,rank=i) for e in ('reselected','sample_equal')
                              for i in range(8))
                events.append(dict(mode=mode,event='compiler',rank=0,status=0))
            validate(events,mode)
            with self.assertRaises(ValueError):
                validate(events+[dict(mode=mode,event='fetch',rank=0)],mode)
            with patch.dict(os.environ, DSV41_COMPILE_PROBE=mode, LX_PATCH='abc', VLLM_DISABLE_COMPILE_CACHE='1'):
                opts = dict(load_format='dummy', additional_config={})
                probe.configure(opts)
                self.assertEqual('ascend_compilation_config' in opts['additional_config'],mode=='one')
        rows = [dict(t=6,k=5,new=0,ns=i*1000000) for i in range(8)]
        req = dict(prompt=128,seed=77,output_sha256='test',counters={ACCEPTED:8,DRAFTS:2},
                   details=[dict(rank=r,rows=rows) for r in range(8)])
        report = summarize(req,False)
        self.assertNotIn('misses',report)
        self.assertEqual(report['p95_ms'],1.)
        self.assertFalse(report['listener'])
