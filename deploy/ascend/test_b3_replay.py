"""Exercise off-only scheduling, mismatch reports and the isolated launch without Docker."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import b3_replay as probe
import b3_replay_worker as worker

b = probe.b3


def record(n, first=None, cpu=False):
    digest = [('a' if first is None or i < first else 'c')*64 for i in range(1,65)]
    phases = {k: [9000, 8000, 2, 0, 1, 0] for k in ('inputs','tables','metadata','engram','lookup')}
    steps = [dict(t=6, k=5, new=0, **({'prepare_cpu':phases} if cpu else {})) for _ in range(12)]
    return dict(prompt=n, prompt_sha256='b'*64, output_sha256=digest[-1], prefix_sha256=digest,
                tokens=64, temperature=0., seed=77, details=[dict(rank=i, rows=steps) for i in range(4)])


class Fake:
    def __init__(self):
        self.calls = []
        self.cpu = False

    def collective_rpc(self, rpc, args):
        assert rpc == 'lx_prepare_t6'
        self.calls.append(args[0])
        self.cpu = args[0] == 'cpu-on'
        return list(args)*4

    def prompt(self, tok, n):
        return n

    def generate(self, llm, sampling, n, tokens, temperature, seed):
        assert (tokens, temperature, seed)==(64, 0., 77)
        return record(n, (4 if n==128 else 7) if self.cpu else None, self.cpu)


class Replay(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.args = Namespace(original=self.root/'old',output=self.root/'new', model=self.root/'model',
                              prepare_output=self.root, profile=b.PROFILE, docker='docker',timeout=120,plan=False)
        self.fake = Fake()

    def launch(self):
        with patch.object(worker, 'measure',return_value=[[1.,2.]]*4):
            worker.replay(self.fake, None, None, self.args, self.fake, record(128))
        return [json.loads(s) for s in (self.root/'replays.jsonl').read_text().splitlines()]

    def test_schedule(self):
        rows = self.launch()
        self.assertEqual(self.fake.calls,['off','cpu-on','cpu-off','cpu-on','cpu-off'])
        report = probe.summarize(record(128),rows)
        self.assertNotIn('a'*64,json.dumps(report))
        self.assertEqual(len(rows),10)
        for length, first in [('128',4),('2048',7)]:
            result=report['lengths'][length]
            self.assertFalse(result['all_equal'])
            pairs=result['comparisons']
            self.assertEqual(len(pairs),10)
            self.assertEqual(pairs['cpu_a_vs_cpu_b'], dict(equal=True,first_different_token=None))
            self.assertEqual(pairs['reference_vs_cpu_a'],dict(equal=False,first_different_token=first))
            self.assertTrue(pairs['ordinary_a_vs_ordinary_b']['equal'])

    def test_partial(self):
        rows=self.launch()
        with self.assertRaisesRegex(ValueError, 'Expected ten'):
            probe.summarize(record(128),rows[:-1])
        rows[0]['prefix_sha256'].pop()
        with self.assertRaisesRegex(ValueError, 'prefix'):
            probe.summarize(record(128),rows)

    def test_restore(self):
        with patch.object(worker,'host_details',side_effect=RuntimeError('missing')):
            with self.assertRaisesRegex(RuntimeError,'missing'):
                self.launch()
        self.assertEqual(self.fake.calls[-1],'cpu-off')

    def plan(self):
        labels={'io.dsv41.'+k:'1' for k in b.CAPABILITIES}
        labels.update({'io.dsv41.soc':'a2','io.dsv41.base':'repo/vllm-ascend:v0.35.0rc1-openeuler'})
        image='sha256:'+'d'*64
        for target,name,value in [(b.host,'revision','current'),
                                  (b,'dummy_snapshot',dict(engram_buckets=8192)),
                                  (b.host,'capture',json.dumps([dict(Id=image,Config={'Labels':labels})]))]:
            m=patch.object(target,name,return_value=value)
            m.start()
            self.addCleanup(m.stop)
        baseline=Namespace(image=image, runtime='ascend', devices='2,3,4,5,6,7,1,0',
                           nodes='1,1,2,2,x,x,x,x', **vars(self.args))
        return dict(b.plan(baseline),revision='previous')

    def test_mounted(self):
        old=self.plan()
        current=probe.prepare(self.args,old)
        cmd=probe.command(self.args,current,'/stage',self.args.output,'probe')
        self.assertIn('ASCEND_VISIBLE_DEVICES=2,3,4,5',cmd)
        self.assertIn('/stage:/weights:ro',cmd)
        self.assertNotIn(str(self.args.model),str(cmd))
        self.assertEqual(cmd[cmd.index('shard-prepare')+1],'4')
        self.assertTrue(any(x.endswith('b3_replay_worker.py:/opt/dsv41/probes/engine8/run.py:ro') for x in cmd))
        self.assertTrue(any(x.endswith('run.py:/opt/dsv41/probes/engine8/b3_replay_base.py:ro') for x in cmd))
        self.assertNotIn('HCCL_DETERMINISTIC=true', cmd)
        det_args = Namespace(**vars(self.args), hccl_deterministic=True)
        det_cmd = probe.command(det_args, current, '/stage', self.args.output, 'probe')
        self.assertIn('HCCL_DETERMINISTIC=true', det_cmd)
        self.assertLess(det_cmd.index('HCCL_DETERMINISTIC=true'), det_cmd.index(current['image_id']))
        old['files']['probes/engine8/run.py']='changed'
        with self.assertRaisesRegex(ValueError,'overlay'):
            probe.prepare(self.args,old)

    def test_offline_integration(self):
        old=self.plan()
        stage=self.args.original/'four'
        dest=stage/'bench'/b.PROFILE
        dest.mkdir(parents=True)
        b.save(stage/'inputs.json',old)
        b.save(dest/'canary.json',record(128))
        before={p:p.read_bytes() for p in stage.rglob('*') if p.is_file()}

        def container(cmd, **kw):
            self.assertEqual(cmd[:3],['docker','run','--pull=never'])
            self.assertEqual(kw['timeout'],120)
            self.assertTrue(kw['check'])
            self.args.prepare_output=self.args.output
            with patch.object(worker,'measure',return_value=[[1.]]*4):
                worker.replay(self.fake,None,None,self.args,self.fake,record(128))
            b.save(self.args.output/'shard.json',
                   dict(physical=4,logical=8,soc='a2',snapshot=old['checkpoint'],profile=b.PROFILE,
                        engram_nodes=old['nodes'],kernel_cores='20',kv_cache_memory_bytes=2**30))

        out=io.StringIO()
        with redirect_stdout(out),patch.object(probe,'dummy_snapshot',return_value=old['checkpoint']), \
             patch('subprocess.run',side_effect=container) as cmd:
            probe.run(self.args)
            with self.assertRaisesRegex(ValueError,'fresh output'):
                probe.run(self.args)
            cmd.assert_called_once()
        self.assertEqual(before,{p:p.read_bytes() for p in stage.rglob('*') if p.is_file()})
        summary=b.read(self.args.output/'summary.json')
        self.assertEqual(summary,json.loads(out.getvalue()))
        self.assertFalse(summary['lengths']['128']['all_equal'])
        self.assertTrue(summary['previous_canary_vs_reference']['equal'])

    def test_read_only_plan(self):
        stage=self.args.original/'four'
        dest=stage/'bench'/b.PROFILE
        dest.mkdir(parents=True)
        b.save(stage/'inputs.json',self.plan())
        b.save(dest/'canary.json',record(128))
        self.args.plan=True
        with redirect_stdout(io.StringIO()),patch('subprocess.run') as cmd:
            probe.run(self.args)
            cmd.assert_not_called()
        self.assertFalse(self.args.output.exists())
        self.args.output=self.args.original/'replay'
        with self.assertRaisesRegex(ValueError,'fresh output'):
            probe.run(self.args)


if __name__ == '__main__':
    unittest.main()
