"""CPU-only tests of the A3 paired runner, with synthetic rank and request records."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import engine
import host
import paired910 as pair
import quick910


class PairedTests(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.ga='14,8,4,7,3,2,9,0'
        self.gb='11,13,1,10,5,15,6,12'
        self.lanes=pair.topology(self.ga,self.gb)
        self.a=SimpleNamespace(stage='screen',model='/meta',image='image:test',layout='spread',
                               compare='profiles',candidate=pair.TAIL_EP,grid='20',root=self.root,
                               parallel=True,base_image=None)

    def test_physical_pairs(self):
        self.assertEqual(self.lanes['spread-a'],'14,4,3,9,11,1,5,6')
        self.assertEqual(self.lanes['spread-b'],'8,7,2,0,13,10,15,12')
        for bad in ('1,2',self.ga,self.gb.replace('12','8'),self.gb.replace('12','10')):
            with self.assertRaises(ValueError):
                pair.topology(self.ga,bad)

    def test_probe_recomputation(self):
        for tag,us in zip(('solo-a','solo-b','pair-a','pair-b'), (10,20,15,18)):
            d=self.root/tag
            d.mkdir()
            for r in range(8):
                times={k:[us if r==5 else 1]*32 for k in quick910.CASES}
                row=dict(rank=r,soc='a3',world=8,checked=True,times=times)
                (d/f'probe-{r}.json').write_text(json.dumps(row))
            out=quick910.collect(d,8,'a3')
            (d/'quick.json').write_text(json.dumps(dict(out,revision='abcdef0')))
        report=pair.probes(self.root)
        self.assertAlmostEqual(report['concurrent_launch_change_pct']['a']['reduce88'],50)
        self.assertAlmostEqual(report['concurrent_launch_change_pct']['b']['reduce88'],-10)
        self.assertEqual(report['observations']['pair-a']['h2d2m']['slow_rank'],5)
        out['cases']['reduce88']['p50_us'][0]=5
        (d/'quick.json').write_text(json.dumps(dict(out,revision='abcdef0')))
        with self.assertRaises(ValueError):
            pair.probes(self.root)

    def test_topology_launch(self):
        self.a.stage='topology'
        batches=pair.schedule(self.a,self.lanes)
        self.assertEqual([b[0][0] for b in batches],['compact-a','spread-a','spread-b','compact-b'])
        for batch in batches:
            self.assertEqual(len(batch),1)
            cmd=batch[0][1]
            self.assertIn('--ep-chain',cmd)
            self.assertNotIn('--model',cmd)

    def plan(self,cmd):
        argv=list(cmd)
        argv[1]='plan'
        del argv[argv.index('--model'):argv.index('--model')+2]
        with patch.object(sys,'argv',argv), patch.dict('os.environ',{},clear=True), \
             patch.object(host,'revision',return_value='abcdef0'), redirect_stdout(io.StringIO()) as buf:
            host.main()
        return json.loads(buf.getvalue())

    def test_real_host_cli(self):
        for self.a.compare,field,values in (
                ('profiles','profiles',[[pair.OVERLAP_EP],[pair.TAIL_EP]]),
                ('grid','kernel_cores',['24','20']),('comm','sum_method',['native','gather'])):
            if self.a.compare=='comm':
                with self.assertRaisesRegex(ValueError,'AIV'):
                    pair.schedule(self.a,self.lanes)
                self.a.parallel=False
            batches=pair.schedule(self.a,self.lanes)
            self.assertEqual([[tag for tag,cmd in b] for b in batches],[['a0','b1'],['a1','b0']])
            for batch in batches:
                for tag,cmd in batch:
                    plan=self.plan(cmd)
                    self.assertEqual(plan[field],values[int(tag[1])])
                    self.assertEqual(plan['devices'],self.lanes['spread-'+tag[0]].split(','))
                    self.assertEqual(plan['weights'],'dummy')
                    self.assertEqual(plan.get('paired_dummy',False),self.a.parallel)
                    self.assertEqual(plan['base_image'],'quay.io/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler')
        for key,value in (('--weights','real'),('--soc','a2')):
            bad=cmd.copy()+['--paired-dummy']
            bad[bad.index(key)+1]=value
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                self.plan(bad)

    def test_rendezvous_and_overlap(self):
        batch=pair.schedule(self.a,self.lanes)[0]
        folders=pair.result_dirs(batch)
        def task(job):
            d=folders[int(job[0][0]=='b')]
            d.mkdir(parents=True)
            for n in (128,2048):
                for i in range(2):
                    stamp=engine.paired_start(d,n,i,timeout=3)
                    stamp.write_text('[100,200]' if job[0][0]=='a' else '[140,260]')
        pair.run_batch(batch,task,True)
        self.assertEqual(list(pair.overlap(folders).values()),[[.6,.5]]*4)
        with self.assertRaises(FileExistsError):
            engine.paired_start(folders[0],128,0,timeout=.01)
        with self.assertRaisesRegex(ValueError,'timed out'):
            engine.paired_start(self.root,2048,1,timeout=.01)

    def test_early_failure(self):
        batch=pair.schedule(self.a,self.lanes)[0]
        folders=pair.result_dirs(batch)
        for d in folders:
            d.mkdir(parents=True)
        def task(job):
            if job[0]=='a0':
                raise ValueError('peer failed')
            engine.paired_start(folders[1],128,0,timeout=2)
        with self.assertRaisesRegex(ValueError,'peer failed'):
            pair.run_batch(batch,task,True)
        self.assertFalse((folders[1]/'pair-128-0.go').exists())
        self.assertTrue((folders[1]/'pair.abort').exists())

    def test_serial_and_audit(self):
        self.a.parallel=False
        batches=pair.schedule(self.a,self.lanes)
        for batch in batches:
            for tag,cmd in batch:
                self.assertNotIn('--paired-dummy',cmd)
                d=self.root/tag
                d.mkdir()
                plan=self.plan(cmd)
                (d/'plan.json').write_text(json.dumps(dict(plan,image_id='sha256:ab',image_revision='abcdeff')))
        def audit(d):
            n={'a0':20,'a1':18,'b0':10,'b1':11}[d.name]
            metrics={k:dict(mean_ms=n,p50_ms=n,p95_ms=n+1) for k in ('128','2048')}
            profile=pair.TAIL_EP if d.name[1]=='1' else pair.OVERLAP_EP
            return dict(profiles={profile:dict(metrics=metrics)},failed_comparisons=[],revision='abcdeff')
        with patch.object(pair.feedback,'benchmark',side_effect=audit),patch.object(pair.feedback,'brief',side_effect=lambda r:r):
            observation=pair.crossover(self.root,batches)
            self.assertAlmostEqual(observation['observed_reduction_pct']['a']['128'],10)
            self.assertAlmostEqual(observation['observed_reduction_pct']['b']['2048'],-10)
            path=self.root/'b0'/'plan.json'
            path.write_text(path.read_text().replace('sha256:ab','sha256:cd'))
            with self.assertRaisesRegex(ValueError,'Image'):
                pair.crossover(self.root,batches)


if __name__=='__main__':
    unittest.main()
