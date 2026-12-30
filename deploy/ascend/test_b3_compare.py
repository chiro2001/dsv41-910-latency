"""Exercise task 06 without Docker, hardware or model files."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import b3_compare as b
from b3_review import replay_verdict, review


class Task06(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = argparse.Namespace(docker='docker', model=self.root/'data', devices='2,1,0,3,4,5,6,7',
             nodes='0,0,1,1,2,2,3,3', image='local:build', runtime='ascend', timeout=900)
        self.image = 'sha256:'+'a'*64

    def plan(self, tag='v0.35.0rc1-openeuler'):
        labels = {'io.dsv41.'+k:'1' for k in b.CAPABILITIES}
        labels.update({'io.dsv41.base':'quay.io/ascend/vllm-ascend:'+tag, 'io.dsv41.soc':'a2'})
        data = json.dumps([dict(Id=self.image,Config=dict(Labels=labels))])
        with patch.object(b.host,'capture',return_value=data), patch.object(b.host,'revision',return_value='r'), \
             patch.object(b,'dummy_snapshot',return_value={'shards':0,'weights':'dummy'}):
            return b.plan(self.args)

    def test_launch(self):
        inputs = self.plan()
        cmd = b.shard_command(self.args,self.image,inputs['devices'][:1],'/staged','/output','task')
        self.assertIn('ASCEND_VISIBLE_DEVICES=2',cmd)
        self.assertNotIn(str(self.args.model),cmd)
        self.assertIn('/staged:/weights:ro',cmd)
        self.assertIn('shard-prepare',cmd)
        for path in inputs['files']:
            self.assertTrue(any(s.endswith(':/opt/dsv41/'+path+':ro') for s in cmd))
        self.assertEqual(cmd[cmd.index('shard-prepare')+1:],['1',*inputs['workload']])
        for n in (2,4):
            ids = inputs['devices'][:n]
            cmd = b.shard_command(self.args,self.image,ids,'/staged','/output','task')
            self.assertIn('ASCEND_VISIBLE_DEVICES='+','.join(ids),cmd)
            self.assertEqual(cmd[cmd.index('shard-prepare')+1],str(n))
        with self.assertRaises(ValueError):
            self.plan('nightly-main')

    def test_eight_argparse(self):
        cmd = b.eight_command(self.args,self.image,self.root/'dest')
        cmd[cmd.index('run')] = 'plan'
        i = cmd.index('--model')
        del cmd[i:i+2]
        env = os.environ.copy()
        for key in ('MODEL_DIR','BASE_IMAGE'):
            env.pop(key,None)
        p = json.loads(subprocess.check_output(cmd,env=env,text=True))
        self.assertEqual(p['devices'],self.args.devices.split(','))
        self.assertEqual((p['image'],p['weights'],p['profiles']),(self.image,'dummy',[b.PROFILE]))
        self.assertTrue(p['prepare_cpu'] and p['prepare_events'] and p['diagnose'] and p['triton_cache'])
        self.assertEqual((p['lengths'],p['tokens'],p['repeat'],p['seed']),([128,2048],256,4,77))
        self.assertEqual(p['prepare_t6'],'compare')
        det = argparse.Namespace(**vars(self.args), hccl_mode='deterministic', standalone=True)
        self.assertIn('deterministic', b.workload(det))
        cmd_det = b.shard_command(det, self.image, self.args.devices.split(',')[:4], '/staged', '/output', 'task')
        self.assertEqual(cmd_det[cmd_det.index('--hccl-mode')+1], 'deterministic')
        tail = argparse.Namespace(**vars(self.args), profile='fast-qb-wo-tail-ep', standalone=True)
        self.assertEqual(b.workload(tail)[1], 'fast-qb-wo-tail-ep')

    def test_draft_sample_scope(self):
        self.args.stage='one'
        self.args.profile=b.PROFILES[1]
        self.args.draft_sample=True
        self.args.standalone=True
        self.args.hccl_mode='inherit'
        plan=self.plan()
        cmd=b.shard_command(self.args, self.image, plan['devices'][:1], '/stage','/out','job')
        self.assertIn('DSV41_DRAFT_SAMPLE=1',cmd)
        self.assertNotIn('--draft-sample',cmd)
        self.assertIn(b.SAMPLE_FILE,plan['files'])
        self.assertIn(f'{b.host.ROOT / b.SAMPLE_FILE}:/opt/dsv41/{b.SHARD_FILE}:ro',cmd)
        self.assertIn(f'{b.host.ROOT / b.SHARD_FILE}:/opt/dsv41/probes/engine8/base_shard910.py:ro',cmd)
        for stage in ('two','four','eight'):
            self.args.stage=stage
            with self.assertRaisesRegex(ValueError,'standalone one'):
                self.plan()
        self.args.stage='one'
        with self.assertRaisesRegex(ValueError,'one physical'):
            b.shard_command(self.args,self.image, plan['devices'][:2], '/stage','/out','job')
        for field,value in [('hccl_mode','deterministic'),('profile',b.PROFILE),('standalone',False)]:
            with patch.object(self.args,field,value):
                with self.assertRaisesRegex(ValueError,'standalone one'):
                    self.plan()
        self.args.draft_sample=False
        self.assertNotIn(b.SAMPLE_FILE,self.plan()['files'])

    def test_sample_overlay_and_missing_capture(self):
        import b3_sample_diff as q
        self.args.stage='one'
        self.args.profile=b.PROFILES[1]
        self.args.standalone=True
        self.args.hccl_mode='inherit'
        base=self.plan()
        self.args.draft_sample=True
        trial=self.plan()
        q.plans(base,trial)
        with self.assertRaisesRegex(ValueError,'checkpoint'):
            q.plans(base,dict(trial,checkpoint={}))
        with self.assertRaisesRegex(ValueError,'Changed runner/'):
            q.plans(base,dict(trial,files={**trial['files'],'runner/trace910.py':'bad'}))
        fixture=self.root/'one'
        dest=fixture/'bench'/q.PROFILE
        dest.mkdir(parents=True)
        row=dict(rank=0,bias_steps=list(range(5)),groups={
            name:dict(physical=1,logical=8,rank=0) for name in ('tp','ep')})
        shard=dict(physical=1,logical=8,soc='a2',profile=q.PROFILE,kernel_cores='20',
                   snapshot=trial['checkpoint'],engram_nodes=trial['nodes'],shards=[row],
                   kv_cache_memory_bytes=2**30)
        for evidence in [None,dict(fields=162,prepare=5,sample=4),dict(fields=0,prepare=5,sample=5)]:
            row['draft_sample']=evidence
            (dest/'shard.json').write_text(json.dumps(shard))
            with self.assertRaisesRegex(ValueError,'Missing draft sample'):
                b.shard_summary(fixture,trial,1)
        row['draft_sample']=dict(fields=162,prepare=5,sample=5)
        (dest/'shard.json').write_text(json.dumps(shard))
        with patch.object(b,'summary',return_value='valid'):
            self.assertEqual(b.shard_summary(fixture,trial,1),'valid')
        with self.assertRaisesRegex(ValueError,'Unexpected draft sample'):
            b.shard_summary(fixture,base,1)

    def test_draft_worker_hook_and_capture(self):
        import runpy
        from types import SimpleNamespace as NS
        seen=[]
        class Original:
            def init_worker_extension(self):
                seen.append('base')
            def lx_shard(self):
                return dict(rank=0)
        stage=NS(ShardTiming=Original,install=lambda:None)
        npu=NS(is_current_stream_capturing=lambda:False)
        with patch.dict('sys.modules',{'base_shard910':stage,'torch':NS(npu=npu)}):
            code=runpy.run_path(str(b.host.ROOT/b.SAMPLE_FILE))
        wrapper=code['ShardTiming']()
        bound=NS(ready=True,calls=[0,0],run=lambda kind,args,kw:kind)
        code['_state'].update(binding=bound,fields=162)
        with patch.dict(os.environ,{'DSV41_DRAFT_SAMPLE':'1'}), \
             patch.dict(wrapper.init_worker_extension.__globals__,{'install_sample':lambda:seen.append('sampler')}):
            wrapper.init_worker_extension()
        self.assertEqual(seen,['base','sampler'])
        with self.assertRaises(AssertionError):
            wrapper.lx_shard()
        bound.calls=[5,5]
        self.assertEqual(wrapper.lx_shard(),dict(rank=0,draft_sample=dict(fields=162,prepare=5,sample=5)))
        gate=code['Capture']({(16,):'standard'},bound,0)
        self.assertEqual(gate[(16,)],'standard')
        npu.is_current_stream_capturing=lambda:True
        self.assertEqual(gate[(16,)](),0)
        with self.assertRaises(AssertionError):
            gate[(8,)]

    def test_sample_pairing(self):
        import b3_sample_diff as q
        from copy import deepcopy
        path=self.fixture('one',1)
        data=b.read(self.root/'one'/'summary.json')
        for arm in data['audit'].values():
            arm.update(checked_steps=[63],long_checked_steps=[63])
        rows=[json.loads(line) for line in (path/'prepare.jsonl').read_text().splitlines()]
        self.assertTrue(q.checks(data))
        with patch.object(q,'plans'),patch.object(q,'load',side_effect=lambda trial:
                  (None,data,trial if trial else rows)):
            test=deepcopy(rows)
            self.assertTrue(q.compare(None,test)['gate_ok'])
            test[0]['sha256']='b'*64
            test[8]['sha256']='b'*64
            test[8]['counters'][b.DRAFTS]+=1
            test[9]['step_ms'].append(1.)
            result=q.compare(None,test)
            self.assertFalse(result['gate_ok'])
            self.assertEqual([r['changed'] for r in result['changes']],
                             [['sha256'],['sha256','counters'],['steps']])
            with self.assertRaisesRegex(ValueError,'Unpaired'):
                q.compare(None,test[::-1])

    def fixture(self, key, size):
        base = self.root/key
        folder = base/'bench'/b.PROFILE
        folder.mkdir(parents=True)
        plan = self.plan()
        b.save(base/'inputs.json',plan)
        result = dict(profile=b.PROFILE,candidate='compare',weights='dummy',lengths={},fused_audit={})
        if size<8:
            result.update(physical=size,logical=8)
            b.save(folder/'shard.json', dict(logical=8,physical=size,soc='a2',profile=b.PROFILE,
                   kernel_cores='20',engram_nodes=plan['nodes'],snapshot=plan['checkpoint'],
                   shards=[dict(rank=i,groups={k:dict(physical=size,logical=8,rank=i,backend='hccl')
                           for k in ('tp','ep')}) for i in range(size)],kv_cache_memory_bytes=2**30))
        else:
            b.save(base/'bench'/'plan.json',dict(checkpoint=plan['checkpoint'], image_id=self.image,
                   devices=plan['devices'],kernel_cores='20',engram_nodes=plan['nodes'],profiles=[b.PROFILE],
                   prepare_overlay={p:plan['files'][p] for p in b.host.PREPARE_FILES}))
        b.save(folder/'canary.json',dict(prompt=128,tokens=64,temperature=0,seed=77,output_sha256='a'*64))
        rows = []
        events = []
        for n,pre in [(128,''),(2048,'long_')]:
            for m,obj in [('single',result),('fused',result['fused_audit'])]:
                obj[pre+'checked_steps'] = [8]*size
                obj[pre+'greedy_match'] = True
                rows.append(dict(prompt=n,mode='check-'+m,temperature=0,tokens=64,seed=77,sha256='a'*64,
                                 coverage=[dict(checked=8)]*size))
            markers = ('execute','target_graph_in','target_graph_out','draft_graph_in','draft_graph_out')
            events.append(dict(prompt=n,details=[dict(rank=r,rows=[dict(t=6,k=5,new=0)]*10,
                 events=[[i,m,i*5+j] for i in range(10) for j,m in enumerate(markers)]) for r in range(size)]))
        for n in (128,2048):
            t = 9.+size
            result['lengths'][str(n)] = {m:dict(**b.describe([t]*8),accept=4.,decode_tps=100.)
                                         for m in b.MODES}
            for seed in range(77,81):
                for m in (b.MODES if seed%2 else b.MODES[::-1]):
                    rows.append(dict(prompt=n,seed=seed,mode=m,tokens=256,temperature=1,
                        rank_means=[t]*size,step_ms=[t,t],sha256='a'*64,decode_tps=100.,
                        counters={b.ACCEPTED:12,b.DRAFTS:4},coverage=[] if m=='off' else [dict(fallback=0)]*size))
        stats = {p:[1100,1100,0,0,0,0] for p in ('inputs','tables','metadata','engram')}
        cpu = [dict(mode=m,repeat=i,greedy_match=True,ranks=[dict(rank=r,samples=[stats]) for r in range(size)])
               for m in b.MODES for i in range(2)]
        b.save(folder/'prepare.json',result)
        (folder/'prepare-events.jsonl').write_text(''.join(json.dumps(dict(mode=m,**e))+'\n'
                for m in ('fused','single') for e in events))
        for filename,records in [('prepare-cpu.jsonl',cpu),('prepare.jsonl',rows)]:
            (folder/filename).write_text(''.join(json.dumps(row)+'\n' for row in records))
        if size<8:
            b.save(folder/'events.json',events)
        else:
            b.save(folder/'diagnostics.json',dict(timed=events))
        b.save(base/'summary.json',b.stage_summary(base,plan,size))
        return folder

    def test_replay_verdict(self):
        plan = dict(soc='a2',image_id=self.image,weights='dummy')
        diag = dict(unstable_lengths=[2048],first_unstable_token={2048:12})
        report = dict(**plan,profiles={b.PROFILE:{}},diagnostics={b.PROFILE:diag},
                      failed_comparisons=[b.PROFILE+'_unstable'])
        path = self.root/'summary.json'
        b.save(path,report)
        self.assertEqual(replay_verdict(self.root,plan,diag),'off_greedy_replay_rejected')
        with self.assertRaisesRegex(ValueError, 'Raw replay'):
            replay_verdict(self.root,plan,dict(diag,first_unstable_token={2048:13}))
        with self.assertRaisesRegex(ValueError, 'Unrelated inner'):
            replay_verdict(self.root,dict(plan,image_id='another'),diag)
        report['failed_comparisons'] = []
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, 'inconsistent inner'):
            replay_verdict(self.root,plan,diag)
        diag.update(unstable_lengths=[],first_unstable_token={})
        path.write_text(json.dumps(report))
        self.assertEqual(replay_verdict(self.root,plan,diag),'no_replay_rejection')

    def test_offline_eight_without_outer_summary(self):
        for name, size in b.STAGES.items():
            folder = self.fixture(name, size)
        bench = folder.parent
        (bench.parent/'summary.json').unlink()
        plan = b.read(bench/'plan.json')
        plan.update(soc='a2', revision='r', weights='dummy', lengths=[128,2048], tokens=256, repeat=4,
                    seed=77, temperature=1, memory=.9, context=8192, draft='graph', diagnose=True,
                    hccl_mode='inherit', sum_method='native', prepare_cpu=True, prepare_events=True,
                    prepare_t6='compare', triton_cache=True, operators=False)
        (bench/'plan.json').write_text(json.dumps(plan))
        options = dict(model='/weights', load_format='dummy', quantization='ascend', tensor_parallel_size=8,
                       max_num_seqs=1, enable_expert_parallel=True, engram_config={'cpu_offload':True},
                       enable_prefix_caching=False, gpu_memory_utilization=.9, max_model_len=8192,
                       speculative_config=dict(method='dspark', num_speculative_tokens=5,
                                               draft_sample_method='probabilistic', enforce_eager=False))
        done = dict(profile=b.PROFILE, versions={}, soc='a2', checkpoint=plan['checkpoint'],
                    options=options, diagnose=True, sum_method='native', hccl_mode='inherit')
        (bench/'check').mkdir()
        b.save(bench/'check'/'done.json',dict(soc='a2',versions={},hccl='passed',chips=list(range(8)),
                                             checkpoint=plan['checkpoint']))
        b.save(folder/'done.json',done)
        canary = b.read(folder/'canary.json')
        canary.update(prompt_sha256='b'*64)
        (folder/'canary.json').write_text(json.dumps(canary))
        diag = b.read(folder/'diagnostics.json')
        diag['greedy'] = [dict(canary, prompt=n) for n in (128,128,2048,2048)]
        diag['greedy'][1]['output_sha256'] = 'c'*64
        for r in diag['timed']:
            r.update(prompt_sha256='b'*64, seed=77, tokens=96, temperature=1)
        (folder/'diagnostics.json').write_text(json.dumps(diag))
        with self.assertRaises(FileNotFoundError):
            review(self.root,'eight')
        with patch('b3_review.measure') as validate:
            result = review(self.root, 'four', [bench])
            self.assertEqual(validate.call_count, 2)
            item = result['inspect_eight_1']
            self.assertFalse(item['host_exit_verified'])
            self.assertEqual(item['inner_replay_verdict'], 'inner_summary_missing')
            self.assertTrue(item['observed_only'])
            self.assertEqual(item['unstable_lengths'], [128])
            self.assertEqual(item['lengths']['128']['modes']['single']['delta_mean_ms'], 4.)
            self.assertNotIn('b'*64,json.dumps(result))
            self.assertFalse((bench.parent/'summary.json').exists())
            with self.assertRaisesRegex(ValueError, 'Repeated directory'):
                review(self.root,'four',[bench,bench])
            with self.assertRaisesRegex(ValueError, 'through four'):
                review(self.root,'eight',[bench])
            for key, other in [('revision','s'),('weights','real'),('image_id','different')]:
                (bench/'plan.json').write_text(json.dumps(dict(plan,**{key:other})))
                with self.assertRaises(ValueError):
                    review(self.root,'four',[bench])
            (bench/'plan.json').write_text(json.dumps(plan))
            (folder/'done.json').unlink()
            with self.assertRaises(FileNotFoundError):
                review(self.root,'four',[bench])

    def test_offline_review(self):
        for name, size in b.STAGES.items():
            self.fixture(name,size)
        with patch.object(b, 'plan', side_effect=AssertionError('offline only')):
            result = review(self.root,'eight')
        self.assertEqual(list(result),list(b.STAGES))
        self.assertTrue(all(not r['flags'] for r in result.values()))
        self.assertNotIn('a'*64,json.dumps(result))
        f = result['four']['lengths']['128']['modes']['fused']
        self.assertEqual(f['delta_mean_ms'],2.)
        self.assertEqual(f['delta_device_rank0_ms']['cycle_ms'],0.)
        self.assertEqual(f['same_output'],[True]*4)
        self.assertEqual(f['checked_steps'],[8]*4)
        (self.root/'eight'/'summary.json').unlink()
        self.assertNotIn('eight',review(self.root,'four'))
        with self.assertRaises(FileNotFoundError):
            review(self.root,'eight')

    def test_review_does_not_equate_coverage_and_agreement(self):
        p = self.fixture('one',1)
        data = b.read(p/'prepare.json')
        data['greedy_match'] = False
        (p/'prepare.json').write_text(json.dumps(data))
        for filename in ('prepare.jsonl','prepare-cpu.jsonl'):
            path = p/filename
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            if filename=='prepare.jsonl':
                rows[0]['sha256'] = 'b'*64
                rows[5]['sha256'] = 'c'*64
            else:
                rows[0]['greedy_match'] = False
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        (self.root/'one'/'summary.json').write_text(json.dumps(b.summary(p,1)))
        out = review(self.root,'one')['one']
        self.assertIn('off_differs_from_canary_in_cpu_probe',out['flags'])
        self.assertIn('128_single_greedy_mismatch',out['flags'])
        self.assertFalse(out['lengths']['128']['greedy_candidates_equal'])
        f = out['lengths']['128']['modes']['fused']
        self.assertTrue(f['greedy_matches_off'])
        self.assertEqual(f['same_output'],[False,True,True,True])
        self.assertEqual(out['lengths']['128']['modes']['single']['checked_steps'],[8])

    def test_review_rejects_ambiguous_evidence(self):
        p = self.fixture('one',1)
        rows = [json.loads(line) for line in (p/'prepare.jsonl').read_text().splitlines()]
        for pos, value, why in [(0,'0'*64,'canary'),(3,'1'*64,'Contradictory'),(5,'bad','digest')]:
            edited = rows.copy()
            edited[pos] = dict(edited[pos],sha256=value)
            (p/'prepare.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in edited))
            (self.root/'one'/'summary.json').write_text(json.dumps(b.summary(p,1)))
            with self.assertRaisesRegex(ValueError,why):
                review(self.root,'one')

    def test_compare(self):
        self.fixture('one',1)
        self.assertEqual(list(b.compare(self.root)['stages']),['one'])
        with self.assertRaises(FileNotFoundError):
            b.compare(self.root,before='four')
        self.fixture('two',2)
        self.fixture('four',4)
        self.fixture('eight',8)
        obj = b.compare(self.root)
        self.assertEqual(obj['adjacent_delta_ms']['eight_minus_four']['2048']['single'],4.)
        self.assertEqual(obj['stages']['one']['events']['off']['128']['ranks'][0]['target_graph_ms'],1.)
        self.assertEqual(obj['stages']['two']['events']['fused']['128']['ranks'][1]['cycle_ms'],5.)
        self.assertEqual(obj['stages']['eight']['cpu']['off']['total']['wall_mean_us'],4.4)
        self.assertEqual(obj,json.loads(json.dumps(obj)))
        p = self.root/'two'/'inputs.json'
        p.write_text('{}')
        with self.assertRaisesRegex(ValueError,'Mismatched'):
            b.compare(self.root)

    def test_reject_incomplete(self):
        folder = self.fixture('one',1)
        path = folder/'prepare.jsonl'
        records = path.read_text().splitlines()
        for index in (1,12):
            path.write_text('\n'.join(records[:index]+records[index+1:]))
            with self.assertRaises(ValueError):
                b.summary(folder,1)
        path.write_text('\n'.join(records))
        with self.assertRaises(ValueError):
            b.summary(folder,8)
        shard = folder/'shard.json'
        data = b.read(shard)
        data['snapshot'] = {}
        shard.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'partial-rank'):
            b.shard_summary(self.root/'one',self.plan(),1)


if __name__=='__main__':
    unittest.main()
