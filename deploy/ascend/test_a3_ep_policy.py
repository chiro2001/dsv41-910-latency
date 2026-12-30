"""CPU checks for the opt-in A3 AllGather policy and launcher boundary."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from enum import Enum
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import host


class Policy(Enum):
    AUTO = 0
    ALLGATHER = 1


@dataclass(frozen=True)
class Hardware:
    moe_comm_policy: Policy
    device: object


def fixture():
    profile = Hardware(Policy.AUTO, object())
    fc = NS(get_current_hardware_profile=lambda: profile, MoECommPolicy=Policy)
    cfg = NS(load_config=NS(load_format='dummy'),
             parallel_config=NS(tensor_parallel_size=8,enable_expert_parallel=True,
                                enable_eplb=False,data_parallel_size=1,pipeline_parallel_size=1))
    return fc,cfg


class A3PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('worker_trace',host.ROOT/'runner/trace910.py')
        cls.trace=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.trace)

    def test_policy_only(self):
        fc,cfg=fixture()
        previous=fc.get_current_hardware_profile()
        self.assertEqual(self.trace.select_ep_allgather(fc,cfg,8),'AUTO')
        self.assertEqual(fc.get_current_hardware_profile(),Hardware(Policy.ALLGATHER,previous.device))
        self.assertEqual(previous.moe_comm_policy,Policy.AUTO)
        self.assertEqual(cfg.parallel_config.tensor_parallel_size,8)

    def test_wrong_world_or_config(self):
        for world,key,val in ((2,None,None),(8,'tensor_parallel_size',4),(8,'enable_eplb',True),
                              (8,'enable_expert_parallel',False),(8,'pipeline_parallel_size',2),
                              (8,'data_parallel_size',2),(8,'load_format','safetensors')):
            fc,cfg=fixture()
            if key:
                setattr(cfg.load_config if key=='load_format' else cfg.parallel_config,key,val)
            with self.assertRaises(RuntimeError):
                self.trace.select_ep_allgather(fc,cfg,world)
            self.assertEqual(fc.get_current_hardware_profile().moe_comm_policy,Policy.AUTO)

    def plan(self, *changes):
        args=['host.py','plan','--soc','a3','--weights','dummy','--profiles',host.TAIL_EP,
              '--kernel-cores','24','--hccl-mode','deterministic','--prepare-t6','compare',
              '--a3-ep-allgather',*changes]
        with patch.dict(os.environ,{},clear=True),patch.object(sys,'argv',args), \
                patch.object(host,'revision',return_value='a'*40), \
                redirect_stdout(io.StringIO()) as result, redirect_stderr(io.StringIO()):
            host.main()
        return json.loads(result.getvalue())

    def test_plan(self):
        p=self.plan()
        self.assertTrue(p['a3_ep_allgather'])
        self.assertNotIn('ep_prefetch',p)
        self.assertTrue({'runner/trace910.py','deploy/ascend/engine.py'}<=set(p['prepare_overlay']))
        for changes in (('--soc','a2'),('--weights','real'),('--profiles',host.TAIL_DQ),
                        ('--kernel-cores','20'),('--hccl-mode','aiv'),('--sum-method','gather'),
                        ('--prepare-t6','single'),('--paired-dummy',),('--draft','eager')):
            with self.subTest(changes=changes),self.assertRaises(SystemExit):
                self.plan(*changes)

    def test_prefetch_options(self):
        for mode in ('split','full','stagger'):
            p=self.plan('--ep-prefetch',mode)
            self.assertEqual(p['ep_prefetch']['plan'],mode)
            self.assertEqual(set(p['ep_prefetch']['sources']),{'emit.py','build.sh'})
        for mode in ('split','stagger'):
            p=self.plan('--ep-prefetch',mode,'--ep-shared-d84')
            self.assertEqual(p['ep_prefetch']['d84_sources'],host.shared_d84_sources())
        with self.assertRaises(SystemExit):
            self.plan('--ep-prefetch','full','--ep-shared-d84')
        with self.assertRaises(SystemExit):
            self.plan('--ep-shared-d84')
        with self.assertRaises(SystemExit):
            self.plan('--ep-prefetch','full','--soc','a2')
        with patch.object(sys,'argv',['host.py','plan','--ep-prefetch','split']), \
                redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            host.main()

    def test_prefetch_build(self):
        plan=self.plan('--ep-prefetch','full')
        a=NS(docker='docker',image_id='sha256:'+'a'*64)
        with TemporaryDirectory() as d,patch.object(host.subprocess,'run') as run:
            dest=Path(d)
            library=dest/'ep-prefetch/libep8_cross.so'
            run.side_effect=lambda *a,**kw:library.write_bytes(b'mock')
            self.assertEqual(host.build_prefetch(a,plan,dest),library)
            cmd=run.call_args.args[0]
            self.assertIn('--network=none',cmd)
            self.assertIn('--pull=never',cmd)
            self.assertNotIn('--device',cmd)
            self.assertEqual(cmd[-1],'full')
            self.assertTrue(all(x.endswith(':ro') for x in cmd if host.PREFETCH_DIR in x and ':' in x))
            self.assertEqual(len(plan['ep_prefetch']['library_sha256']),64)
            plan['ep_prefetch']['sources'].clear()
            with self.assertRaisesRegex(ValueError,'source changed'):
                host.build_prefetch(a,plan,dest)

    def test_sparse6(self):
        args=['--ep-prefetch','stagger','--ep-shared-d84','--ep-sparse6']
        plan=self.plan(*args)
        self.assertEqual(plan['ep_prefetch']['sparse6_sources'],host.sparse6_sources())
        for bad in (args[:2]+args[3:],['--ep-sparse6'],[*args,'--ep-prefetch','split']):
            with self.assertRaises(SystemExit):
                self.plan(*bad)
        a=NS(docker='docker',image_id='sha256:'+'a'*64,ep_shared_d84=True,ep_sparse6=True)
        with TemporaryDirectory() as tmp,patch.object(host.subprocess,'run') as run:
            def compile_libs(*args,**kw):
                for name in ('libep8_cross.so',*host.SHARED_D84_LIBS,'libprefix.so'):
                    (Path(tmp)/'ep-prefetch'/name).write_bytes(b'test')
            run.side_effect=compile_libs
            host.build_prefetch(a,plan,Path(tmp))
            self.assertEqual(run.call_args.args[0][-3:],['stagger','d84','sparse6'])
            self.assertEqual(len(plan['ep_prefetch']['sparse6_sha256']),64)
            plan['ep_prefetch']['sparse6_sources'].clear()
            with self.assertRaisesRegex(ValueError,'matching sources'):
                host.build_prefetch(a,plan,Path(tmp))

    def test_bitmap_requires_stagger_and_auditable_sources(self):
        args=['--ep-prefetch','stagger','--ep-shared-d84','--ep-sparse6']
        for mode in ('on', 'check'):
            with self.assertRaises(SystemExit):
                self.plan(*args[:-1], '--ep-bitmap', mode)
            plan=self.plan(*args,'--ep-bitmap',mode)
            record=plan['ep_prefetch']
            self.assertEqual(record['bitmap_sources'],host.bitmap_sources())
            a=NS(docker='docker',image_id='sha256:'+'a'*64,ep_shared_d84=True,ep_sparse6=True,ep_bitmap=mode)
            with TemporaryDirectory() as tmp,patch.object(host.subprocess,'run') as run:
                def compile_libs(*args,**kw):
                    folder=Path(tmp)/'ep-prefetch'
                    for name in ('libep8_cross.so',*host.SHARED_D84_LIBS,'libprefix.so'):
                        (folder/name).write_bytes(b'test')
                    (folder/'bitmap').mkdir()
                    for name in host.BITMAP_LIBS:
                        (folder/'bitmap'/name).write_bytes(b'test')
                run.side_effect=compile_libs
                host.build_prefetch(a,plan,Path(tmp))
                self.assertEqual(run.call_args.args[0][-4:],['stagger','d84','sparse6','bitmap'])
                self.assertEqual(set(record['bitmap_libraries']),set(host.BITMAP_LIBS))
                record['bitmap_sources'].clear()
                with self.assertRaisesRegex(ValueError,'matching sources'):
                    host.build_prefetch(a,plan,Path(tmp))

    def test_fast8_plan_and_evidence(self):
        from report import check_fast8
        args = ['--ep-prefetch','stagger','--ep-shared-d84','--ep-sparse6']
        for bad in ([], ['--ep-bitmap','check'], ['--ep-bitmap','on','--rank-trace']):
            with self.assertRaises(SystemExit):
                self.plan(*args,*bad,'--ep-fast8','on')
        p = self.plan(*args,'--ep-bitmap','on','--ep-fast8','check')['ep_prefetch']
        self.assertEqual(p['fast8_sources'],host.fast8_sources())
        self.assertEqual(p['fast8'],'check')
        with self.assertRaises(SystemExit):
            self.plan(*args,'--ep-bitmap','on','--ep-fast8','check','--operators')
        self.assertTrue(self.plan(*args,'--ep-bitmap','on','--ep-fast8','on',
                                  '--operators')['operators'])
        with self.assertRaises(SystemExit):
            self.plan(*args, '--ep-fast8-schedule','both')
        for name in ('base','merge','index','both','grouped','pipeline','gather'):
            p = self.plan(*args,'--ep-bitmap','on','--ep-fast8','on',
                          '--ep-fast8-schedule',name)['ep_prefetch']
            self.assertEqual(p['fast8_schedule'],name)
            self.assertEqual({x for x in host.fast8_libs(name) if x.startswith('gather/')},
                             {'gather/entry.so','gather/wire.so'} if name=='gather' else set())
            self.assertEqual(any(x.endswith('/wire.py') for x in p['fast8_sources']),name=='gather')
            self.assertEqual(p['fast8_sources'],host.fast8_sources(name))
            self.assertEqual('index/entry.so' in host.fast8_libs(name),name in ('index','both','grouped','pipeline','gather'))
            self.assertEqual(any(f.endswith('/merged.cpp') for f in p['fast8_sources']),name in ('merge','both','grouped','pipeline','gather'))
        row = dict(details=[dict(rank=i,hooks=dict(
            gate8=dict(captures=dict(launch=120,take=120),audit={}),
            join8=dict(layers=30,auxiliary=3,audit={}),
            peer8=dict(t6=243,t5=7,errors=0,diff=0,calls=0))) for i in range(8)])
        check_fast8(row,'on')
        with self.assertRaises(ValueError):
            check_fast8(row,'check')
        row['details'][-1]['hooks']['join8']['auxiliary']=0
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            check_fast8(row,'on')

    def test_timed_gather_has_no_reference_work(self):
        from report import check_fast8
        row = dict(prompt=128,details=[])
        for i in range(8):
            row['details'].append(dict(rank=i,hooks=dict(
                gate8=dict(captures=dict(launch=120,take=120),audit={}),
                join8=dict(layers=30,auxiliary=3,audit={}),
                peer8=dict(t6=243,t5=7,errors=0,diff=0,calls=0,groups=[7,4],merged=120),
                ix1=dict(captures={'1':2,'2':8,'3':3},audit={}),
                pipeline=dict(captures={str(k):3 if k<=20 else 2 for k in (2,8,14,20,24,28,32,36)},audit={}),
                wire8=dict(captures=dict(engram=6,projection=1,logits=1),diff=0,errors=0,calls=0))))
        check_fast8(row,'on','gather')
        row['details'][5]['hooks']['wire8']['calls']=1
        with self.assertRaisesRegex(ValueError,'gather'):
            check_fast8(row,'on','gather')

    def test_fast8_per_rank_audit(self):
        from report import check_fast8
        def proof(calls, names):
            return dict(calls=calls, **dict.fromkeys(names.split(), 0))
        row = dict(details=[dict(rank=i, hooks=dict(
            gate8=dict(captures=dict(launch=120, take=120),
                       audit=proof(80, 'tokens nr y post comb pre logits scores raw q s')),
            join8=dict(layers=30, auxiliary=3,
                       audit=proof(60, 'residual y post comb pre q kv attention auxiliary')),
            peer8=dict(t6=243, t5=7, errors=0, diff=0, calls=169))) for i in range(8)])
        check_fast8(row, 'check')
        hooks = row['details'][-1]['hooks']
        for block, field, bad in [(hooks['peer8'], 'calls', 168),
                                  (hooks['peer8'], 'errors', 1),
                                  (hooks['gate8']['audit'], 'calls', 81),
                                  (hooks['join8']['audit'], 'calls', 30),
                                  (hooks['join8']['audit'], 'auxiliary', 1)]:
            original = block[field]
            block[field] = bad
            with self.assertRaises(ValueError):
                check_fast8(row, 'check')
            block[field] = original

        row['prompt']=128
        for part in row['details']:
            part['hooks']['peer8']['merged']=120
            part['hooks']['ix1']=dict(captures={'1':2,'2':8,'3':3},
                                      audit=proof(0,'meta qli sorted lengths positions counts'))
        check_fast8(row,'check','both')
        row['prompt']=2048
        with self.assertRaisesRegex(ValueError, 'Invalid index audit'):
            check_fast8(row,'check','both')
        for part in row['details']:
            part['hooks']['ix1']['audit']['calls']=8
        check_fast8(row,'check','both')
        with self.assertRaisesRegex(ValueError, 'publication groups'):
            check_fast8(row,'check','grouped')
        for part in row['details']:
            part['hooks']['peer8']['groups']=[7,4]
        check_fast8(row,'check','grouped')
        with self.assertRaisesRegex(ValueError, 'pipeline captures'):
            check_fast8(row,'check','pipeline')
        for part in row['details']:
            counters = dict.fromkeys(('qi qs query quant scale weights key_norm key_rope key_quant key_scale '
                                      'long_rope key_saved scale_saved long_saved c2_wkv c2_gate head_raw '
                                      'norm512 pool_value pool_state pool_inv weight_block').split(),0)
            counters.update(published=8,norm_calls=8,pool_calls=6,c2_calls=6,head_calls=8,weight_calls=8)
            part['hooks']['pipeline'] = dict(
                captures={str(k):3 if k<=20 else 2 for k in (2,8,14,20,24,28,32,36)},audit=counters)
        check_fast8(row,'check','pipeline')
        with self.assertRaisesRegex(ValueError, 'gather'):
            check_fast8(row,'check','gather')
        for part in row['details']:
            part['hooks']['wire8'] = dict(captures=dict(engram=6,projection=1,logits=1),
                                         diff=0,errors=0,calls=6)
        check_fast8(row,'check','gather')
        with self.assertRaisesRegex(ValueError, 'gather'):
            check_fast8(row,'check','pipeline')
        for key, bad in [('calls',5),('errors',1),('diff',1),('captures',{})]:
            wire = row['details'][-1]['hooks']['wire8']
            original = wire[key]
            wire[key] = bad
            with self.assertRaisesRegex(ValueError,'gather'):
                check_fast8(row,'check','gather')
            wire[key] = original
        for part in row['details']:
            del part['hooks']['wire8']
        counters.update(head_calls=7,weight_calls=7)
        with self.assertRaisesRegex(ValueError,'replay count'):
            check_fast8(row,'check','pipeline')
        counters.update(head_calls=8,weight_calls=8)
        for key,bad in [('key_saved',1),('norm_calls',4),('head_calls',0),('c2_calls',5)]:
            original = counters[key]
            counters[key] = bad
            with self.assertRaises(ValueError):
                check_fast8(row,'check','pipeline')
            counters[key] = original
        with self.assertRaisesRegex(ValueError, 'Undeclared'):
            check_fast8(row,'check','grouped')
        for part in row['details']:
            del part['hooks']['pipeline']
        with self.assertRaisesRegex(ValueError, 'publication groups'):
            check_fast8(row,'check','both')
        for part in row['details']:
            del part['hooks']['peer8']['groups']
        hooks['ix1']['audit']['positions']=1
        with self.assertRaisesRegex(ValueError, 'Invalid index audit'):
            check_fast8(row,'check','both')

    def test_bitmap_coverage(self):
        from report import check_bitmap
        def proof(rank):
            stats=dict(mode='check', layers=40, captures=dict(produce=120, consume=120),
                       audit=dict(calls=2520, score=0, ids=0, consume=0, idx=0, tags=0, scale=0, mid=0))
            return dict(rank=rank, hooks=dict(bitmap910=stats))
        row={'details':[proof(i) for i in range(8)]}
        check_bitmap(row,'check')
        bad=row['details'][-1]['hooks']['bitmap910']
        bad['audit']['scale']=1
        with self.assertRaisesRegex(Exception,'audit'):
            check_bitmap(row,'check')
        for rank in row['details']:
            rank['hooks']['bitmap910'].update(mode='on', audit={})
        check_bitmap(row,'on')
        bad['captures']['consume']-=1
        with self.assertRaisesRegex(Exception,'capture'):
            check_bitmap(row,'on')

    def test_sparse6_entry_points(self):
        src=host.ROOT/'probes/engine8/attention6/emit.py'
        spec=importlib.util.spec_from_file_location('sparse_emit',src)
        emit=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(emit)
        with TemporaryDirectory() as tmp:
            emit.emit_sparse_only(Path(tmp))
            ref=(Path(tmp)/'ref/paged_prefix.h').read_text()
            six=(Path(tmp)/'six/paged_prefix.h').read_text()
            for name,which,other in (('prefix',ref,six),('sparse',six,ref)):
                symbol='extern "C" void lx_'+name+'('
                self.assertEqual(which.count(symbol),1)
                self.assertNotIn(symbol,other)

    def test_only_engine_uses_probe(self):
        a=NS(docker='docker',model=Path('/weights-test'),image_id='sha256:test',
             soc='a3',lengths='128,2048',tokens=256,repeat=4,context=8192,memory=.90,
             draft='graph',temperature=1.,seed=77,weights='dummy',eval_prompts=None,
             hccl_mode='deterministic',sum_method='native',kernel_cores='24',trust_remote_code=False,
             diagnose=True,operators=False,rank_trace=False,record_routes=False,timeout=120,
             prepare_t6='compare',prepare_cpu=True,tp8_w2_k=2304,a3_ep_allgather=True)
        with TemporaryDirectory() as tmp,patch.object(host.subprocess,'Popen') as proc:
            proc.return_value.wait.return_value=0
            (Path(tmp)/'done.json').write_text('{}')
            a.ep_prefetch='split'
            a.ep_shared_d84=True
            a.ep_library=Path(tmp)/'libep8_cross.so'
            for profile in ('check',host.TAIL_EP):
                host.run_one(a,[],Path(tmp),profile)
                cmd=proc.call_args.args[0]
                mount=str(a.ep_library)+':/opt/dsv41/probes/w4a8/libep8.so:ro'
                self.assertEqual(mount in cmd,profile!='check')
                self.assertEqual('DSV41_EP_SHARED_D84=1' in cmd,profile!='check')
                self.assertEqual(sum(':/opt/dsv41/d84/' in v for v in cmd),3 if profile!='check' else 0)
                if profile!='check':
                    self.assertLess(cmd.index(mount),cmd.index(a.image_id))
                self.assertEqual('--a3-ep-allgather' in cmd,profile!='check')
                self.assertEqual(any(x.endswith('/runner/trace910.py:ro') for x in cmd),profile!='check')
            a.ep_prefetch,a.ep_sparse6='stagger',True
            host.run_one(a,[],Path(tmp),host.TAIL_EP)
            cmd=proc.call_args.args[0]
            self.assertIn(str(Path(tmp)/'libprefix.so')+':/opt/dsv41/qkv/build/libprefix.so:ro',
                          cmd[:cmd.index(a.image_id)])
            a.ep_sparse6=False
            a.soc,a.kernel_cores,a.a3_ep_allgather='a2','20',False
            a.prepare_t6,a.worker_launch,a.ep_prefetch='single',True,'stagger20'
            host.run_one(a,[],Path(tmp),host.TAIL_EP)
            cmd=proc.call_args.args[0]
            mounts=[v for v in cmd[:cmd.index(a.image_id)] if v.startswith(str(a.ep_library)+':')]
            self.assertEqual(mounts,[str(a.ep_library)+':/opt/dsv41/probes/w4a8/libep20.so:ro'])
            self.assertIn('DSV41_EP_SHARED_D84=1',cmd)
            self.assertIn('--worker-launch',cmd)
            self.assertNotIn('--a3-ep-allgather',cmd)
            self.assertNotIn('HCCL_OP_EXPANSION_MODE=AIV',cmd)
            a.ep_aiv=True
            for profile in ('check',host.TAIL_EP):
                host.run_one(a,[],Path(tmp),profile)
                cmd=proc.call_args.args[0]
                self.assertIn('HCCL_OP_EXPANSION_MODE=AIV',cmd[:cmd.index(a.image_id)])
                self.assertIn('HCCL_DETERMINISTIC=true',cmd[:cmd.index(a.image_id)])
                self.assertEqual(cmd[cmd.index('--hccl-mode')+1],'deterministic')
            a.kernel_cores='24'
            with self.assertRaisesRegex(ValueError,'Unexpected EP prefetch'):
                host.run_one(a,[],Path(tmp),host.TAIL_EP)

    def test_d84_coverage(self):
        rows=[dict(rank=i,hooks=dict(share8=dict(d84_t6=40))) for i in range(8)]
        host.verify_d84(rows)
        for row in rows:
            row['hooks']['paged910']=dict(sparse_c1=20,sparse_c2=18,sparse_checked=3735552,gathers=8,reused=30)
        host.verify_d84(rows,sparse6=True)
        rows[1]['hooks']['paged910']['rejected']={'c1':True}
        with self.assertRaisesRegex(RuntimeError,'rank 1'):
            host.verify_d84(rows,sparse6=True)
        rows[2]['hooks']['share8'].clear()
        with self.assertRaises(RuntimeError):
            host.verify_d84(rows)

    def test_b3_prefetch_requires_20_block_worker_check(self):
        argv=['host.py','plan','--soc','a2','--weights','dummy','--profiles',host.TAIL_EP,
              '--kernel-cores','20','--hccl-mode','deterministic','--prepare-t6','single',
              '--ep-prefetch','stagger20','--ep-shared-d84','--worker-launch','--prepare-cpu']
        with patch.dict(os.environ,{},clear=True),patch.object(host,'revision',return_value='d'*40):
            with patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()) as stream:
                host.main()
            result=json.loads(stream.getvalue())
            self.assertEqual(result['ep_prefetch']['plan'],'stagger20')
            self.assertNotIn('a3_ep_allgather',result)
            self.assertNotIn('requested_expansion',result['ep_prefetch'])
            with patch.object(sys,'argv',argv+['--ep-aiv']),redirect_stdout(io.StringIO()) as stream:
                host.main()
            self.assertEqual(json.loads(stream.getvalue())['ep_prefetch']['requested_expansion'],'AIV')
            with patch.object(sys,'argv',['host.py','plan','--soc','a3','--ep-aiv']),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                host.main()
            for args in (['--kernel-cores','24'],['--soc','a3'],['--sum-method','fp32'],
                         ['--hccl-mode','inherit'],['--ep-prefetch','stagger']):
                with patch.object(sys,'argv',argv+args),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    host.main()
