"""CPU tests. The fake engine only checks control flow and reporting."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from itertools import count
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import comm910
import engine
import host
import report
import rank_trace
import weights


class HostTests(unittest.TestCase):
    def test_host_pressure(self):
        import host_wait
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            proc=base/'proc'
            cg=base/'cg'
            td=proc/'80000000/task/80000001'
            td.mkdir(parents=True)
            (cg/'cpu').mkdir(parents=True)
            (proc/'pressure').mkdir()
            (td/'stat').write_text('80000001 (test ) worker) S '+'0 '*18+'1234')
            (td/'schedstat').write_text('400 200 1')
            (cg/'cpu/cpu.stat').write_text('throttled_time 12000')
            (proc/'pressure/cpu').write_text('some avg10=0.3 total=300')
            a=host_wait.snapshot(proc,cg)
            (td/'schedstat').write_text('8000400 31000200 3')
            (cg/'cpu/cpu.stat').write_text('throttled_time 232000')
            (proc/'pressure/cpu').write_text('some avg10=0.4 total=351')
            b=host_wait.snapshot(proc,cg)
            result=host_wait.difference(a,b)
            self.assertEqual(result['threads'],dict(matched=1,run_sum_ms=8.,wait_sum_ms=31.,
                                                   wait_max_ms=31.,wait_ge_10ms=1))
            self.assertEqual(result['host_cpu_us'],{'some':51})
            self.assertEqual(result['cpu_stat']['throttled_usec'],220)
            self.assertNotIn('cgroup_io_us',result)
            self.assertNotIn('80000001',json.dumps(result))
            (td/'stat').write_text('80000001 (new) S '+'0 '*18+'2345')
            (cg/'cpu.stat').write_text('throttled_usec 2')
            c=host_wait.snapshot(proc,cg)
            self.assertNotIn('threads',host_wait.difference(b,c))
            self.assertNotIn('cpu_stat',host_wait.difference(b,c))

    def test_profile_edges_and_overlap(self):
        import profile_gaps
        rows=[(0,'prefill',800.),(900,'hcom_allReduce',300.),
              (1050,'engram_host_uva_gather_dequant',100.),(1800,'another_stream',400.)]
        rows+= [(t,'prepare_dflash_inputs',10.) for t in range(1000,10000,1000)]
        result=profile_gaps.analyze(sorted(rows))
        self.assertAlmostEqual(result['lead_in']['uncovered_ms'],.1)
        first=result['first3'][0]
        self.assertAlmostEqual(first['window_ms'],1.)
        self.assertAlmostEqual(first['visible_ms'],.4)
        self.assertAlmostEqual(first['max_gap_ms'],.6)
        self.assertAlmostEqual(first['hcom_ms'],.2)
        self.assertAlmostEqual(first['uva_ms'],.1)
        self.assertEqual(result['interior_pairs'],2)
        self.assertAlmostEqual(result['interior_p50_ms'],1.)
        with self.assertRaisesRegex(ValueError,'markers'):
            profile_gaps.analyze([])

    def test_profile_stack_boundaries(self):
        import profile_gaps
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rank,trace in enumerate(synthetic_traces()):
                path=root/'raw'/('rank'+str(rank))/'kernel_details.csv'
                path.parent.mkdir(parents=True)
                events=[]
                # Repeat one complete cycle on independent rank clocks.
                for i in range(11):
                    offset=10**16+880*i
                    base=trace[0][1][0][0]
                    events.extend((offset+int(t),'SparseFlashMlaVllm' if k=='attn' else k,d)
                                  for t,k,d in trace[0][1])
                    events.extend((offset+int(base)+10*j,'SparseFlashMlaVllm',1)
                                  for j in [*range(2,80,2),81,83,85])
                    t=offset+int(base)
                    # A task crossing the end of #79 contains the prepare marker.
                    events.extend([(t+799,'long_stream',5),(t+801,'prepare_dflash_inputs',1),
                                   (t+873,'zero',0),(t+874,'/untrusted/path',1)])
                path.write_text('Name,Start Time(us),Duration(us)\n'+
                                ''.join(f'{k},{t},{d}\n' for t,k,d in sorted(events)))
            report=profile_gaps.read(root,edges=True)
            self.assertEqual(len(report),8)
            self.assertNotIn('untrusted',json.dumps(report))
            self.assertNotIn('before_reduce',profile_gaps.read(path)['single'])
            a,b=report['rank0']['before_reduce'].values()
            self.assertEqual((a['count'],b['count']),(3,4))
            self.assertAlmostEqual(a['uncovered_ms'],.004)
            self.assertAlmostEqual(report['rank5']['before_reduce']['80']['uncovered_ms'],.001)
            self.assertEqual(a['top_gaps'][0]['before'],'long_stream')
            self.assertEqual(b['top_gaps'][0]['after'],'other')
            self.assertAlmostEqual(b['top_gaps'][0]['ms_per_window'],.004)
            self.assertAlmostEqual(b['max_gap_ms'],.004)
            path.write_text(path.read_text().replace('MoeGatingTopKHash','invalid'))
            with self.assertRaisesRegex(ValueError,'88 reductions'):
                profile_gaps.read(path,edges=True)

    def test_decode_edges(self):
        # 80 ms before the first pair, 7 T6 intervals, 90 ms after the last.
        rows=[dict(t=128,k=0,new=1,ns=0)]
        ns=80
        for step in range(8):
            rows.append(dict(t=6,k=5,new=0,ns=ns*10**6))
            ns+=step+1
        rows.append(dict(t=1,k=0,new=0,ns=(ns-8+90)*10**6))
        record=dict(details=[dict(rank=i,rows=rows) for i in reversed(range(8))],decode_s=.025)
        self.assertEqual(report.decode_edges(record),dict(first3_ms=[1.,2.,3.],last3_ms=[5.,6.,7.],
                         before_first_pair_ms=80.,after_last_pair_ms=90.,unpaired_inside_ms=0.,
                         token_minus_t6_ms=-3.))

    def test_quick_check(self):
        import quick910
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'probe'
            args=['host.py','quick-check','--soc','a2','--runtime','ascend','--offline','--output',str(dest)]
            def fake(cmd, **kw):
                self.assertIn('ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7',cmd)
                self.assertNotIn('/weights',' '.join(cmd))
                self.assertTrue(cmd[-1].endswith('inside.sh quick-check 8 a2'))
                src=next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/source:ro'))
                self.assertTrue((src/'deploy/ascend/quick910.py').exists())
                for i in range(8):
                    row=dict(rank=i,soc='a2',world=8,checked=True,
                             times={k:[2. if i==4 else 1.]*quick910.REPEATS for k in quick910.CASES})
                    (dest/f'probe-{i}.json').write_text(json.dumps(row))
            with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake), \
                 patch.object(host,'revision',return_value='a'*40),redirect_stdout(io.StringIO()):
                host.main()
            metrics=json.loads((dest/'quick.json').read_text())['cases']['wo_b']
            self.assertEqual(metrics['slowest_p50'],4)
            self.assertEqual(metrics['max_over_median'],2.)
            import feedback
            packet=feedback.quick([dest])
            self.assertEqual(packet['passes'][0]['wo_b'],metrics)
            self.assertNotIn(tmp,json.dumps(packet))
            with self.assertRaises(ValueError):feedback.quick([dest,dest])
            item=dest/'probe-0.json'
            row=json.loads(item.read_text())
            row['times']['reduce88'][0]=0.
            item.write_text(json.dumps(row))
            with self.assertRaises(ValueError):quick910.collect(dest,8,'a2')
            with self.assertRaises(ValueError):feedback.quick([dest])

    def test_quick_host_path(self):
        import feedback
        import quick910
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'probe'
            args=['host.py','quick-check','--host-path','--comm-world','2','--devices','0,1',
                  '--soc','a3','--runtime','ascend','--offline','--output',str(dest)]
            def fake(cmd, **kw):
                self.assertTrue(cmd[-1].endswith('inside.sh quick-check 2 a3 --host-path'))
                self.assertNotIn('/weights',' '.join(cmd))
                src=next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/source:ro'))
                self.assertTrue((src/'deploy/ascend/hostpath910.py').exists())
                for i in range(2):
                    row=dict(rank=i,soc='a3',world=2,checked=True,
                             times={k:[float(i+1)]*quick910.REPEATS for k in quick910.HOST_CASES})
                    (dest/f'probe-{i}.json').write_text(json.dumps(row))
            with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake), \
                 patch.object(host,'revision',return_value='a'*40),redirect_stdout(io.StringIO()):
                host.main()
            data=feedback.quick([dest])
            self.assertTrue(data['host_path'])
            self.assertEqual(data['passes'][0]['uva_pair']['p50_us'],[1.,2.])
            with self.assertRaisesRegex(ValueError,'Rank evidence mismatch'):
                quick910.collect(dest,2,'a3')
            # Old packets remain valid, new ones require complete samples
            # on every rank and cannot be pooled with older runs.
            new=Path(tmp)/'stage'
            new.mkdir()
            for i in range(2):
                src=dest/f'probe-{i}.json'
                row=json.loads(src.read_text())
                row['stage_version']=1
                row['times'].update({k:[float(i+3)]*quick910.REPEATS
                                     for k in quick910.STAGE_CASES})
                (new/src.name).write_text(json.dumps(row))
            summary=quick910.collect(new,2,'a3',True)
            summary['revision']='a'*40
            (new/'quick.json').write_text(json.dumps(summary))
            data=feedback.quick([new])
            self.assertEqual(data['stage_version'],1)
            self.assertEqual(data['passes'][0]['wall_stage']['p50_us'],[3.,4.])
            with self.assertRaisesRegex(ValueError,'Mixed quick-check'):
                feedback.quick([dest,new])
            del row['times']['flow_stage']
            (new/'probe-1.json').write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'Rank evidence mismatch'):
                feedback.quick([new])
            (new/'probe-1.json').write_bytes((dest/'probe-1.json').read_bytes())
            with self.assertRaisesRegex(ValueError,'Rank evidence mismatch'):
                quick910.collect(new,2,'a3',True)

    def test_host_placement(self):
        import placement910 as plc
        self.assertEqual(plc.node_plan(None,2),[None,None])
        self.assertEqual(plc.node_plan('3,3',2),[3,3])
        for invalid in ('-1,1','2','0,','0,1,2','0,0 1','00,4'):
            with self.assertRaises(ValueError):plc.node_plan(invalid,2)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'node1').mkdir()
            (root/'node1/cpulist').write_text('0-4,7\n')
            with patch.object(os,'sched_getaffinity',side_effect=[{3,6,7},{3,7},{10}]), \
                 patch.object(os,'sched_setaffinity') as set_aff:
                plc.bind_worker(None,root)
                plc.bind_worker(1,root)
                with self.assertRaisesRegex(ValueError,'No allowed'):
                    plc.bind_worker(1,root)
                set_aff.assert_called_once_with(0,{3,7})
            tensor=NS(numel=lambda:8192,element_size=lambda:1,
                      data_ptr=lambda:0x3000,is_pinned=lambda:True)
            buf=[('h2d',tensor,None)]
            self.assertEqual(plc.observe(buf,root)['h2d']['scope'],'unknown')
            (root/'maps').write_text('3000-5000 rw-p 0 0:0 0 /private/test\n')
            (root/'numa_maps').write_text('3000 default N1=1 N3=1 kernelpagesize_kB=4\n')
            sample=plc.observe(buf,root)['h2d']
            self.assertEqual(sample,dict(scope='exact',vma_bytes=8192,bytes=8192,
                                         pinned=True,pages={'1':1,'3':1}))
            tensor.numel=lambda:2048
            self.assertEqual(plc.observe(buf,root)['h2d']['scope'],'containing')
            tensor.numel=lambda:16384
            self.assertEqual(plc.observe(buf,root)['h2d']['scope'],'unknown')

    def test_registered_host_path(self):
        import feedback
        import quick910 as q
        with TemporaryDirectory() as tmp:
            dirs=[]
            def fake(cmd,**kwargs):
                self.assertTrue(cmd[-1].endswith('--host-path --host-nodes '+plan+' --host-register'))
                src=next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/source:ro'))
                self.assertTrue((src/'deploy/ascend/placement910.py').exists())
                for rank,node in enumerate(plan.split(',')):
                    times={k:[1.]*q.REPEATS for k in
                           q.HOST_CASES+q.STAGE_CASES+q.PLACEMENT_CASES+q.REGISTER_CASES}
                    buffers={k:{'scope':'unknown','pinned':True,'pages':{'9':777}} for k in (
                        'h2d','slots','cpu','codes0','scales0','codes1','scales1',
                        'alt_codes0','alt_codes1','alt_scales0','alt_scales1')}
                    row=dict(rank=rank,soc='a2',world=2,checked=True,times=times,
                             host_node=int(node),stage_version=2,host_register=True,buffers=buffers)
                    (dest/f'probe-{rank}.json').write_text(json.dumps(row))
            for plan in ('1,0','0,1'):
                dest=Path(tmp)/plan
                args=['host.py','quick-check','--host-path','--comm-world','2','--devices','0,1',
                      '--host-nodes',plan,'--host-register','--soc','a2','--runtime','ascend',
                      '--offline','--output',str(dest)]
                with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake), \
                     patch.object(host,'revision',return_value='b'*40),redirect_stdout(io.StringIO()):
                    host.main()
                data=feedback.quick([dest])
                self.assertTrue(data['cpu_bound'] and data['host_register'])
                self.assertNotIn('buffers',json.dumps(data))
                self.assertNotIn('host_nodes',json.dumps(data))
                self.assertNotIn('pages',json.dumps(data))
                self.assertEqual(data['pin_status'][0][1]['alt_codes0'],{'pinned':True})
                self.assertEqual(data['passes'][0]['registered_pair']['p50_us'],[1.,1.])
                dirs.append(dest)
            with self.assertRaisesRegex(ValueError,'Mixed quick-check'):
                feedback.quick(dirs)
            row=json.loads((dest/"probe-1.json").read_text())
            del row['buffers']['alt_scales0']
            (dest/'probe-1.json').write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'Missing host'):
                q.collect(dest,2,'a2',True)

    def test_chain_routes(self):
        from chain910 import groups
        ids=[0,0,1,2,3,8,18,18]
        self.assertEqual(groups(ids,4,False,0,2),[[2,1,1,1],[0]*4])
        self.assertEqual(groups(ids,4,True,0,2),[[2,1,0,0],[1,1,0,0]])
        a=groups(ids,4,True,3,8)
        self.assertEqual(sorted(n for g in a for n in g if n),[1,1,1,1,2,2])
        with self.assertRaises(ValueError):groups([32],4,False,0,8)

    def test_chain_quick_check(self):
        import feedback
        import quick910
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'probe'
            args=['host.py','quick-check','--ep-chain','aiv-gather','--soc','a2',
                  '--runtime','ascend','--offline','--output',str(dest)]
            def fake(cmd, **kw):
                self.assertTrue(cmd[-1].endswith('inside.sh quick-check 8 a2 --ep-chain aiv-gather'))
                self.assertNotIn('/weights',' '.join(cmd))
                src=next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/source:ro'))
                for rel in ('deploy/ascend/chain910.py','probes/w4a8/routes.npz','runner/reduce910.py'):
                    self.assertTrue((src/rel).exists())
                for i in range(8):
                    row=dict(rank=i,soc='a2',world=8,checked=True,ep_chain='aiv-gather',
                             times={k:[float(i+1)]*quick910.REPEATS for k in quick910.CHAIN_CASES})
                    (dest/f'probe-{i}.json').write_text(json.dumps(row))
            with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake), \
                 patch.object(host,'revision',return_value='a'*40),redirect_stdout(io.StringIO()):
                host.main()
            data=feedback.quick([dest])
            self.assertEqual(data['ep_chain'],'aiv-gather')
            self.assertEqual(data['passes'][0]['route_reduce2']['slowest_p50'],7)
            with self.assertRaises(ValueError):quick910.collect(dest,8,'a2',False,'inherit')

    def test_comm_async_order(self):
        from operators import main_intervals
        async_task=(10,'allreduceAicpuKernel',60)
        call=(30,'hcom_allReduce',15)
        orphan=(11,'allgatherAicpuKernel',61)
        self.assertEqual(main_intervals([(90,[async_task,orphan,call])]),[(90,[orphan,call])])
        mixed=[(90,[async_task,call]),(100,[async_task])]
        self.assertEqual(main_intervals(mixed),mixed)

    def test_comm_check(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'probe'
            args=['host.py','comm-check','--soc','a3','--runtime','ascend','--offline','--output',str(dest)]
            def fake(cmd, **kw):
                self.assertIn('ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7',cmd)
                self.assertNotIn('/weights',' '.join(cmd))
                self.assertTrue(cmd[-1].endswith('inside.sh comm-check'))
                records=[]
                alt = 'deterministic' if 'DSV41_COMM_COMPARE=deterministic' in cmd else 'aiv'
                for mode in ('inherit',alt,alt,'inherit'):
                    rows=[dict(rank=i,env=comm910.settings(comm910.configured(mode)),
                               ms=[1+i*.1]*64,compute_ms=[8.]*64,combined_ms=[10.]*64,fp_hashes=['fp']*6,fp_max_abs=.01,
                               exact_elements=comm910.ELEMENTS*15) for i in range(8)]
                    summary=comm910.summarize(rows,8,64,mode)
                    self.assertAlmostEqual(summary['mean_ms'],1.7)
                    self.assertTrue(summary['fp_replay_stable'] and summary['fp_ranks_equal'])
                    records.append(summary)
                (dest/'comm.json').write_text(json.dumps(records))
            with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake):
                host.main()
            args[-1]=str(Path(tmp)/'det')
            dest=Path(args[-1])
            args+=['--hccl-mode','deterministic']
            with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake),patch.dict(os.environ,{'HCCL_DETERMINISTIC':'false'}):
                host.main()
            rows=json.loads((dest/'comm.json').read_text())[0]['ranks']
            rows[5]['fp_hashes'][1]='drift'
            s=comm910.summarize(rows,8,64,'inherit')
            self.assertFalse(s['fp_replay_stable'] or s['fp_ranks_equal'])
            rows[4]['ms'][1]=0
            with self.assertRaises(ValueError):
                comm910.summarize(rows,8,64,'inherit')

    def test_partial_comm_groups(self):
        import feedback
        for size,ids in ((2,'1,4'),(4,'0,1,4,5')):
            with self.subTest(size=size),TemporaryDirectory() as tmp:
                dest=Path(tmp)/'probe'
                args=['host','comm-check','--soc','a2','--runtime','ascend','--offline',
                      '--devices',ids,'--comm-world',str(size),'--output',str(dest)]
                def fake(cmd,**kw):
                    self.assertIn('ASCEND_VISIBLE_DEVICES='+ids,cmd)
                    self.assertTrue(cmd[-1].endswith('inside.sh comm-check '+str(size)))
                    self.assertNotIn('/weights',' '.join(cmd))
                    data=[]
                    for mode in ('inherit','aiv','aiv','inherit'):
                        ranks=[dict(rank=i,env=comm910.settings(comm910.configured(mode)),
                                    ms=[1.0]*64,compute_ms=[8.]*64,combined_ms=[10.]*64,
                                    fp_hashes=['hidden']*6,fp_max_abs=.01,device='hidden',
                                    exact_elements=comm910.ELEMENTS*15) for i in range(size)]
                        data.append(comm910.summarize(ranks,size,64,mode))
                    (dest/'comm.json').write_text(json.dumps(data))
                with patch.object(sys,'argv',args),patch.object(host.subprocess,'run',side_effect=fake):
                    host.main()
                path=dest/'comm.json'
                packet=feedback.communication(path,size)
                self.assertEqual([r['world'] for r in packet],[size]*4)
                self.assertNotIn('hidden',json.dumps(packet))
                with self.assertRaises(ValueError):
                    feedback.communication(path)
                rows=json.loads(path.read_text())
                rows[-1]['world']=8
                path.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):
                    feedback.communication(path,size)
        for args in (['plan'],['run'],['comm-check','--comm-precision'],
                     ['comm-check','--hccl-mode','deterministic']):
            with patch.object(sys,'argv',['host',*args,'--comm-world','4']),self.assertRaises(SystemExit):
                host.main()
        for ids in ('0,1','0,1,2,2','0,1,2,3,4,5,6,7'):
            with self.assertRaises(ValueError):
                host.devices(ids,4)

    def test_precision_check(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'results'
            argv=['host','comm-check','--soc','a2','--offline','--runtime','ascend',
                  '--comm-precision','--output',str(dest)]
            def fake(cmd,**kwargs):
                self.assertIn('DSV41_COMM_COMPARE=precision',cmd)
                self.assertNotIn('/weights',' '.join(cmd))
                source=Path(next(x.split(':')[0] for x in cmd if x.endswith(':/source:ro')))
                self.assertTrue((source/'runner/ranksum910.py').is_file())
                summary=[]
                for mode in comm910.PRECISION+comm910.PRECISION[::-1]:
                    rows=[dict(rank=i,env=comm910.settings(comm910.configured(mode)),
                               method=comm910.METHOD.get(mode,'bf16'),ms=[1.]*64,
                               compute_ms=[8.]*64,combined_ms=[9.]*64,fp_hashes=['fp']*6,
                               spaced_fp_hashes=['fp']*6,fp_max_abs=.01,spaced_fp_max_abs=.01,
                               fp_ref_mismatches=0,spaced_fp_ref_mismatches=0,
                               exact_elements=comm910.ELEMENTS*15) for i in range(8)]
                    summary.append(comm910.summarize(rows,8,64,mode))
                (dest/'comm.json').write_text(json.dumps(summary))
            with patch.object(sys,'argv',argv),patch.object(host.subprocess,'run',side_effect=fake), \
                 patch.dict(os.environ,{'HCCL_DETERMINISTIC':'false'}):
                host.main()
            for cmd in (['micro','--comm-precision'],['all','--comm-precision'],
                        ['comm-check','--hccl-mode','deterministic','--comm-precision']):
                with patch.object(sys,'argv',['host',*cmd]),self.assertRaises(SystemExit):
                    host.main()

    def test_wo_fallback(self):
        layers = dict(layouts={'2/29':43}, a6=0, a5=3, b6=39, b5=3,
                      paths=dict(a6={'native':40},a5={'e':3},b6={'native':1,'f':39},b5={'f':3}),
                      rejected={'a6':43,'b6':1})
        item = dict(rank=0,hooks=dict(wo8_layers=layers,wo_a=[5],wo_a_capture=[5],
                                     wo_b=[5,6],wo_b_capture=[5,6]))
        report.check_wo(item,report.ADD_EP,'graph')
        for key,val in [('a6',{}), ('a6',{'f':40}), ('a5',{}), ('b6',{'f':39}),
                        ('b6',{'native':2,'f':39}), ('a5',{'x':3})]:
            with patch.dict(layers['paths'],{key:val}), self.assertRaises(ValueError):
                report.check_wo(item,report.ADD_EP,'graph')
        with patch.dict(layers,{'rejected':{}}), self.assertRaises(ValueError):
            report.check_wo(item,report.ADD_EP,'graph')

    def test_wo_probe(self):
        args = ['host.py','wo-check','--devices','4','--soc','a2','--offline','--runtime','ascend']
        with patch.object(sys,'argv',args), patch.object(host.subprocess,'run') as run:
            with patch.dict(os.environ, {'MODEL_DIR':'/missing', 'BASE_IMAGE':'', 'IMAGE':'ignored'}):
                host.main()
        cmd = run.call_args.args[0]
        self.assertIn('--network=none', cmd)
        self.assertIn('--pull=never', cmd)
        self.assertIn('ASCEND_VISIBLE_DEVICES=4', cmd)
        self.assertIn(host.choose_base('a2', None, host.VERSION), cmd)
        self.assertNotIn('missing', ' '.join(cmd))
        self.assertNotIn('/weights', ' '.join(cmd))
        self.assertTrue(cmd[-1].endswith('inside.sh wo-check'))
        with patch.object(sys,'path',[str(host.ROOT/'runner'),*sys.path]):
            from cores910 import topology
        self.assertEqual(topology(20,40)['grid'],20)
        self.assertEqual(topology(24,48)['grid'],24)
        self.assertEqual(topology(24,48,{'cube_core_num':20,'vector_core_num':40})['grid'],20)
        self.assertEqual(topology(24,48,{'cube_core_num':0,'vector_core_num':0})['grid'],24)
        self.assertEqual(topology(20,40,{'cube_core_num':24,'vector_core_num':48})['grid'],20)

    def test_paged_probe(self):
        import paged_check
        args = ['host.py','paged-check','--devices','0','--soc','a3','--offline','--runtime','ascend']
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            for filename in ('a.safetensors','b.safetensors'):
                (root/filename).touch()
            mapping = {f'{prefix}.{i}.attn.attn_sink': name+'.safetensors'
                       for prefix,n,name in [('layers',40,'a'),('mtp',3,'b')] for i in range(n)}
            mapping['ignored.experts.weight'] = 'unmounted.safetensors'
            index = root/'quant_model_weights.safetensors.index.json'
            index.write_text(json.dumps(dict(weight_map=mapping)))
            plan = paged_check.sink_plan(root)
            self.assertEqual([len(plan[root/f'{k}.safetensors']) for k in ('a','b')], [40,3])
            self.assertEqual([i for k,i,_ in plan[root/'a.safetensors'] if k=='c2'], list(range(2,20)))
            for opts in ([],['--model',str(root)]):
                with patch.object(sys,'argv',args+opts), patch.object(host.subprocess,'run') as run:
                    with patch.dict(os.environ, {'BASE_IMAGE':''}):
                        os.environ.pop('MODEL_DIR',None)
                        host.main()
                cmd = run.call_args.args[0]
                self.assertIn('--network=none', cmd)
                self.assertIn('--pull=never', cmd)
                self.assertIn('ASCEND_VISIBLE_DEVICES=0', cmd)
                self.assertEqual(str(root)+':/weights:ro' in cmd, bool(opts))
                self.assertEqual('PAGED_CHECK_MODEL=/weights' in cmd, bool(opts))
                self.assertTrue(cmd[-1].endswith('inside.sh paged-check'))
            for value in ['../a.safetensors','a.bin',str(root/'a.safetensors'),None]:
                key = 'mtp.0.attn.attn_sink'
                if value is None:
                    del mapping[key]
                else:
                    mapping[key] = value
                index.write_text(json.dumps(dict(weight_map=mapping)))
                with self.assertRaises(ValueError):
                    paged_check.sink_plan(root)

    def test_wkv_planner(self):
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2] / 'runner'), *sys.path]):
            from wkv_layout import layout, stripe_shape
        reference = [i//80 for i in range(1600)]
        self.assertIsNone(layout(reference,[0]*200))
        local = [i//11 for i in range(220)]+[0]*12
        pack,restore = layout(reference,local)
        self.assertEqual(stripe_shape(restore,232),(20,176,160))
        self.assertEqual([pack[p//232][p%232] for p in restore],list(range(1600)))
        self.assertEqual([local[p%232] for p in restore],reference)
        self.assertEqual(stripe_shape(list(range(1600)),200),(1,3200,3200))
        # An irregular order can still be losslessly restored by index_select.
        ref=[3,0,1,2,2,3,1,3,2]*5
        plan,rev=layout(ref,[2,3,1,0,3,2,1])
        self.assertEqual([plan[p//7][p%7] for p in rev],list(range(len(ref))))
        self.assertIsNone(stripe_shape(rev,7))
        restore[-1],restore[-2]=restore[-2],restore[-1]
        self.assertIsNone(stripe_shape(restore,232))

    def test_event_mode_rpc(self):
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2] / 'runner'), *sys.path]):
            import trace910
        worker = NS(model_runner=NS(_lx_rows=[], _lx_events=[], _lx_checks={}))
        npu = NS(synchronize=lambda: None, max_memory_allocated=lambda: 0)
        with patch.dict(sys.modules, {'torch': NS(npu=npu)}), patch.dict(os.environ, {}, clear=True):
            trace910.TimingExtension.lx_fetch(worker, 'events')
            self.assertEqual(worker.model_runner._lx_diag, 'events')
            trace910.TimingExtension.lx_fetch(worker)
            self.assertIs(worker.model_runner._lx_diag, False)

    def test_engram_buffer_metadata(self):
        with patch.object(sys,'path',[str(host.ROOT/'runner'),*sys.path]):
            import trace910
        vec=NS(device=NS(type='cpu'),shape=(24,256),dtype='int8',
               numel=lambda:24*256,element_size=lambda:1,is_pinned=lambda:False)
        codes=NS(_registered=True,tensor=vec,ptrs=object(),pointer='do-not-export')
        m=NS(_codes_uva=codes,_scales_uva=None)
        model=NS(named_parameters=lambda:[],named_modules=lambda:[('engram',m)])
        out=trace910.inspect_weights(model)
        self.assertNotIn('do-not-export',json.dumps(out))
        buf=out['engram_buffers'][0]
        self.assertIsNone(buf['scales'])
        self.assertEqual(buf['codes'],dict(backend='SimpleNamespace',registered=True,
            device_table=True,pinned=False,shape=[24,256],dtype='int8',nbytes=6144))
        def unsupported():
            raise RuntimeError('unavailable')
        vec.is_pinned=unsupported
        self.assertIsNone(trace910.engram_buffer_info(codes)['pinned'])
        self.assertIsNone(trace910.engram_buffer_info(NS())['registered'])
        class View:
            @property
            def tensor(self):
                raise AssertionError('Do not touch lazy views')
        self.assertIsNone(trace910.engram_buffer_info(View())['device_table'])

    def test_rank_memory(self):
        with patch.object(sys,'path',[str(host.ROOT/'runner'),*sys.path]):
            import trace910
        unit=2**30
        dev=NS(max_memory_reserved=lambda:60*unit,memory_allocated=lambda:51*unit,
               memory_reserved=lambda:58*unit,mem_get_info=lambda:(3*unit,64*unit))
        snap=trace910.memory_snapshot(dev)
        self.assertEqual(trace910.memory_snapshot(NS()),{})
        rows=report.rank_memory([{'details':[dict(rank=1,peak=50*unit),dict(rank=0,peak=53*unit,memory=snap)]},
                   {'details':[dict(rank=0,peak=54*unit,memory=dict(snap,free=2*unit)),
                               dict(rank=1,peak=51*unit)]}])
        self.assertEqual(rows,[dict(rank=0,peak_allocated_gib=54,peak_reserved_gib=60,
                                  max_sampled_allocated_gib=51,max_sampled_reserved_gib=58,
                                  min_sampled_device_free_gib=2,device_total_gib=64),
                               dict(rank=1,peak_allocated_gib=51)])

    def test_archived_target_draft_events(self):
        from diagnostics import _spans
        for name in ('p1bank0', 'matched0', 'matched1'):
            path = Path(__file__).resolve().parents[2] / 'results' / (name + '.jsonl')
            with path.open() as f:
                next(f)
                warm = json.loads(next(f))
            for rank, item in enumerate(warm['details']):
                item['rank'] = rank
                item['events'] = [v[:3] for v in item['events']]
                spans = _spans(item, 'graph')
                self.assertEqual(len(spans), 12)
                self.assertTrue(all(len(parts) == 5 and max(parts) == parts[1] for parts in spans))

    def test_tp8_probe(self):
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2] / 'runner'), *sys.path]):
            from w2pad910 import select_k
        seen = []
        self.assertEqual(select_k(seen.append), 288)
        self.assertEqual(seen, [288])

        def probe(k):
            seen.append(k)
            if k == 288:
                raise RuntimeError('Parameter K of GroupedMatmul has incorrect value 288. '
                                   'Reason: GMM_tiling: K should be divisible by 64.')

        self.assertEqual(select_k(probe), 320)
        self.assertEqual(seen, [288, 288, 320])
        for msg in ['out of memory', 'K should be divisible by 64', 'GroupedMatmul: dtype error']:
            def fail(k):
                self.assertEqual(k, 288)
                raise RuntimeError(msg)
            with self.assertRaisesRegex(RuntimeError, msg):
                select_k(fail)

        def bad_padding(k):
            probe(k)
            raise RuntimeError('K320 numerical mismatch')

        with self.assertRaisesRegex(RuntimeError, 'K320 numerical mismatch'):
            select_k(bad_padding)

    def test_soc(self):
        self.assertEqual(host.detect(lambda cmd: 'Ascend910B3'), 'a2')
        def smi(cmd):
            if cmd[-1] == '-l':
                return 'NPU ID : 4'
            if 'board' in cmd:
                self.assertEqual(cmd[-3], '4')
                return 'Chip Name : Ascend910\nNPU Name : 9382'
            return 'Ascend910'
        self.assertEqual(host.detect(smi), 'a3')
        self.assertEqual(host.classify('Ascend910_9382'), 'a3')
        self.assertEqual(host.classify('Chip Name: B3'), 'a2')
        with self.assertRaises(ValueError):
            host.classify('Ascend910B3 Ascend910_9382')
        with self.assertRaises(ValueError):
            host.detect(lambda cmd: 'Ascend910')

    def test_image(self):
        base = 'quay.io/ascend/vllm-ascend:v0.35.0rc1'
        for version in (host.VERSION, '0.35', 'v0.35', '0.35.0rc1'):
            self.assertEqual(host.choose_base('a2', None, version), base + '-openeuler')
            self.assertEqual(host.choose_base('a3', None, version), base + '-a3-openeuler')
        a3 = 'mirror/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler'
        self.assertEqual(host.choose_base('a3', a3, None), a3)
        with self.assertRaises(ValueError):
            host.choose_base('a3', base + '-openeuler', None)
        self.assertEqual(host.choose_base('a2', 'mirror/site:custom', None), 'mirror/site:custom')
        for wrong in (base + '-a3-openeuler', 'mirror/vllm-ascend:nightly-main'):
            with self.assertRaises(ValueError):
                host.choose_base('a2', wrong, host.VERSION)
        for wrong in ('0,1', '0,1,2,3,4,5,6,6', '0,1,2,3,4,5,6,../7'):
            with self.assertRaises(ValueError):
                host.devices(wrong)

    def test_context(self):
        with TemporaryDirectory() as tmp:
            names = host.context(Path(tmp))
            self.assertNotIn('runner/nz8910.py', names)
            nz = host.context(Path(tmp), nz8=True)
            for entry in ('runner/nz8910.py', 'probes/w4a8/nz8_binding.cpp', 'probes/pypto910/s4.hpp',
                          'moe/a3_stream.asc', 'moe/a3_nibbles.h', 'probes/w4a8/token_down.asc'):
                self.assertIn(entry, nz)
            self.assertNotIn('probes/w4a8/routes.npz', nz)
        self.assertIn('mhc/exact/fast/kernel.asc', names)
        self.assertIn('deploy/ascend/engine.py', names)
        self.assertIn('deploy/ascend/diagnostics.py', names)
        for name in ('qkv/wo8_binding.cpp', 'qkv/build_wo8.sh', 'runner/wo910.py','runner/cores910.py',
                     'attention/woa910.asc', 'probes/w4a8/wogen.py', 'qkv/check_wo8.py'):
            self.assertIn(name, names)
        self.assertNotIn('runner/bank910.py', names)
        self.assertFalse(any('runs/' in name or 'results/' in name for name in names))

    def test_image_compile_cache_inputs(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            names=set(host.context(root,nz8=True,stream_ep=True,share8=True,boundary=True,
                                   paged=True,dual=True,reuse=True,core=True))
            recipe=(root/'deploy/ascend/Dockerfile').read_text()
            before,after=recipe.split('RUN bash deploy/ascend/inside.sh build ')
            self.assertNotIn('REVISION',before)
            self.assertIn('ARG REVISION',after)
            def copied(section):
                src=set()
                for line in section.splitlines():
                    if not line.startswith('COPY '):continue
                    for path in line.split()[1:-1]:
                        self.assertTrue((root/path).exists(),path)
                        if path.endswith('/'):
                            src.update(f for f in names if f.startswith(path))
                        else:
                            src.add(path)
                return src
            compiler=copied(before)
            self.assertEqual(compiler|copied(after),names)
            self.assertEqual(compiler,{f for f in names if not f.startswith(('runner/','deploy/'))}
                             -{'LICENSE'}|{'deploy/ascend/build910.py','deploy/ascend/inside.sh'})

    def test_header(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'file.safetensors'
            data = json.dumps({'x': {'data_offsets': [0, 4], 'dtype': 'I8', 'shape': [4]}}).encode()
            data = struct.pack('<Q', len(data)) + data + b'1234'
            file.write_bytes(data)
            self.assertEqual(weights.header(file, {'x'}, {'x': ('I8', 4)}), len(data))
            with self.assertRaises(ValueError):
                weights.header(file, {'y'})
            with self.assertRaises(ValueError):
                weights.header(file, {'x'}, {'x': ('F32', 4)})
            file.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                weights.header(file, {'x'})

    def test_engram_only_on_indexed_shard(self):
        # A shard may have another copy of a key indexed to a different file.
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'file.safetensors'
            raw = json.dumps({'x': {'data_offsets': [0, 4], 'dtype': 'I8', 'shape': [4]},
                              'y': {'data_offsets': [4, 8], 'dtype': 'F32', 'shape': [1]}}).encode()
            data = struct.pack('<Q', len(raw)) + raw + b'12345678'
            file.write_bytes(data)
            expected = {'x': ('I8', 4), 'y': ('I8', 4)}
            self.assertEqual(weights.header(file, {'x'}, expected), len(data))
            with self.assertRaisesRegex(ValueError, 'Engram storage'):
                weights.header(file, {'y'}, expected)
            file.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, 'truncated tensor'):
                weights.header(file, {'x'}, expected)

    def test_refuse_shortcuts(self):
        with self.assertRaises(ValueError):
            weights.check_keys({}, [1, 14])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(weights.DIMS, model_type='deepseek_v41', engram_vocab_size=8192, engram_layer_ids=[1, 14])
            (root / 'config.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Engram'):
                weights.validate(root)


def stream_stats(rank, graph):
    if os.getenv('LX_STREAM_EP') != '1':
        return {}
    return dict(target=dict(validated=40, seen=40, captured=40, owners=[rank]),
                draft=dict(validated=3, seen=3, captured=3 if graph else 0, owners=[rank]))


def trace(rank, fast, count, graph):
    step_ns = (10_000_000 if fast else 12_000_000) + rank * 100
    rows = [dict(t=6, k=5, new=0, ns=j * step_ns, target_graph=6) for j in range(count + 1)]
    if graph:
        for row in rows[:-1]:
            row['draft_graph'] = 5
    hooks = {k: [6] if fast else [] for k in ('qkv910', 'mhc', 'kv910', 'slot910')}
    if os.getenv('LX_QB_ROPE')=='9':hooks.update(qb_rope=[5,6],qb_capture=[5,6])
    if os.getenv('LX_WO8') == '1':
        hooks.update(wo_a=[5, 6], wo_b=[5, 6], wo_a_capture=[6], wo_b_capture=[6],
                     wo8_layers=dict(layouts={'2/29': 43}, a6=40, b6=40, a5=3, b5=3))
    if os.getenv('LX_NZ8') == '1':
        hooks['nz8'] = dict(validated=40, captured=40, t6=40,
                            widths=[320 if os.getenv('LX_TP8_W2_PAD') == '1' else 288])
    if os.getenv('LX_NZ5') == '1':
        hooks['nz5'] = dict(validated=3, t5=3, captured=3 if graph else 0, widths=hooks['nz8']['widths'])
    if os.getenv('LX_SHARE_MODE')=='1,1':
        hooks['share8']=dict(ready=43,active=43,captured=43)
    if os.getenv('LX_WKV_NZ')=='0':
        hooks['engram_tp8']=dict(ready=2,active=2,captured=2,widths=[3712],live_checks=2)
    if os.getenv('LX_BOUNDARY')=='both':
        hooks['mhc']=[]
        hooks['boundary910']=dict(qa=dict(ready=39,captured=39),gate=dict(ready=43,captured=43))
    if os.getenv('LX_PAGED_PREFIX')=='1':
        hooks['paged910']=dict(c1=20,c2=18,t5=3,t6=2,checked=4177920)
    if os.getenv('LX_PAGED_SPARSE')=='1':
        hooks['paged910'].update(sparse_c1=20,sparse_c2=18,sparse_checked=3735552)
    if os.getenv('LX_PAGED_INVERSE')=='1':
        hooks['paged910'].update(inverse=43)
    if os.getenv('LX_SHARE_ADD')=='1':
        hooks['share8'].update(add=43)
    if os.getenv('LX_EP_OVERLAP')=='1' or os.getenv('LX_TP_OVERLAP')=='1':
        hooks['share8'].update(overlap=43)
    if os.getenv('LX_TAIL')=='1':
        hooks['tail910']=dict(rope_checked=[5,6], rope_used=[5,6], head_checked=[5,6], head_captured=[5,6])
    if os.getenv('LX_DUAL_MODE') in ('4','6'):
        hooks['boundary910']['dual']=dict(mode=int(os.environ['LX_DUAL_MODE']),routed=40,shared=40)
    if os.getenv('LX_REUSE')=='1':
        hooks['boundary910'].update(piece=39)
        hooks['paged910'].update(gathers=8,reused=30)
        hooks['reuse']=dict(c2_rope=[6],bias_steps=list(range(5)),w1_mode=12)
    if os.getenv('LX_KERNEL_CORES'):
        with patch.object(sys,'path',[str(host.ROOT/'runner'),*sys.path]):
            from cores910 import topology, expert_plan, ep_plan
        ep = os.getenv('LX_STREAM_EP')=='1'
        args=(topology(20,40),os.environ['LX_KERNEL_CORES'])
        plan = ep_plan(*args) if ep else expert_plan(*args,overlap=os.getenv('LX_TP_OVERLAP')=='1')
        hooks['expert_grid'] = plan
        if ep:
            hooks['reuse'].pop('w1_mode')
        else:
            hooks['reuse']['w1_mode'] = plan['w1_mode']
    hooks['stream_ep'] = stream_stats(rank, graph)
    if os.getenv('LX_AUX')=='1':
        hooks['aux']=dict(lookups=['qli6','qsli6','smla5','smla6'],ngram=True,
                          scan_installed=['draft','target'],graph_limits=[512,1025])
        for j,row in enumerate(rows):
            upper,limit=[(512,512),(513,1025),(1025,1025),(1026,0)][j%4]
            row.update(upper=upper,graph_limit=limit)
    return dict(rank=rank, hooks=hooks, rows=rows, peak=1 << 30)


class FakeLLM:
    def __init__(self, **options):
        self.options = options
        options['speculative_config']['target_model_config'] = object()
        self.diagnose = False
        self.fast = os.environ.get('LX_PATCH','').startswith(engine.PATCHES)
        self.counts = {report.DRAFTS: 0, report.ACCEPTED: 0, report.PROPOSED: 0}

    def get_tokenizer(self):
        return NS(encode=lambda text, **kw: list(text.encode()))

    def get_metrics(self):
        return [NS(name=k, value=v) for k, v in self.counts.items()]

    def generate(self, inputs, sampling, **kw):
        n = sampling.max_tokens
        self.count = n // 4
        self.counts[report.DRAFTS] += self.count
        self.counts[report.PROPOSED] += self.count * 5
        self.counts[report.ACCEPTED] += n - self.count - 1
        m = NS(first_token_ts=0., last_token_ts=.96, first_token_latency=.01)
        return [NS(metrics=m, prompt_token_ids=inputs[0]['prompt_token_ids'], outputs=[NS(token_ids=list(range(n)))])]

    def collective_rpc(self, method, args=()):
        if method == 'lx_install':
            assert args == (False,)
            padded = os.getenv('LX_TP8_W2_PAD') == '1'
            def model(n):
                ep = self.options['enable_expert_parallel']
                e, width = (n // 8, 2304) if ep else (n, 288)
                return dict(weights={
                    'w13_weight': ['w13', [e, 5120, width // 4], 'torch.int32'],
                    'w2_weight': ['w2', [e, 320 if padded else width, 640], 'torch.int32']})
            return [dict(rank=i, target=model(384), draft=model(128), chip='Ascend910B3',
                         hccl_env=comm910.settings(os.environ),
                         hidden_sum=dict(method=os.environ['LX_HIDDEN_SUM'],world=8,t5=7,
                                         t6=243 if os.getenv('LX_AUX')=='1' else 81)
                         if os.getenv('LX_HIDDEN_SUM') else None,
                         stream_ep=stream_stats(i,True),
                         nz8=dict(validated=40, captured=40, t6=40, widths=[320 if padded else 288])
                         if os.getenv('LX_NZ8') == '1' else {},
                         nz5=dict(validated=3, t5=3, captured=3, widths=[320 if padded else 288])
                         if os.getenv('LX_NZ5') == '1' else {},
                         w2_pad=dict(layers=43, rows=[15,36]) if padded else {},
                         speculator='AscendDSparkSpeculator') for i in reversed(range(8))]
        if method == 'lx_route_begin':
            assert not getattr(self,'profile_active',False)
            self.routes_started=True
            return list(range(8))
        if method == 'lx_route_finish':
            import route_data
            assert self.routes_started
            self.routes_started=False
            ids={}
            for name,(layers,t,k,cap) in route_data.SPECS.items():
                rows=[[[(i*13+layer+j)%(8*cap) for j in range(t*k)] for layer in range(layers)]
                      for i in range(10)]
                ids[name]=route_data.aliases(rows,name)
            return [dict(rank=i,steps=10,first_step=1,target_sha256='sensitive-target',
                         draft_sha256='sensitive-draft',**({'ids':ids} if i==0 else {}))
                    for i in reversed(range(8))]
        if method == 'lx_rank0_profile':
            if args[0]:
                assert not getattr(self, 'profile_active', False)
                self.profile_active = True
            else:
                assert self.profile_active
                self.profile_active = False
            return list(range(8))
        assert method == 'lx_fetch'
        graph = not self.options['speculative_config']['enforce_eager']
        details = [trace(i, self.fast, self.count, graph) for i in reversed(range(8))]
        if self.diagnose:
            draft = 'draft_graph' if graph else 'draft'
            for item in details:
                item['events'] = []
                item['event_cpu_ns'] = []
                for row in item['rows']:
                    row.update(engram_pending=True,engram_graph_inputs=False)
                for i in range(self.count + 1):
                    for key, offset in [('execute',0), ('target_graph_in',1), ('target_graph_out',7),
                                        (draft+'_in',8), (draft+'_out',9)]:
                        ms = i*10+offset
                        wall = 999999999 + item['rank']*100000 + ms*1000000
                        item['events'].append([i, key, ms, wall])
                        item['event_cpu_ns'].append(ms*100000)
        self.diagnose = args == ('events',)
        return details


def synthetic_traces():
    traces=[]
    for rank in range(8):
        # Clocks do not agree. The two slowest FFNs alternate by layer.
        rows=[]
        for step in range(7):
            now=rank*1e7+step*880
            events=[(now,'attn',1)]
            for j in range(88):
                if j in [*range(1,80,2),82,84,86]:
                    events.append((now+1,'MoeGatingTopKHash',2))
                gap=8 if (j%8)==rank else 5
                events.append((now+gap,'hcom_allReduce',10-gap))
                now+=10
            rows.append((880,events))
        traces.append(rows)
    return traces


class FlowTests(unittest.TestCase):
    def launch(self, *flags, w2_k=288, nz_label='1', draft_label='1', stream_label='1', diagnose_label='1', operators_label='1', aux_label='1', share_label='1', wkv_label='1', boundary_label='1', paged_label='1', dual_label='1', sparse_label='1', inverse_label='1', add_label='1', reuse_label='1', tail_label='1'):
        def docker_read(cmd):
            if 'info' in cmd:
                return '{"ascend":{}}'
            self.assertIn('inspect', cmd)
            labels = {'io.dsv41.reuse':reuse_label,'io.dsv41.shared-add':add_label,'io.dsv41.inverse':inverse_label,'io.dsv41.sparse':sparse_label,'io.dsv41.paged':paged_label,'io.dsv41.dual':dual_label,'io.dsv41.boundary':boundary_label,'io.dsv41.wkv': wkv_label, 'io.dsv41.share8': share_label, 'io.dsv41.aux': aux_label, 'io.dsv41.operators': operators_label, 'io.dsv41.diagnose': diagnose_label, 'io.dsv41.stream-ep': stream_label, 'io.dsv41.nz5': draft_label, 'io.dsv41.nz8': nz_label, 'io.dsv41.kernels': '1', 'io.dsv41.base': 'mirror/site:custom', 'io.dsv41.soc': 'a2',
                      'org.opencontainers.image.revision': 'test'}
            labels['io.dsv41.core'] = '1'
            labels['io.dsv41.ep-grid'] = '1'
            labels['io.dsv41.ep-overlap'] = '1'
            labels['io.dsv41.tp-overlap'] = '1'
            labels['io.dsv41.tail'] = tail_label
            labels['io.dsv41.weights-v2'] = '1'
            labels['io.dsv41.rank-trace']='1'
            labels['io.dsv41.record-routes']='1'
            labels['io.dsv41.hccl-mode'] = '1'
            labels['io.dsv41.hidden-sum'] = '1'
            labels['io.dsv41.hccl-deterministic'] = '1'
            return json.dumps([dict(Id='sha256:test', Config=dict(Labels=labels))])

        def docker_start(cmd, **kw):
            self.assertIn('--pull=never', cmd)
            self.assertIn('sha256:test', cmd)
            self.assertIn('--runtime=ascend', cmd)
            self.assertIn('ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7', cmd)
            model_mount = next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/weights:ro'))
            if 'dummy' in flags:
                self.assertNotEqual(model_mount,self.model)
                self.assertEqual(set(x.name for x in model_mount.iterdir()),set(weights.DUMMY_FILES[:4]))
                self.assertIn('dummy',cmd)
                self.dummy_mount=model_mount
            else:
                self.assertEqual(model_mount,self.model)
            eval_file=next((Path(x.split(':')[0]) for x in cmd if x.endswith(':/eval-prompts.jsonl:ro')),None)
            dst = next(Path(x.split(':')[0]) for x in cmd if x.endswith(':/results:rw'))
            args = cmd[cmd.index('bash') + 1:]
            with patch.object(engine, 'ROOT', dst), patch.object(sys, 'argv', args), patch.dict(os.environ), \
                 patch.object(engine,'EVAL',eval_file), patch.object(engine,'dummy_snapshot',
                 side_effect=lambda path,mounted: weights.dummy_snapshot(model_mount,mounted=mounted)):
                engine.main()
                for file in dst.glob('operators/*/capture.json'):
                    data=json.loads(file.read_text())
                    data.update(cycles=10, records_per_cycle=400, device_cycle_ms=9.,
                                fixed_order=False, by_name=[], stage_map='unsupported')
                    if data.get('rank_trace'):
                        traces=synthetic_traces()
                        data['cycles']=len(traces[0])
                        report.save(file.parent/'ranks.json',rank_trace.summarize(traces))
                    report.save(file.parent/'summary.json',data)
            return NS(wait=lambda timeout: 0)

        fake_torch = NS(npu=NS(device_count=lambda: 8, get_device_name=lambda i: 'Ascend910B3'))
        modules = dict(torch=fake_torch, torch_npu=NS(), vllm=NS(LLM=FakeLLM, SamplingParams=NS))
        args = ['host', '--offline', '--model', str(self.model), '--base-image', 'mirror/site:custom',
                '--lengths', '128,256', '--tokens', '96', '--repeat', '2', '--output', str(self.root), *flags]
        checkpoint = dict(metadata_sha256='test', engram_bytes=1)
        with patch.object(engine, 'perf_counter', side_effect=count()), patch.object(sys, 'argv', args), patch.dict(sys.modules, modules), \
             patch.object(host, 'validate', return_value=checkpoint), patch.object(engine, 'validate', return_value=checkpoint), \
             patch.object(host, 'capture', docker_read), patch.object(host, 'revision', return_value='test'), \
             patch.object(host, 'detect', return_value='a2'), patch.object(engine, 'versions', return_value={}), patch.object(engine, 'probe_w2', return_value=w2_k), \
             patch.object(host.subprocess, 'run') as run, patch.object(host.subprocess, 'Popen', docker_start), \
             redirect_stdout(io.StringIO()):
            host.main()
        self.assertEqual(run.call_count, 3)
        self.assertIn('inspect', run.call_args_list[0].args[0])
        build = run.call_args_list[1].args[0]
        plan = json.loads((self.root / 'plan.json').read_text())
        selected = plan.get('build_profiles',plan['profiles'])
        nz = any(p in report.NZ_PROFILES for p in selected)
        need_fast = any(p.startswith('fast') for p in selected)
        self.assertIn('BUILD_JOBS='+(flags[flags.index('--build-jobs')+1] if '--build-jobs' in flags else '6'),build)
        self.assertIn('NZ8='+str(int(nz)), build)
        self.assertIn('NZ5='+str(int(any(p in report.NZ_DRAFT for p in selected))), build)
        self.assertIn('SHARE8='+str(int(any(p in report.W8_PROFILES for p in selected))),build)
        self.assertIn('BOUNDARY='+str(int(any(p in report.BOUNDARY_PROFILES for p in selected))),build)
        self.assertIn('PAGED='+str(int(any(p in report.PAGED_PROFILES for p in selected))),build)
        self.assertIn('DUAL='+str(int(any(p in report.DUAL_PROFILES for p in selected))),build)
        self.assertIn('REUSE='+str(int(any(k in report.REUSE_PROFILES for k in selected))),build)
        self.assertIn('CORE='+str(int(any(k in report.CORE_PROFILES for k in selected))),build)
        stream_ep = any(p in report.STREAM_PROFILES for p in selected)
        self.assertIn('STREAM_EP='+str(int(stream_ep)), build)
        if nz or stream_ep:
            self.assertIn('KERNELS='+str(int(need_fast)), build)
        self.assertIn('--network=none', run.call_args_list[1].args[0])
        self.assertIn('--pull=false', run.call_args_list[1].args[0])
        self.assertIn('--nproc-per-node=8', run.call_args_list[2].args[0])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'out'
        self.model = self.root.parent / 'model'
        self.model.mkdir()

    def dummy_metadata(self):
        config=dict(model_type='deepseek_v41',text_config=dict(weights.DIMS,
                    engram_layer_ids=[1,14],engram_vocab_size=16000000,engram_max_ngram_size=4,
                    engram_n_heads=8,engram_head_dim=256))
        desc={f'{role}.{i}.ffn.experts.{j}.{w}.weight':'W4A8_DYNAMIC'
              for role,n,e in [('layers',40,384),('mtp',3,128)]
              for i in range(n) for j in range(e) for w in ('w1','w2','w3')}
        for k,v in zip(weights.DUMMY_FILES,(config,desc,{},{})):
            (self.model/k).write_text(json.dumps(v))
        (self.model/'model.safetensors.index.json').write_text('not a valid index')
        (self.model/'model.safetensors').write_bytes(b'unused')

    def test_dummy_first_ep(self):
        import feedback
        self.dummy_metadata()
        self.launch('--weights','dummy','--suite','first-ep','--kernel-cores','20')
        self.assertFalse(self.dummy_mount.exists())
        self.assertEqual(json.loads((self.model/'config.json').read_text())['text_config']['engram_vocab_size'],16000000)
        plan=self.root/'plan.json'
        body=json.loads(plan.read_text())
        self.assertEqual(body['checkpoint']['engram_rows'],[199180,204824])
        body['image_revision']='c'*40
        plan.write_text(json.dumps(body))
        summary=json.loads((self.root/'summary.json').read_text())
        self.assertTrue(summary['performance_only'])
        self.assertEqual(summary['weights'],'dummy')
        self.assertNotIn('step_reduction_pct',str(summary))
        packet=feedback.brief(feedback.benchmark(self.root))
        self.assertEqual(packet['weights'],'dummy')
        for row in packet['profiles']['native-ep']['metrics'].values():
            self.assertEqual(len(row['edge_mean']['first3_ms']),3)
            self.assertEqual(len(row['edge_mean']['last3_ms']),3)
        self.assertTrue(packet['performance_only'])
        with self.assertRaisesRegex(ValueError,'real weights'):
            feedback.accuracy(packet,['native-ep=1/2'])
        with self.assertRaisesRegex(ValueError,'Dummy routes'):
            feedback.route_packet(self.root,'native-ep')
        body['weights']='real'
        plan.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError,'weights differ'):
            report.report(self.root)

    def test_dummy_diagnostics_in_one_engine(self):
        import feedback
        self.dummy_metadata()
        self.launch('--weights','dummy','--suite','first-ep','--kernel-cores','20',
                    '--tokens','256','--repeat','2','--diagnose')
        plan=self.root/'plan.json'
        body=json.loads(plan.read_text())
        body['image_revision']='c'*40
        plan.write_text(json.dumps(body))
        packet=feedback.brief(feedback.benchmark(self.root))
        self.assertTrue(packet['performance_only'])
        for item in packet['profiles'].values():
            for phase in item['diagnostics']['event_mean_ms'].values():
                self.assertEqual(set(phase),{'cycle_ms','before_target_ms','target_graph_ms',
                                              'between_ms','draft_graph_ms','after_draft_ms'})
                self.assertAlmostEqual(phase['cycle_ms'],sum(v for k,v in phase.items() if k!='cycle_ms'))
            for worker in item['diagnostics']['worker'].values():
                self.assertEqual(worker['thread_ms']['cycle'],1.)
                self.assertEqual(worker['wall_ms']['cycle'],10.)
                self.assertEqual(worker['thread_ms']['target_call'],.6)
                self.assertEqual(worker['target_skew_ms'],dict(mean=.7,p95=.7))
                self.assertEqual(worker['engram_pending_fraction'],1.)
                self.assertEqual(worker['engram_graph_inputs_fraction'],0.)
        self.assertNotIn('event_wall_ns',str(packet))
        self.assertNotIn('event_cpu_ns',str(packet))
        self.assertNotIn('step_reduction_pct',str(packet))

    def test_dummy_metadata_validation(self):
        self.dummy_metadata()
        with self.assertRaisesRegex(ValueError,'only the staged'):
            weights.dummy_snapshot(self.model,mounted=True)
        f=self.model/'quant_model_description.json'
        f.write_text(f.read_text().replace('W4A8_DYNAMIC','W8A8_DYNAMIC',1))
        with self.assertRaisesRegex(ValueError,'Expected W4A8'):
            weights.dummy_snapshot(self.model)
        f=self.model/'config.json'
        config=json.loads(f.read_text())
        config['text_config']['n_routed_experts']=48
        f.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError,'full text model'):
            weights.dummy_snapshot(self.model)

    def test_eval_in_same_engine(self):
        import feedback
        cases=self.model.parent/'cases.jsonl'
        cases.write_text('{"prompt_token_ids":[31,32,33]}\n{"prompt_token_ids":[42]}\n')
        self.launch('--profiles','native-ep','--eval-prompts',str(cases))
        raw=self.root/'native-ep/eval-output.jsonl'
        self.assertEqual([json.loads(z)['index'] for z in raw.read_text().splitlines()],[0,1])
        self.assertEqual(len((self.root/'native-ep/requests.jsonl').read_text().splitlines()),4)
        self.assertFalse((self.root/'check/eval-output.jsonl').exists())
        plan=self.root/'plan.json'
        meta=json.loads(plan.read_text())
        meta['image_revision']='c'*40
        plan.write_text(json.dumps(meta))
        packet=feedback.benchmark(self.root)
        self.assertEqual(packet['evaluation_count'],2)
        for key in ('cases.jsonl','token_ids',meta['evaluation']['sha256']):
            self.assertNotIn(key,json.dumps(packet))
        raw.write_text('')
        with self.assertRaisesRegex(ValueError,'incomplete evaluation'),redirect_stdout(io.StringIO()):
            report.report(self.root)

    def test_eval_guards(self):
        cases=self.model.parent/'cases.jsonl'
        for bad in ([],[-1],[129280],[True],[0]*513):
            cases.write_text(json.dumps(dict(prompt_token_ids=bad)))
            with self.assertRaises(ValueError):engine.eval_inputs(cases,1024)
        cases.write_text('{"prompt_token_ids":[9],"answer":1}')
        with self.assertRaises(ValueError):engine.eval_inputs(cases,8192)
        with self.assertRaises(SystemExit),patch.object(sys,'argv',
                ['host','plan','--weights','dummy','--eval-prompts',str(cases)]):
            host.main()

    def test_real_path_with_mock_hardware(self):
        self.launch('--profiles', 'native,fast,native-ep,fast-ep')
        data = json.loads((self.root / 'summary.json').read_text())
        for suffix in ('', '-ep'):
            profile = 'fast' + suffix
            a = data['profiles'][profile]['128']
            self.assertEqual(a['samples'], 36)  # 2 * (24 - 6), not multiplied by ranks
            self.assertEqual(a['mean_ms'], 10.)
            self.assertEqual(a['p95_ms'], 10.)
            self.assertEqual(a['normalized_tps'], 466.1)
            self.assertAlmostEqual(a['decode_tps'], 95 / .96)
            self.assertEqual(a['slow_rank'], 7)
            self.assertAlmostEqual(a['mean_tokens_per_step'], 95/24)
            self.assertTrue(data['comparisons'][profile]['greedy_match'])
            self.assertAlmostEqual(data['comparisons'][profile]['128']['step_reduction_pct'], 100 / 6)
        with redirect_stdout(io.StringIO()):
            report.report(self.root)
        path = self.root / 'fast/canary.json'
        canary = json.loads(path.read_text())
        canary['output_sha256'] = 'different'
        report.save(path, canary)
        with self.assertRaisesRegex(ValueError, 'canary mismatch'), redirect_stdout(io.StringIO()):
            report.report(self.root)
        self.assertEqual(json.loads((self.root / 'summary.json').read_text())['comparisons']['fast'],
                         dict(greedy_match=False))

    def test_operators(self):
        self.launch('--profiles','native-ep,fast-qb-ep','--diagnose','--operators')
        note=(self.root/'summary.operators.md').read_text()
        self.assertIn('9.0000',note)
        self.assertNotIn('sha256',note)
        self.assertNotIn('sensitive',note)
        for group in ('native-ep','fast-qb-ep'):
            src = self.root/group
            self.assertEqual(len((src/'requests.jsonl').read_text().splitlines()),4)
            self.assertTrue(json.loads((src/'done.json').read_text())['operators'])
            for length in (128,256):
                meta=json.loads((src/'operators'/str(length)/'capture.json').read_text())
                self.assertEqual((meta['length'],meta['tokens'],meta['rank'],meta['steady_intervals']),
                                 (length,96,0,18))

    def test_rank_trace(self):
        self.launch('--profiles','native-ep','--rank-trace','--diagnose')
        note=(self.root/'summary.operators.md').read_text()
        self.assertIn('target_ffn',note)
        self.assertIn('0.7040',note)
        file=self.root/'native-ep/operators/128/ranks.json'
        item=json.loads(file.read_text())
        parts=rank_trace.validate(item,8,7)
        self.assertAlmostEqual(parts['all']['spread_ms'],.231)
        self.assertAlmostEqual(parts['all']['cycle_ms'],.880)
        self.assertAlmostEqual(parts['all']['residual_ms'],.176)
        self.assertEqual(parts['all']['longest_gap_counts'],[66]*8)
        item['intervals'][0]['max_gap_us']+=1
        file.write_text(json.dumps(item))
        with self.assertRaisesRegex(ValueError,'does not reconcile'):
            report.report(self.root)

    def test_gather_rank_trace(self):
        traces=synthetic_traces()
        ref=rank_trace.summarize(traces)
        for rank in traces:
            for _,rows in rank:
                paired=[]
                for t,k,d in rows:
                    if k=='hcom_allReduce':
                        paired.extend([(t,'hcom_allGather',d-1),(t+d-1,'lx_rank_order_sum',1)])
                    else:
                        paired.append((t,k,d))
                rows[:]=[(rows[0][0],'hcom_allGather',.5),*paired]
        self.assertEqual(rank_trace.summarize(traces),ref)
        records=traces[0][0][1]
        idx=next(i for i,r in enumerate(records) if r[1]=='lx_rank_order_sum')
        records.pop(idx-1)
        with self.assertRaisesRegex(ValueError,'Missing AllGather'):
            rank_trace.summarize(traces)

    def test_incomplete_rank_trace(self):
        traces=synthetic_traces()
        traces[1].pop()
        with self.assertRaisesRegex(ValueError,'cycle counts'):
            rank_trace.summarize(traces)
        traces[3][4][1].pop()
        with self.assertRaisesRegex(ValueError,'Expected 88'):
            rank_trace.summarize(traces)
        with self.assertRaisesRegex(ValueError,'two or eight'):
            rank_trace.summarize(traces[:7])

    def test_operators_require_image(self):
        with self.assertRaisesRegex(ValueError,'--operators'):
            self.launch('--operators',operators_label='0')

    def test_operator_parser(self):
        import operators
        path=self.root.parent/'kernel_details.csv'
        rows=['Name,Start Time(us),Duration(us)']
        for i in range(12):
            t=10**16+i*1000
            rows += [f'prepare_dflash_inputs,{t},1',f'hcom_allReduce__abc,{t+1},1',
                     f'hcom_allReduce,{t+1},1',f'hcom_allGather__xyz,{t+2},1',
                     f'/sensitive/path,{t+3},1']
            rows.extend(f'SparseFlashMlaVllm,{t+10+10*j},3' for j in range(43))
        path.write_text('\n'.join(rows))
        data=operators.summarize(path)
        self.assertEqual(data['cycles'],10)
        self.assertEqual(data['device_cycle_ms'],1)
        self.assertEqual(data['records_per_cycle'],47)
        self.assertEqual(data['duplicate_tasks_removed'],12)
        self.assertAlmostEqual(data['sum_position_medians_ms'],.133)
        self.assertEqual(data['stage_map'],'unsupported')
        self.assertNotIn('sensitive',json.dumps(data))
        path.write_text('\n'.join(rows[:60]))
        with self.assertRaisesRegex(ValueError,'Too few'):
            operators.summarize(path)

    def test_shared_intervals(self):
        from operators import main_intervals
        layer=[(0,'lxr_ffn_gate',1),(1,'MoeGatingTopKHash',2),
               (1.5,'DynamicQuantV2',1),(2.5,'lx_share_up',2),
               (3,'lx_ep8_dispatch',1),(4,'lx_ep8_gemmILj5120',2),
               (4.5,'DequantSwigluQuant',.5),(5,'lx_share_down',2),
               (6,'lx_ep8_merge',1),(7,'lx_ep8_gemmILj2304',2),(9,'lx_ep8_sum',1)]
        raw=[(t+10*i,name,dt) for i in range(43) for t,name,dt in layer]
        meta={}
        result=main_intervals([(430,raw)],meta)
        self.assertEqual(len(result[0][1]),43*7)
        self.assertEqual(meta['shared_records_per_cycle'],172)
        self.assertAlmostEqual(meta['shared_side_ms'],.2365)
        self.assertEqual(meta['shared_side_ms'],meta['shared_concurrent_ms'])
        def shared84(records):
            return [(t,k.replace('lx_share_up','lx_share_limited_up')
                        .replace('lx_share_down','_Z4sd84ILi2ELi2ELi4EEv'),dt) for t,k,dt in records]
        joint=shared84(raw[:440])+raw[440:]
        self.assertEqual(main_intervals([(430,joint)]),result)
        for mixed in (shared84(raw),shared84(raw[:429])+raw[429:]):
            self.assertEqual(main_intervals([(430,mixed)]),[(430,mixed)])
        # Refuse to assign a partially missing, reordered or late branch.
        for replacement in [(5,'unknown',2),(5,'lx_share_down',5),(4,'lx_share_down',2)]:
            bad=raw.copy()
            bad[7]=replacement
            self.assertEqual(main_intervals([(430,raw),(430,bad)]),[(430,raw),(430,bad)])

    def test_tp_shared_intervals(self):
        from operators import main_intervals
        target=[(0,'lx_dual_gate',1),(1,'MoeGatingTopKHash',2),
                (1.5,'lx_share_limited_up',2),(3,'lx_nz_tri',3),
                (3.5,'DequantSwigluQuant',1),(5,'lx_share_limited_down',2),
                (6,'lx_nz8_act',1),(7,'lx_tri_down',2),(9,'lx_nz8_sum',1)]
        draft=[(0,'lxr_ffn_gate',1),(1,'MoeGatingTopKHash',2),
               (1.5,'DynamicQuantV2',1),(2.5,'lx_share_up',2),
               (3,'lx_nz5_quant',1),(4,'lx_nz5_up',2),
               (4.5,'DequantSwigluQuant',.5),(5,'lx_share_down',2),
               (6,'lx_nz5_act',1),(7,'lx_nz5_pad',2),(9,'lx_nz5_sum',1)]
        raw=[(t+10*i,name,dt) for i in range(43) for t,name,dt in (target if i<40 else draft)]
        meta={}
        result=main_intervals([(430,raw)],meta)
        self.assertEqual(len(result[0][1]),40*6+3*7)
        self.assertEqual(meta['shared_records_per_cycle'],132)
        self.assertAlmostEqual(meta['shared_side_ms'],.2165)
        self.assertEqual(meta['shared_side_ms'],meta['shared_concurrent_ms'])
        for idx,value in [(2,(1.5,'lx_share_up',2)),(5,(5,'lx_share_limited_down',5)),
                          (361,(401,'unknown',2)),(7,(6,'lx_tokdown',2))]:
            bad=raw.copy()
            bad[idx]=value
            self.assertEqual(main_intervals([(430,raw),(430,bad)]),[(430,raw),(430,bad)])

    def test_optional_worker_clocks(self):
        from diagnostics import stages
        self.launch('--profiles','native-ep','--diagnose')
        path = self.root/'native-ep/diagnostics.json'
        items = json.loads(path.read_text())['timed'][0]['details']
        del items[0]['event_cpu_ns']
        summary = stages(items,'graph')['worker']
        self.assertEqual(summary['thread_ranks'],7)
        self.assertNotIn('thread_ms',summary)
        self.assertEqual(summary['draft_skew_ms']['mean'],.7)
        ticks = items[0]['event_wall_ns']
        ticks[-1] = 0
        with self.assertRaisesRegex(ValueError,'Invalid event_wall_ns'):
            stages(items,'graph')
        for item in items:
            item.pop('event_wall_ns')
            item.pop('event_cpu_ns',None)
        self.assertNotIn('worker',stages(items,'graph'))

    def test_diagnose(self):
        self.launch('--profiles','native-ep,fast-qb-ep','--diagnose')
        summary = json.loads((self.root/'summary.json').read_text())
        self.assertTrue(summary['comparisons']['fast-qb-ep']['greedy_replay_match'])
        fast = summary['diagnostics']['fast-qb-ep']
        self.assertEqual(fast['unstable_lengths'], [])
        data = fast['event_times']['256']
        self.assertEqual(data['samples'], 18)
        self.assertEqual(data['ranks'][7], dict(rank=7, cycle_ms=10., before_target_ms=1.,
                        target_graph_ms=6., between_ms=1., draft_graph_ms=1., after_draft_ms=1.))
        p = self.root/'fast-qb-ep/diagnostics.json'
        logs = json.loads(p.read_text())
        self.assertEqual(len(logs['greedy']),4)
        self.assertNotIn('999999999',p.read_text())
        formal = (self.root/'fast-qb-ep/requests.jsonl').read_text().splitlines()
        self.assertEqual(len(formal),4)
        self.assertNotIn('events',json.loads(formal[0])['details'][0])
        for row in logs['greedy']:
            if row['prompt']==256:
                row['output_sha256']='different'
        report.save(p,logs)
        with self.assertRaisesRegex(ValueError,'replay mismatch'), redirect_stdout(io.StringIO()):
            report.report(self.root,audit=True)
        comp=json.loads((self.root/'audit.json').read_text())['comparisons']['fast-qb-ep']
        self.assertEqual(comp['different_lengths'],[256])
        self.assertFalse(comp['greedy_replay_match'])
        self.assertNotIn('128',comp)
        logs['greedy'][-1]['output_sha256']='third'
        report.save(p,logs)
        with self.assertRaisesRegex(ValueError,'unstable'), redirect_stdout(io.StringIO()):
            report.report(self.root,audit=True)
        out=json.loads((self.root/'audit.json').read_text())
        self.assertEqual(out['diagnostics']['fast-qb-ep']['unstable_lengths'],[256])

    def test_position(self):
        import canary
        self.launch('--profiles','native-ep,fast-qb-ep','--diagnose')
        path = self.root/'fast-qb-ep'/'canary.json'
        warm=json.loads(path.read_text())
        self.assertEqual(warm['prefix_sha256'][-1],warm['output_sha256'])
        sample=canary.compare([self.root,self.root],'native-ep')
        self.assertTrue(sample[0]['stable'])
        self.assertEqual(sample[1]['warm_and_rechecks'],[1,1,1])
        warm['prefix_sha256'][13:]=['x']*51
        warm['output_sha256']='x'
        report.save(path,warm)
        with self.assertRaisesRegex(ValueError,'mismatch|unstable'), redirect_stdout(io.StringIO()):
            report.report(self.root,audit=True)
        audit=json.loads((self.root/'audit.json').read_text())
        self.assertEqual(audit['comparisons']['fast-qb-ep']['first_different_token'],14)
        self.assertEqual(audit['diagnostics']['fast-qb-ep']['first_unstable_token'],{'128':14})
        self.assertNotIn('prefix_sha256',json.dumps(audit))
        self.assertFalse(canary.compare([self.root],'fast-qb-ep')[0]['stable'])

    def test_diagnose_eager_and_bad_event(self):
        self.launch('--profiles','native,fast','--diagnose','--draft','eager')
        data = json.loads((self.root/'summary.json').read_text())
        self.assertEqual(data['diagnostics']['fast']['event_times']['128']['ranks'][0]['draft_propose_ms'],1)
        p=self.root/'fast/diagnostics.json'
        logs=json.loads(p.read_text())
        events=logs['timed'][0]['details'][0]['events']
        events.pop(next(i for i,x in enumerate(events) if x[:2]==[5,'target_graph_out']))
        report.save(p,logs)
        with self.assertRaisesRegex(ValueError,'Incomplete diagnostic events'),redirect_stdout(io.StringIO()):
            report.report(self.root)

    def test_diagnose_old_image(self):
        with self.assertRaisesRegex(ValueError,'rebuild this image'):
            self.launch('--diagnose',diagnose_label='0')

    def test_audit_legacy_ep_and_ratios(self):
        self.launch('--profiles', 'native-ep,fast-ep,fast-qb-ep')
        # Runs before the W2 probe, Wo and NZ workers used fewer fields.
        for profile in ('check', 'native-ep', 'fast-ep', 'fast-qb-ep'):
            path = self.root / profile / 'done.json'
            row = json.loads(path.read_text())
            for name in ('tp8_w2_k', 'w2_k', 'wo8', 'nz8', 'nz5'):
                row.pop(name, None)
            report.save(path, row)
        p = self.root / 'fast-qb-ep/requests.jsonl'
        requests = [json.loads(x) for x in p.read_text().splitlines()]
        requests[0]['counters'][report.ACCEPTED] -= 10
        requests[0]['output_sha256'] = 'changed-sampled-output'
        requests[1]['decode_s'] = .8
        p.write_text(''.join(json.dumps(x) + '\n' for x in requests))
        p = self.root / 'fast-ep/canary.json'
        row = json.loads(p.read_text())
        row['output_sha256'] = 'different'
        report.save(p, row)
        initial = (self.root / 'summary.json').read_bytes()
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'canary mismatch'):
            report.report(self.root, audit=True)
        out = json.loads((self.root / 'audit.json').read_text())
        self.assertEqual(out['failed_comparisons'], ['fast-ep', 'fast-qb-ep_vs_fast-ep'])
        self.assertEqual(out['comparisons']['fast-ep'], {'greedy_match': False})
        self.assertEqual((self.root / 'summary.json').read_bytes(), initial)
        self.assertNotIn('sha256', json.dumps(out))
        self.assertNotIn('changed-sampled-output', json.dumps(out))
        group = out['profiles']['fast-qb-ep']['128']
        self.assertAlmostEqual(group['acceptance_rate'], (71 * 2 - 10) / (48 * 5))
        self.assertEqual([x['seed'] for x in group['requests']], [77, 78])
        comp = out['comparisons']['fast-qb-ep']['128']
        self.assertEqual(comp['output_matches'], 1)
        self.assertEqual(comp['step_wins'], 2)
        self.assertEqual(comp['p95_saved_ms'], 2)
        self.assertAlmostEqual(comp['normalized_gain_pct'], 20.)
        f = comp['decode_factors']
        self.assertAlmostEqual(f['step_factor'] * f['length_factor'] * f['timing_factor'],
                               1 + comp['decode_gain_pct'] / 100)
        with patch.object(sys, 'argv', ['host', 'audit', '--output', str(self.root),
                                       '--profiles', 'native-ep,fast-qb-ep']), \
             patch.object(host, 'capture', side_effect=AssertionError), redirect_stdout(io.StringIO()):
            host.main()
        subset = json.loads((self.root / 'audit-native-ep-fast-qb-ep.json').read_text())
        self.assertEqual(subset['failed_comparisons'], [])
        self.assertEqual(subset['comparisons']['fast-qb-ep']['128'], comp)

    def test_audit_rejects_two_drifting_candidates(self):
        self.launch('--profiles', 'native,fast,fast-qb')
        for name in ('fast', 'fast-qb'):
            path = self.root / name / 'canary.json'
            row = json.loads(path.read_text())
            row['output_sha256'] = 'same-non-native'
            report.save(path, row)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'canary mismatch'):
            report.report(self.root, audit=True)
        out = json.loads((self.root / 'audit.json').read_text())
        self.assertEqual(out['comparisons']['fast-qb_vs_fast'],
                         dict(greedy_match=True, native_greedy_match=False))

    def test_greedy_output_check(self):
        self.launch('--profiles', 'native,fast', '--temperature', '0')
        p = self.root / 'fast/requests.jsonl'
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        rows[-1]['output_sha256'] = 'changed-greedy-output'
        p.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'measured greedy mismatch'):
            report.report(self.root)
        out = json.loads((self.root / 'summary.json').read_text())
        self.assertEqual(out['comparisons']['fast'], dict(greedy_match=True, greedy_requests_match=False))

    def test_w2_layout(self):
        self.launch('--profiles', 'native,fast,native-ep,fast-ep', w2_k=320)
        summary = json.loads((self.root / 'summary.json').read_text())
        self.assertEqual(summary['tp8_w2_k'], 320)
        for name, k in [('native', 320), ('fast', 320), ('native-ep', 2304), ('fast-ep', 2304)]:
            self.assertEqual(json.loads((self.root / name / 'done.json').read_text())['w2_k'], k)
        path = self.root / 'fast/inspection.json'
        data = json.loads(path.read_text())
        data[3]['w2_pad']['layers'] = 42
        report.save(path, data)
        with self.assertRaisesRegex(ValueError, 'padding incomplete'), redirect_stdout(io.StringIO()):
            report.report(self.root)
        data[3]['w2_pad']['layers'] = 43
        data[3]['draft']['weights']['w2_weight'][1][1] = 288
        report.save(path, data)
        with self.assertRaisesRegex(ValueError, 'Unexpected packed W4 draft'), redirect_stdout(io.StringIO()):
            report.report(self.root)

    def test_ep_only_skips_tp8(self):
        self.launch('--profiles', 'native-ep,fast-ep', w2_k=320)
        self.assertIsNone(json.loads((self.root / 'summary.json').read_text())['tp8_w2_k'])

    def test_fused_query(self):
        self.launch('--profiles', ','.join(report.PROFILES),w2_k=320)
        data = json.loads((self.root / 'summary.json').read_text())
        for suffix in ('', '-ep'):
            profile = 'fast-qb' + suffix
            for key in (profile, profile + '_vs_fast' + suffix):
                self.assertTrue(data['comparisons'][key]['greedy_match'])
            req = json.loads((self.root / profile / 'requests.jsonl').read_text().splitlines()[0])
            req['details'][2]['hooks']['qb_capture'] = []
            with self.assertRaisesRegex(ValueError, 'missing from T6 graph'):
                report.measure(req, profile, 'graph')
            req['details'][2]['hooks']['qb_rope'] = [5]
            with self.assertRaisesRegex(ValueError, 'query RoPE inactive'):
                report.measure(req, profile, 'graph')

    def test_fused_output(self):
        with patch.dict(os.environ, {'LX_WO8': '1'}):
            self.launch('--profiles', ','.join(report.PROFILES),w2_k=320)
        data = json.loads((self.root / 'summary.json').read_text())
        for suffix in ('', '-ep'):
            profile = 'fast-qb-wo' + suffix
            for key in (profile, profile + '_vs_fast-qb' + suffix):
                self.assertTrue(data['comparisons'][key]['greedy_match'])
            req = json.loads((self.root / profile / 'requests.jsonl').read_text().splitlines()[0])
            for hook in ('wo_a', 'wo_a_capture', 'wo_b', 'wo_b_capture'):
                hooks = req['details'][5]['hooks']
                previous, hooks[hook] = hooks[hook], [5]
                with self.assertRaisesRegex(ValueError, 'missing from T6 graph'):
                    report.measure(req, profile, 'graph')
                hooks[hook] = previous
            hooks['wo8_layers']['b6'] = 39
            with self.assertRaisesRegex(ValueError, 'Incomplete T6 Wo coverage'):
                report.measure(req, profile, 'graph')
            with self.assertRaisesRegex(ValueError, 'Unexpected wo_a'):
                report.measure(req, 'fast-qb' + suffix, 'graph')

    def test_aux(self):
        self.launch('--profiles',','.join(['native','fast-qb-wo-nz-draft',report.AUX_TP,
                                           'native-ep','fast-qb-wo-stream-ep',report.AUX_EP]),w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        for base,profile in (('fast-qb-wo-nz-draft',report.AUX_TP),('fast-qb-wo-stream-ep',report.AUX_EP)):
            for key in (profile,profile+'_vs_'+base):
                self.assertTrue(result['comparisons'][key]['greedy_match'])
            done=json.loads((self.root/profile/'done.json').read_text())
            self.assertEqual(done['patches'],engine.PATCHES+','+engine.AUX_PATCHES)
            req=json.loads((self.root/profile/'requests.jsonl').read_text().splitlines()[0])
            for field in ('graph_limits','scan_installed','ngram','lookups'):
                bad=deepcopy(req)
                bad['details'][3]['hooks']['aux'].pop(field)
                with self.assertRaisesRegex(ValueError,'Incomplete auxiliary'):
                    report.measure(bad,profile,'graph')
            for field in ('upper','graph_limit'):
                bad=deepcopy(req)
                bad['details'][2]['rows'][3].pop(field)
                with self.assertRaisesRegex(ValueError,'length bound|Wrong graph'):
                    report.measure(bad,profile,'graph')
            with self.assertRaisesRegex(ValueError,'Unexpected auxiliary'):
                report.measure(req,base,'graph')

    def test_aux_guard(self):
        with self.assertRaisesRegex(ValueError,'include auxiliary'):
            self.launch('--profiles',report.AUX_EP,aux_label='0')
        with TemporaryDirectory() as tmp:
            files=host.context(Path(tmp))
            for name in ('meta910','short910','engram910','dynamic910','scan910'):
                self.assertIn('runner/'+name+'.py',files)

    def test_share8(self):
        self.launch('--profiles',','.join(['native',report.AUX_TP,report.W8_TP,
                                           'native-ep',report.AUX_EP,report.W8_EP]),w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        for base,profile in zip((report.AUX_TP,report.AUX_EP),(report.W8_TP,report.W8_EP)):
            for key in (profile,profile+'_vs_'+base):
                self.assertTrue(result['comparisons'][key]['greedy_match'])
            done=json.loads((self.root/profile/'done.json').read_text())
            self.assertEqual(done['patches'],engine.PATCHES+','+engine.AUX_PATCHES+',share8')
            req=json.loads((self.root/profile/'requests.jsonl').read_text().splitlines()[0])
            with self.assertRaisesRegex(ValueError,'Unexpected TP8 W8A8'):
                report.measure(req,base,'graph')
            for field in ('ready','active','captured'):
                bad=deepcopy(req)
                bad['details'][2]['hooks']['share8'][field]=42
                with self.assertRaisesRegex(ValueError,'Incomplete TP8 W8A8'):
                    report.measure(bad,profile,'graph')
    def test_share8_context(self):
        with self.assertRaisesRegex(ValueError,'shared profile'):
            self.launch('--profiles',report.W8_EP,share_label='0')
        with TemporaryDirectory() as tmp:
            files=host.context(Path(tmp),share8=True)
            for name in ('runner/share8.py','qkv/share8_binding.cpp','qkv/build_share8.sh',
                         'probes/w4a8/sharegen.py','probes/w4a8/sharebuild.sh','qkv/qb8.asc',
                         'runner/wkv_layout.py','runner/engram_tp8.py'):
                self.assertIn(name,files)

    def test_gather_sum(self):
        self.launch('--profiles','native-ep,'+report.TAIL_EP,'--hccl-mode','aiv','--sum-method','gather')
        self.assertEqual(json.loads((self.root/'summary.json').read_text())['sum_method'],'gather')
        for group,t6 in [('native-ep',81),(report.TAIL_EP,243)]:
            data=json.loads((self.root/group/'inspection.json').read_text())
            self.assertEqual([r['hidden_sum'] for r in data],[dict(method='gather',world=8,t5=7,t6=t6)]*8)
            data[-1]['hidden_sum']['t5']-=1
            with self.assertRaisesRegex(ValueError,'coverage'):
                report.check_inspection(data,group,'a2',sum_method='gather')
        file=self.root/'native-ep/done.json'
        data=json.loads(file.read_text())
        data['sum_method']='native'
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'hidden sum'):
            report.report(self.root)

    def test_fp32_sum(self):
        self.launch('--profiles','native,fast-qb','--sum-method','fp32')
        self.assertEqual(json.loads((self.root/'summary.json').read_text())['sum_method'],'fp32')
        check=self.root/'check/done.json'
        raw=json.loads(check.read_text())
        raw.pop('sum_method')
        check.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,'preflight'):
            report.report(self.root)

    def test_image_build_concurrency(self):
        self.launch('--profiles','native-ep,fast-qb-ep','--build-jobs','8')

    def test_wkv(self):
        self.launch('--profiles',','.join(['native',report.W8_TP,report.WKV_TP,
                                           'native-ep',report.W8_EP,report.WKV_EP]),w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        for base,profile in [(report.W8_TP,report.WKV_TP),(report.W8_EP,report.WKV_EP)]:
            for key in (profile,profile+'_vs_'+base):
                self.assertTrue(result['comparisons'][key]['greedy_match'])
            done=json.loads((self.root/profile/'done.json').read_text())
            self.assertTrue(done['patches'].endswith(',share8,engram_tp8'))
            self.assertEqual(done['wkv'],'nd')
            req=json.loads((self.root/profile/'requests.jsonl').read_text().splitlines()[0])
            with self.assertRaisesRegex(ValueError,'Unexpected Engram'):
                report.measure(req,base,'graph')
            for k,v in [('ready',1),('active',1),('captured',1),('live_checks',0),
                        ('widths',[]),('widths',[3712,4096]),('widths',[3201]),('widths',[4096])]:
                bad=deepcopy(req)
                bad['details'][2]['hooks']['engram_tp8'][k]=v
                with self.assertRaisesRegex(ValueError,'Engram'):
                    report.measure(bad,profile,'graph')

    def test_wkv_image(self):
        with self.assertRaisesRegex(ValueError,'WKV profile'):
            self.launch('--profiles',report.WKV_EP,wkv_label='0')

    def test_boundary_config(self):
        self.launch('--profiles',','.join(['native','native-ep',*report.BOUNDARY_PROFILES]),w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        for name in report.BOUNDARY_PROFILES:
            self.assertTrue(result['comparisons'][name]['greedy_match'])
            done=json.loads((self.root/name/'done.json').read_text())
            self.assertEqual(done['patches'].endswith(',tail910'), name in report.TAIL_PROFILES)
            trimmed = done['patches'].removesuffix(',tail910')
            patches = trimmed.removesuffix(',bias910,c2meta910')
            self.assertEqual(trimmed!=patches,name in report.REUSE_PROFILES)
            self.assertEqual(done['reuse'],name in report.REUSE_PROFILES)
            self.assertEqual(patches.removesuffix(',paged910').endswith(',engram_tp8,boundary910'),name in report.WKV_PROFILES)
            self.assertEqual(done['boundary'],'both')
            req=json.loads((self.root/name/'requests.jsonl').read_text().splitlines()[0])
            self.assertEqual(done['sparse'],name in report.SPARSE_PROFILES)
            self.assertEqual(done['inverse'],name in report.INVERSE_PROFILES)
            self.assertEqual(done['shared_add'],name in report.ADD_PROFILES)
            self.assertEqual(done['paged'],name in report.PAGED_PROFILES)
            self.assertEqual(done['dual'],('6' if name==report.TAIL_DQ else '4') if name in report.DUAL_PROFILES else None)
            if name in report.PAGED_PROFILES:
                self.assertTrue(patches.endswith(',paged910'))
                for field in ('t6','t5','c1','c2','checked'):
                    bad=deepcopy(req)
                    bad['details'][1]['hooks']['paged910'][field]-=1
                    with self.assertRaisesRegex(ValueError,'Incomplete paged'):
                        report.measure(bad,name,'graph')
            if name in report.SPARSE_PROFILES:
                base={report.SPARSE_TP:report.PAGED_TP,report.SPARSE_EP:report.PAGED_EP,
                      report.SPARSE_DQ:report.DUAL_TP,report.INVERSE_TP:report.SPARSE_TP,
                      report.INVERSE_DQ:report.SPARSE_DQ,report.INVERSE_EP:report.SPARSE_EP,
                      report.ADD_TP:report.INVERSE_TP,report.ADD_DQ:report.INVERSE_DQ,
                      report.ADD_EP:report.INVERSE_EP,report.REUSE_DQ:report.ADD_DQ,
                      report.CORE_DQ:report.REUSE_DQ,report.CORE_EP:report.ADD_EP,
                      report.OVERLAP_EP:report.CORE_EP,report.OVERLAP_DQ:report.CORE_DQ,
                      report.TAIL_EP:report.OVERLAP_EP,report.TAIL_DQ:report.OVERLAP_DQ}[name]
                self.assertTrue(result['comparisons'][name+'_vs_'+base]['greedy_match'])
                for field in ('sparse_c1','sparse_c2','sparse_checked'):
                    bad=deepcopy(req)
                    bad['details'][7]['hooks']['paged910'][field]-=1
                    with self.assertRaisesRegex(ValueError,'Incomplete paged'):
                        report.measure(bad,name,'graph')
            if name in report.INVERSE_PROFILES:
                bad=deepcopy(req)
                bad['details'][0]['hooks']['paged910']['inverse']-=1
                with self.assertRaisesRegex(ValueError,'Incomplete paged'):
                    report.measure(bad,name,'graph')
            if name in report.ADD_PROFILES:
                bad=deepcopy(req)
                bad['details'][0]['hooks']['share8']['add']-=1
                with self.assertRaisesRegex(ValueError,'shared add'):
                    report.measure(bad,name,'graph')
            if name in report.DUAL_PROFILES:
                for field in ('shared','routed','mode'):
                    bad=deepcopy(req)
                    bad['details'][1]['hooks']['boundary910']['dual'][field]-=1
                    with self.assertRaisesRegex(ValueError,'Incomplete dual'):
                        report.measure(bad,name,'graph')
            for field in ('qa','gate'):
                bad=deepcopy(req)
                bad['details'][5]['hooks']['boundary910'][field]['captured']-=1
                with self.assertRaisesRegex(ValueError,'Incomplete mHC'):
                    report.measure(bad,name,'graph')
        with TemporaryDirectory() as tmp:
            files=host.context(Path(tmp),share8=True,boundary=True)
            for name in ('runner/boundary910.py','qkv/boundary_binding.cpp','qkv/build_boundary.sh',
                         'mhc/quant/quant.h','probes/w4a8/mix.asc','probes/w4a8/gate.asc'):
                self.assertIn(name,files)

    def test_paged_context(self):
        with TemporaryDirectory() as tmp:
            files=host.context(Path(tmp),nz8=True,share8=True,boundary=True,paged=True,dual=True)
            for name in ('runner/paged_reference.py','runner/paged910.py','qkv/paged_binding.cpp',
                         'qkv/build_paged.sh','probes/w4a8/shortkv.asc','probes/w4a8/paged_prefix.h',
                         'probes/w4a8/prefix_gather.h',
                         'probes/w4a8/dualgen.py','probes/w4a8/dualbuild.sh','probes/w4a8/splitgen.py'):
                self.assertIn(name,files)
    def test_paged_image(self):
        with self.assertRaisesRegex(ValueError,'paged attention'):
            self.launch('--profiles',report.PAGED_EP,paged_label='0')
    def test_sparse_image(self):
        with self.assertRaisesRegex(ValueError,'sparse attention'):
            self.launch('--profiles',report.SPARSE_EP,sparse_label='0')
        with self.assertRaisesRegex(ValueError,'dual quantization'):
            self.launch('--profiles',report.SPARSE_DQ,dual_label='0')
        with self.assertRaisesRegex(ValueError,'K=320'):
            self.launch('--profiles',report.SPARSE_DQ,w2_k=288)
    def test_inverse_image(self):
        with self.assertRaisesRegex(ValueError,'inverse RoPE'):
            self.launch('--profiles',report.INVERSE_EP,inverse_label='0')
        with self.assertRaisesRegex(ValueError,'dual quantization'):
            self.launch('--profiles',report.INVERSE_DQ,dual_label='0')
    def test_comm_aiv(self):
        self.launch('--profiles','native-ep,fast-qb-ep','--hccl-mode','aiv')
        result=json.loads((self.root/'summary.json').read_text())
        self.assertEqual(result['hccl_env']['HCCL_OP_EXPANSION_MODE'],'AIV')
        file=self.root/'native-ep'/'inspection.json'
        rows=json.loads(file.read_text())
        rows[2]['hccl_env']['HCCL_OP_EXPANSION_MODE']=None
        file.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError,'worker HCCL'):
            report.report(self.root)

    def test_deterministic(self):
        with patch.dict(os.environ,{'HCCL_OP_EXPANSION_MODE':'AIV','HCCL_DETERMINISTIC':'false'}):
            self.launch('--profiles','native,fast-qb','--hccl-mode','deterministic')
        result=json.loads((self.root/'summary.json').read_text())
        self.assertEqual(result['hccl_env']['HCCL_DETERMINISTIC'],'true')
        self.assertEqual(result['hccl_env']['HCCL_OP_EXPANSION_MODE'],'AIV')
        f=self.root/'check'/'done.json'
        data=json.loads(f.read_text())
        data['hccl_env']['HCCL_DETERMINISTIC']='false'
        f.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'Deterministic HCCL'):
            report.report(self.root)

    def test_comm_default(self):
        with patch.dict(os.environ,{'HCCL_OP_EXPANSION_MODE':'AIV'}):
            self.launch('--profiles','native','--hccl-mode','default')
        result=json.loads((self.root/'summary.json').read_text())
        self.assertIsNone(result['hccl_env']['HCCL_OP_EXPANSION_MODE'])

    def test_core_grid(self):
        self.launch('--suite','core',w2_k=320)
        name=report.CORE_DQ
        result=json.loads((self.root/'summary.json').read_text())
        self.assertTrue(result['comparisons'][name+'_vs_'+report.REUSE_DQ]['greedy_match'])
        self.assertEqual([r['grid'] for r in result['expert_grids'][name]], [20]*8)
        req=json.loads((self.root/name/'requests.jsonl').read_text().splitlines()[0])
        for key,value in [('w1_blocks',24),('w2_blocks',24),('w1_mode',12),('w2_mode',3),
                          ('request','24'),('grid',24),('physical',[19,40]),('effective',[24,48])]:
            bad=deepcopy(req)
            bad['details'][4]['hooks']['expert_grid'][key]=value
            with self.assertRaisesRegex(ValueError,'expert grid'):
                report.measure(bad,name,'graph')
        with TemporaryDirectory() as d:
            files=host.context(Path(d),nz8=True,share8=True,boundary=True,paged=True,dual=True,reuse=True,core=True)
            self.assertIn('probes/w4a8/core20gen.py',files)
            self.assertIn('probes/w4a8/core20build.sh',files)
        self.assertEqual(host.suite_profiles('core',288),['native','fast-qb',report.ADD_TP])

    def test_ep_core(self):
        self.launch('--suite','core-ep')
        name=report.CORE_EP
        result=json.loads((self.root/'summary.json').read_text())
        self.assertTrue(result['comparisons'][name]['greedy_match'])
        for baseline in ['fast-qb-ep',report.ADD_EP]:
            self.assertTrue(result['comparisons'][name+'_vs_'+baseline]['greedy_match'])
        self.assertEqual([r['grid'] for r in result['expert_grids'][name]], [20]*8)
        req=json.loads((self.root/name/'requests.jsonl').read_text().splitlines()[0])
        for key,value in [('target',[128,512,6,4,4]),('draft',[192,256,6,2,4]),('grid',24)]:
            bad=deepcopy(req)
            bad['details'][5]['hooks']['expert_grid'][key]=value
            with self.assertRaisesRegex(ValueError,'expert grid'):
                report.measure(bad,name,'graph')
        with TemporaryDirectory() as d:
            files=host.context(Path(d),stream_ep=True,share8=True,boundary=True,paged=True,reuse=True,core=True)
            for file in ('ep8gen.py','ep8build.sh','rollgen.py'):
                self.assertIn('probes/w4a8/'+file,files)
            for file in ('nz_resident.asc','dualgen.py','core20gen.py'):
                self.assertNotIn('probes/w4a8/'+file,files)

    def test_adaptive(self):
        self.launch('--suite','adaptive','--kernel-cores','24',w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        for profile in (report.CORE_EP,report.CORE_DQ):
            self.assertEqual([r['grid'] for r in result['expert_grids'][profile]], [24]*8)
        self.assertEqual(host.suite_profiles('adaptive',288),
                         ['native-ep','fast-qb-ep',report.CORE_EP,'native','fast-qb',report.ADD_TP])

    def test_tail(self):
        self.launch('--suite','tail',w2_k=320)
        summary=json.loads((self.root/'summary.json').read_text())
        for name, base in ((report.TAIL_DQ, report.OVERLAP_DQ), (report.TAIL_EP, report.OVERLAP_EP)):
            self.assertTrue(summary['comparisons'][name]['greedy_match'])
            self.assertTrue(summary['comparisons'][name+'_vs_'+base]['greedy_match'])
            path=self.root/name
            self.assertTrue(json.loads((path/'done.json').read_text())['tail'])
            req=json.loads((path/'requests.jsonl').read_text().splitlines()[0])
            for key in ('rope_checked','rope_used','head_checked','head_captured'):
                bad=deepcopy(req)
                bad['details'][4]['hooks']['tail910'][key]=[6]
                with self.assertRaisesRegex(ValueError,'Incomplete tail'):
                    report.measure(bad,name,'graph')
            if name==report.TAIL_DQ:
                req['details'][7]['hooks']['boundary910']['dual']['mode']=4
                with self.assertRaisesRegex(ValueError,'dual quantization'):
                    report.measure(req,name,'graph')
        self.assertEqual(host.suite_profiles('tail',288),
                         ['native-ep',report.OVERLAP_EP,report.TAIL_EP,'native','fast-qb',report.ADD_TP])
        with TemporaryDirectory() as d:
            files=host.context(Path(d),stream_ep=True,share8=True,boundary=True,paged=True,reuse=True,core=True)
            self.assertIn('runner/tail910.py',files)

    def test_tail_image(self):
        with self.assertRaisesRegex(ValueError,'tail support'):
            self.launch('--suite','tail-ep',tail_label='0')

    def test_overlap_tp(self):
        self.launch('--suite','overlap-tp',w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        name=report.OVERLAP_DQ
        self.assertTrue(result['comparisons'][name]['greedy_match'])
        for base in ('fast-qb',report.CORE_DQ):
            self.assertTrue(result['comparisons'][name+'_vs_'+base]['greedy_match'])
        for row in result['expert_grids'][name]:
            self.assertEqual((row['w1_blocks'],row['w2_blocks'],row['shared_up_blocks'],
                              row['shared_down_blocks']),(18,20,2,2))
        self.assertTrue(json.loads((self.root/name/'done.json').read_text())['tp_overlap'])
        req=json.loads((self.root/name/'requests.jsonl').read_text().splitlines()[0])
        for key in ('w1_blocks','shared_up_blocks','shared_down_blocks'):
            bad=deepcopy(req)
            bad['details'][4]['hooks']['expert_grid'][key]=6
            with self.assertRaisesRegex(ValueError,'expert grid'):
                report.measure(bad,name,'graph')
        req['details'][4]['hooks']['share8']['overlap']=42
        with self.assertRaisesRegex(ValueError,'shared overlap'):
            report.measure(req,name,'graph')
        self.assertEqual(host.suite_profiles('overlap-tp',288),['native','fast-qb',report.ADD_TP])

    def test_overlap_tp24(self):
        self.launch('--profiles',report.OVERLAP_DQ,'--kernel-cores','24',w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        for row in result['expert_grids'][report.OVERLAP_DQ]:
            self.assertEqual((row['w1_blocks'],row['w2_blocks'],row['shared_up_blocks'],
                              row['shared_down_blocks']),(18,24,6,5))

    def test_first_ep_candidate_before_baseline(self):
        name = report.OVERLAP_EP
        launched = []
        original = host.run_one

        def launch(a, flags, path, profile):
            launched.append(profile)
            if profile == 'native-ep':
                early = json.loads((self.root/f'summary-{name}.json').read_text())
                self.assertEqual(list(early['profiles']), [name])
                self.assertEqual(early['comparisons'][name], {'greedy_match': None})
                self.assertEqual([row['grid'] for row in early['expert_grids'][name]], [20]*8)
                self.assertEqual(set(early['profiles'][name]), {'128', '2048'})
            original(a, flags, path, profile)

        with patch.object(host, 'run_one', launch):
            self.launch('--suite','first-ep','--kernel-cores','20','--lengths','128,2048',
                        '--repeat','3','--tokens','512')
        self.assertEqual(launched, ['check',name,'native-ep'])
        plan = json.loads((self.root/'plan.json').read_text())
        self.assertEqual((plan['hccl_mode'],plan['sum_method']), ('inherit','native'))
        self.assertFalse(any(plan[k] for k in ('operators','rank_trace','diagnose','record_routes')))
        result = json.loads((self.root/'summary.json').read_text())
        self.assertIsNone(result['tp8_w2_k'])
        self.assertEqual(result['comparisons'][name], dict(greedy_match=True,greedy_replay_match=None))
        # A failed canary still rejects the observation even without a replay.
        path = self.root/name/'canary.json'
        path.write_text(json.dumps(dict(json.loads(path.read_text()), output_sha256='different')))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,'Greedy canary mismatch'):
            report.report(self.root)

    def test_first_ep_diagnostics(self):
        self.launch('--suite','first-ep','--kernel-cores','20','--diagnose','--rank-trace')
        name = report.OVERLAP_EP
        self.assertFalse((self.root/f'summary-{name}.json').exists())
        result = json.loads((self.root/'summary.json').read_text())
        self.assertTrue(result['comparisons'][name]['greedy_replay_match'])
        self.assertIn('step_reduction_pct',result['comparisons'][name]['128'])
        for profile in (name,'native-ep'):
            trace = json.loads((self.root/profile/'operators/128/ranks.json').read_text())
            self.assertEqual((trace['world'],trace['sections']['all']['boundaries']), (8,88))

    def test_overlap_ep(self):
        self.launch('--suite','overlap-ep')
        result=json.loads((self.root/'summary.json').read_text())
        name=report.OVERLAP_EP
        self.assertTrue(result['comparisons'][name]['greedy_match'])
        self.assertTrue(result['comparisons'][name+'_vs_'+report.CORE_EP]['greedy_match'])
        self.assertTrue(result['comparisons'][name+'_vs_fast-qb-ep']['greedy_match'])
        self.assertEqual([r['grid'] for r in result['expert_grids'][name]], [20]*8)
        self.assertTrue(json.loads((self.root/name/'done.json').read_text())['ep_overlap'])
        for profile in (report.CORE_EP,report.OVERLAP_EP):
            req=json.loads((self.root/profile/'requests.jsonl').read_text().splitlines()[0])
            req['details'][4]['hooks']['share8']['overlap']=42
            with self.assertRaisesRegex(ValueError,'shared overlap'):
                report.measure(req,profile,'graph')

    def test_paged_fallback(self):
        self.launch('--suite','overlap-ep')
        name = report.OVERLAP_EP
        file = self.root/name/'requests.jsonl'
        rows = [json.loads(s) for s in file.read_text().splitlines()]
        def save():
            file.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        failure = dict(layer=0, end=260, sparse=False, rotate=True, count=1,
                       first=[4,0,153], max_abs=2**-10)
        for x in rows:
            x['details'][3]['hooks']['paged910'].update(
                t5=0, inverse=40, checked=3932160, native={'t5':3}, rejected={'t5':failure})
        save()
        out = report.report(self.root)
        self.assertTrue(out['comparisons'][name]['paged_native_fallback'])
        self.assertFalse(out['paged_native_fallback'][report.CORE_EP])
        rank = rows[0]['details'][3]['rank']
        self.assertEqual(out['paged_paths'][name][rank]['native'], {'t5':3})
        for key, value in [('layer',3), ('count',0), ('first',[5,0,0]), ('max_abs',float('inf')),
                           ('end',512), ('rotate',False), ('sparse',True)]:
            bad = deepcopy(rows[0])
            bad['details'][3]['hooks']['paged910']['rejected']['t5'][key] = value
            with self.assertRaisesRegex(ValueError,'paged attention'):
                report.measure(bad,name,'graph')
        for key, value in [('native',{'t5':2}), ('checked',4177920), ('inverse',43), ('t5',3),
                           ('rejected',{}), ('rejected',{'alien':failure})]:
            bad = deepcopy(rows[0])
            bad['details'][3]['hooks']['paged910'][key] = value
            with self.assertRaisesRegex(ValueError,'paged attention'):
                report.measure(bad,name,'graph')
        state = rows[0]['details'][3]['hooks']['paged910']
        state.update(c2=0, inverse=22, checked=2162688, sparse_checked=1966080,
                     sparse_c2=0, gathers=5, reused=15)
        state['native']['c2'] = 18
        state['rejected']['c2'] = dict(failure, sparse=True, end=1024)
        report.measure(rows[0],name,'graph')
        save()
        with self.assertRaisesRegex(ValueError,'Inconsistent paged attention'):
            report.report(self.root)
        state.update(t6=0, c1=0, inverse=0, checked=0, sparse_checked=0, sparse_c1=0, gathers=0, reused=0)
        state['native'].update(t6=2,c1=20)
        state['rejected'].update(t6=failure,c1=dict(failure,end=321))
        report.measure(rows[0],name,'graph')

    def test_core_override(self):
        self.launch('--profiles',report.CORE_DQ,'--kernel-cores','24',w2_k=320)
        result=json.loads((self.root/'summary.json').read_text())
        self.assertEqual([r['grid'] for r in result['expert_grids'][report.CORE_DQ]], [24]*8)

    def test_reuse_guards(self):
        self.launch('--profiles',report.REUSE_DQ,w2_k=320)
        req=json.loads((self.root/report.REUSE_DQ/'requests.jsonl').read_text().splitlines()[0])
        for hook,key,value in [('paged910','gathers',9),('paged910','reused',29),
                ('boundary910','piece',38),('reuse','w1_mode',2),('reuse','c2_rope',[]),
                ('reuse','bias_steps',[0,1,2,3])]:
            bad=deepcopy(req)
            bad['details'][6]['hooks'][hook][key]=value
            with self.assertRaisesRegex(ValueError,'Incomplete (reuse|paged)'):
                report.measure(bad,report.REUSE_DQ,'graph')
        with TemporaryDirectory() as d:
            files=host.context(Path(d),nz8=True,share8=True,boundary=True,paged=True,dual=True,reuse=True)
            for name in ('runner/bias910.py','runner/c2meta910.py','probes/w4a8/nz_resident.asc',
                         'probes/w4a8/nz_resident_build.sh','probes/w4a8/rollgen.py'):
                self.assertIn(name,files)

    def test_reuse_image(self):
        with self.assertRaisesRegex(ValueError,'reuse profile'):
            self.launch('--profiles',report.REUSE_DQ,reuse_label='0')

    def test_shared_add_image(self):
        with self.assertRaisesRegex(ValueError,'shared add'):
            self.launch('--profiles',report.ADD_EP,add_label='0')
        with self.assertRaisesRegex(ValueError,'dual quantization'):
            self.launch('--profiles',report.ADD_DQ,dual_label='0')
    def test_dual_image(self):
        with self.assertRaisesRegex(ValueError,'dual quantization'):
            self.launch('--profiles',report.DUAL_TP,dual_label='0')
    def test_dual_shape(self):
        with self.assertRaisesRegex(ValueError,'K=320'):
            self.launch('--profiles',report.DUAL_TP,w2_k=288)

    def test_suite_tp8_native_width(self):
        self.launch('--suite','tp8',w2_k=288)
        plan=json.loads((self.root/'plan.json').read_text())
        self.assertEqual(plan['profiles'],['native','fast-qb',report.ADD_TP])
        self.assertEqual(plan['profiles_if_k288'],plan['profiles'])
        self.assertIn(report.ADD_DQ,plan['build_profiles'])
        self.assertFalse((self.root/report.ADD_DQ).exists())
        self.assertTrue((self.root/report.ADD_TP/'done.json').exists())

    def test_suite_both_padded(self):
        self.launch('--suite','both','--diagnose','--operators',w2_k=320)
        plan=json.loads((self.root/'plan.json').read_text())
        names=['native-ep','fast-qb-ep',report.ADD_EP,'native','fast-qb',report.ADD_DQ]
        self.assertEqual(plan['profiles'],names)
        self.assertEqual(set(json.loads((self.root/'summary.json').read_text())['profiles']),set(names))

    def test_suite_ep8_no_tp8_probe(self):
        self.launch('--suite','ep8',dual_label='0')
        plan=json.loads((self.root/'plan.json').read_text())
        self.assertEqual(plan['profiles'],['native-ep','fast-qb-ep',report.ADD_EP])
        self.assertIsNone(json.loads((self.root/'summary.json').read_text())['tp8_w2_k'])

    def test_boundary_image(self):
        with self.assertRaisesRegex(ValueError,'fused profile'):
            self.launch('--profiles',report.FUSED_TP,boundary_label='0')

    def test_stream_ep(self):
        self.launch('--profiles','native-ep,fast-qb-ep,'+','.join(report.STREAM_PROFILES))
        summary = json.loads((self.root / 'summary.json').read_text())
        self.assertIsNone(summary['tp8_w2_k'])
        for key in (*report.STREAM_PROFILES, 'fast-qb-stream-ep_vs_fast-qb-ep',
                    'fast-qb-wo-stream-ep_vs_fast-qb-stream-ep'):
            self.assertTrue(summary['comparisons'][key]['greedy_match'])
        req = json.loads((self.root / 'stream-ep/requests.jsonl').read_text().splitlines()[0])
        with self.assertRaisesRegex(ValueError, 'Unexpected local EP8'):
            report.measure(req, 'native-ep', 'graph')
        for role in ('target', 'draft'):
            for field in ('validated','seen','captured','owners'):
                item=deepcopy(req)
                del item['details'][3]['hooks']['stream_ep'][role][field]
                with self.assertRaisesRegex(ValueError, 'Incomplete .* EP8'):
                    report.measure(item,'stream-ep','graph')
        rows = json.loads((self.root / 'stream-ep/inspection.json').read_text())
        rows[3]['stream_ep']['target']['owners'] = [0]
        with self.assertRaisesRegex(ValueError,'wrong owner'):
            report.check_inspection(rows,'stream-ep','a2')

    def test_stream_draft_eager(self):
        self.launch('--profiles','native-ep,stream-ep','--draft','eager')
        plan=json.loads((self.root / 'plan.json').read_text())
        self.assertEqual(plan['image'],'dsv41-8rank:a2-openeuler-stream-ep')

    def test_stream_context(self):
        with TemporaryDirectory() as tmp:
            files=host.context(Path(tmp),stream_ep=True)
            both=host.context(Path(tmp),True,True)
            self.assertEqual(len(both), len(set(both)))
            self.assertTrue(set(files) <= set(both))
            self.assertNotIn('probes/pypto910/s4.hpp',files)
            for name in ('ep8build.sh','ep8gen.py','ep8end.asc','ep8_binding.cpp','nz8worker.sh'):
                self.assertIn('probes/w4a8/'+name,files)
            self.assertIn('moe/a3_kernels.asc',files)
            self.assertIn('runner/ep8910.py',files)
        with self.assertRaisesRegex(ValueError, 'rebuild the image'):
            self.launch('--profiles','native-ep,stream-ep',stream_label='0')

    def test_nz(self):
        self.launch('--profiles', 'native,nz,fast-qb-wo,fast-qb-wo-nz', w2_k=320)
        data = json.loads((self.root / 'summary.json').read_text())
        for key in ('nz', 'fast-qb-wo-nz', 'fast-qb-wo-nz_vs_nz', 'fast-qb-wo-nz_vs_fast-qb-wo'):
            self.assertTrue(data['comparisons'][key]['greedy_match'])
        req = json.loads((self.root / 'nz/requests.jsonl').read_text().splitlines()[0])
        with self.assertRaisesRegex(ValueError, 'Unexpected NZ'):
            report.measure(req, 'native', 'graph')
        for name in ('validated', 't6', 'captured'):
            stats = req['details'][7]['hooks']['nz8']
            stats[name] = 39
            with self.assertRaisesRegex(ValueError, 'Incomplete T6 NZ'):
                report.measure(req, 'nz', 'graph')
            stats[name] = 40
        path = self.root / 'nz/inspection.json'
        inspection = json.loads(path.read_text())
        inspection[2]['nz8']['widths'] = [288]
        with self.assertRaisesRegex(ValueError, 'Incomplete NZ validation'):
            report.check_inspection(inspection, 'nz', 'a2', 320)

    def test_nz_image_missing(self):
        with self.assertRaisesRegex(ValueError, 'rebuild the image'):
            self.launch('--profiles', 'native,nz', nz_label='0')

    def test_nz_only_build(self):
        self.launch('--profiles', 'native,nz')
        self.assertEqual(json.loads((self.root / 'plan.json').read_text())['image'],
                         'dsv41-8rank:a2-openeuler-nz')

    def test_nz_draft(self):
        self.launch('--profiles', 'native,nz,nz-draft,fast-qb-wo-nz,fast-qb-wo-nz-draft', w2_k=320)
        data = json.loads((self.root / 'summary.json').read_text())
        for key in ('nz-draft', 'nz-draft_vs_nz', 'fast-qb-wo-nz-draft_vs_fast-qb-wo-nz',
                    'fast-qb-wo-nz-draft_vs_nz-draft'):
            self.assertTrue(data['comparisons'][key]['greedy_match'])
        sample = json.loads((self.root / 'nz-draft/requests.jsonl').read_text().splitlines()[0])
        with self.assertRaisesRegex(ValueError, 'Unexpected draft NZ'):
            report.measure(sample, 'nz', 'graph')
        for name in ('t5', 'validated', 'captured', 'widths'):
            row = deepcopy(sample)
            del row['details'][3]['hooks']['nz5'][name]
            with self.assertRaisesRegex(ValueError, 'Incomplete T5 NZ'):
                report.measure(row, 'nz-draft', 'graph')
        path = self.root / 'nz-draft/inspection.json'
        data = json.loads(path.read_text())
        del data[3]['nz5']
        with self.assertRaisesRegex(ValueError, 'Incomplete draft NZ'):
            report.check_inspection(data, 'nz-draft', 'a2', 320)

    def test_nz_draft_eager(self):
        self.launch('--profiles', 'native,nz-draft', '--draft', 'eager')
        data = json.loads((self.root / 'summary.json').read_text())
        self.assertTrue(data['comparisons']['nz-draft']['greedy_match'])

    def test_nz_draft_image_missing(self):
        with self.assertRaisesRegex(ValueError, 'rebuild the image'):
            self.launch('--profiles', 'native,nz-draft', draft_label='0')

    def test_eager_baseline(self):
        self.launch('--native-only', '--draft', 'eager')
        done = json.loads((self.root / 'native/done.json').read_text())
        self.assertEqual(done['patches'], '')
        self.assertTrue(done['options']['speculative_config']['enforce_eager'])
        self.assertFalse((self.root / 'fast').exists())
        with redirect_stdout(io.StringIO()):
            report.report(self.root, ['native'])
        self.assertTrue((self.root / 'summary-native.json').exists())
        with self.assertRaises(ValueError):
            report.report(self.root, ['fast'])

    def test_reject_bad_evidence(self):
        self.launch()
        first = json.loads((self.root / 'fast/requests.jsonl').read_text().splitlines()[0])
        failures = [
            lambda x: x['details'].pop(),
            lambda x: x['details'][2]['rows'][9].pop('draft_graph'),
            lambda x: x['details'][2]['rows'][8].update(t=1),
            lambda x: x['details'][2]['hooks'].update(mhc=[]),
            lambda x: x['counters'].pop(report.DRAFTS),
        ]
        for corrupt in failures:
            x = deepcopy(first)
            corrupt(x)
            with self.assertRaises(ValueError):
                report.measure(x, 'fast', 'graph')
        p = self.root / 'fast/done.json'
        done = json.loads(p.read_text())
        done['options']['speculative_config']['rejection_sample_method'] = 'synthetic'
        report.save(p, done)
        with self.assertRaisesRegex(ValueError, 'differs from real'), redirect_stdout(io.StringIO()):
            report.report(self.root)


if __name__ == '__main__':
    unittest.main()
