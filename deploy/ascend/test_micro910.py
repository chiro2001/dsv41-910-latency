"""CPU orchestration checks. No device, container daemon or checkpoint required."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import subprocess
from threading import Barrier, Lock
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build910
import feedback
import host
import micro910

HERE=Path(__file__).resolve().parents[2]
DATA=HERE/'probes/engine8/tail'


def experts(suite='ep',depth=4,samples=16,owner='busy'):
    c=dict(suite=suite,soc='a2',revision='a'*40,physical=[20,40],effective=[20,40],grid=20,
           request='auto',layers=depth,samples=samples,owner=owner if suite=='ep' else 'all',length=128)
    rows=[]
    for t,layers in ((6,depth),(5,3)):
        coverage=dict(validated=layers,captured=layers)
        if suite=='ep':
            coverage.update(seen=layers,owners=[1 if owner=='busy' else int(owner)])
        else:
            coverage.update(widths=[320],**{f't{t}':layers})
        rows.append(dict(tokens=t,layers=layers,samples=samples,grid=20,seed=5492 if t==6 else 4186,
                         checked_per_path=t*5120*layers*samples,peak_bytes=1024,coverage=coverage,
                         us={k:[v]*samples for k,v in
                             dict(cann=200.,routed=110.,cann_shared=240.,serial=138.,overlap=120.).items()}))
    return dict(schema=micro910.SCHEMA,config=c,elapsed_s=dict(build=1.,test=2.),rows=rows)


class MicroTests(unittest.TestCase):
    def test_standalone(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'results'
            args=['host','micro','--devices','5','--soc','a2','--offline','--runtime','ascend',
                  '--micro-suite','ep','--micro-samples','16','--output',str(dest)]
            def fake(cmd,**kw):
                self.assertIn('ASCEND_VISIBLE_DEVICES=5',cmd)
                self.assertIn('--network=none',cmd)
                self.assertIn('--pull=never',cmd)
                self.assertIn(host.choose_base('a2',None,host.VERSION),cmd)
                self.assertNotIn('/weights',' '.join(cmd))
                self.assertNotIn('not-mounted',' '.join(cmd))
                self.assertIn('inside.sh micro --suite ep',cmd[-1])
                self.assertIn('--jobs 6',cmd[-1])
                self.assertIn('--layers 4 --length 128 --samples 16',cmd[-1])
                context=Path(next(x.split(':')[0] for x in cmd if x.endswith(':/source:ro')))
                self.assertTrue((context/'probes/w4a8/micro_experts.py').is_file())
                self.assertTrue((context/'probes/w4a8/routes.npz').is_file())
                self.assertFalse((context/'probes/w4a8/check_nzworker.py').exists())
                raw=experts()
                raw['summary']=micro910.summarize(raw)
                (dest/'micro.json').write_text(json.dumps(raw))
            with patch.object(sys,'argv',args),patch.object(host,'revision',return_value='a'*40), \
                 patch.dict(host.os.environ,{'MODEL_DIR':'/not-mounted','BASE_IMAGE':''}), \
                 patch.object(host.subprocess,'run',side_effect=fake) as run,redirect_stdout(io.StringIO()):
                host.main()
                self.assertEqual(run.call_count,1)
            packet=feedback.micro(dest/'micro.json')
            self.assertEqual(packet['kind'],'micro')
            with redirect_stdout(io.StringIO()):
                result=feedback.write(packet,Path(tmp)/'packet',11,'observe')
            self.assertIn('-micro-ep-',result.name)
            self.assertNotIn('rows',packet['micro'])
            data=json.loads((dest/'micro.json').read_text())
            data['summary']['results']['t5']['metrics']['routed']['mean_us']=99.
            (dest/'micro.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'disagrees'):
                feedback.micro(dest/'micro.json')

    def test_promotion(self):
        for enabled in (False,True):
            with TemporaryDirectory() as tmp:
                dest=Path(tmp)/'results'
                args=['host','micro','--devices','1','--soc','a2','--offline','--runtime','ascend',
                      '--micro-suite','tp','--micro-promote','overlap','--output',str(dest)]
                def fake(cmd,**kw):
                    self.assertIn('--promote overlap',cmd[-1])
                    self.assertIn('--samples 64',cmd[-1])
                    rows=experts('tp',4,64)
                    c=rows['config']
                    c['packing_check']=True
                    for row in rows['rows']:
                        row['packing_checked_bytes']=micro910.moe_bytes(row['tokens'])
                    if not enabled:
                        rows['rows'][0]['us']['overlap']=[141.]*64
                    out=micro910.store(dest/'micro.json',c,rows['rows'],1.,2.)
                    self.assertEqual(micro910.qualify(out,'overlap'),enabled)
                    self.assertTrue(micro910.qualify(out,'routed'))
                    self.assertTrue(micro910.qualify(out,'serial'))
                    if enabled:
                        more=experts('tp',40,64)['rows'][0]
                        more['packing_checked_bytes']=rows['rows'][0]['packing_checked_bytes']
                        micro910.store(dest/'micro40.json',dict(c,layers=40,reused_draft=True),
                                       [more,rows['rows'][1]],0.,3.)
                with patch.object(sys,'argv',args),patch.object(host,'revision',return_value='a'*40), \
                     patch.object(host.subprocess,'run',side_effect=fake) as run,redirect_stdout(io.StringIO()):
                    host.main()
                    self.assertEqual(run.call_count,1)
                self.assertEqual((dest/'micro40.json').exists(),enabled)
                raw=json.loads((dest/'micro.json').read_text())
                raw['rows'][0]['packing_checked_bytes']-=1
                with self.assertRaisesRegex(ValueError,'packing check'):
                    micro910.summarize(raw)

    def test_route_input(self):
        from route_data import SPECS
        with TemporaryDirectory() as folder:
            p=Path(folder)/'sample.json'
            sample={'steps':20}
            for tag,(layers,t,k,_) in SPECS.items():
                sample[tag]=[[list(range(t*k)) for _ in range(layers)] for _ in range(20)]
            sample['comment']='skip'
            data=dict(schema=feedback.SCHEMA,kind='routes',world=8,profile='native-ep',
                      samples={'128':sample},settings={'record_routes':True})
            p.write_text(json.dumps(data))
            selected=micro910.select_routes(p,128,16)
            self.assertEqual(set(selected),{'target','draft'})
            self.assertEqual(len(selected['target']),16)
            self.assertEqual(len(selected['target'][0]),40)
            for n,count in [(128,64),(2048,16)]:
                with self.assertRaises(ValueError):
                    micro910.select_routes(p,n,count)
            data['world']=2
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                micro910.select_routes(p,128,16)
            data['world']=8
            sample['target'][0][0][0]=384
            p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Invalid route ID'):
                micro910.select_routes(p,128,16)

    def test_calls(self):
        raw=experts()
        raw['config'].update(all_layers=True,route_source='builtin')
        with self.assertRaisesRegex(ValueError,'replay length'):
            micro910.summarize(raw)
        raw['rows'][0]['calls']=40
        raw['rows'][0]['checked_per_path']*=10
        result=micro910.summarize(raw)['results']
        self.assertEqual(result['t6']['layers'],4)
        self.assertEqual(result['t6']['calls'],40)
        self.assertEqual(result['t5']['calls'],3)
        raw['config']['route_source']='/ignore/me'
        with self.assertRaisesRegex(ValueError,'route source'):
            micro910.summarize(raw)

    def test_build_order(self):
        for layout in ('tp','ep'):
            for grid in (20,24):
                for workers in (1,2,6):
                    tasks=build910.graph(micro=layout,grid=grid)
                    names={j.command:k for k,j in tasks.items()}
                    counts=[]
                    finished=set()
                    def fake(cmd,**kw):
                        self.assertEqual(cmd[0],'bash')
                        self.assertTrue(kw['check'])
                        env=kw['env']
                        self.assertEqual(env['TORCH_DEVICE_BACKEND_AUTOLOAD'],'0')
                        self.assertTrue(Path(env['DSV41_HOST_OBJECTS']).is_dir())
                        tag=names[tuple(cmd[1:])]
                        self.assertTrue(finished.issuperset(tasks[tag].needs))
                        finished.add(tag)
                        counts.append(tag)
                    with patch.object(build910.subprocess,'run',side_effect=fake),redirect_stdout(io.StringIO()):
                        micro910.compile_ops(layout,grid,workers)
                    self.assertCountEqual(counts,tasks.keys())
                    if layout=='tp':
                        self.assertEqual(tasks['nz8'].needs,('generate',))
                        self.assertEqual(tasks['nz5'].needs,('generate',))
                        side='core20' if grid==20 else 'side6'
                        self.assertEqual(set(tasks['link-'+side].needs),{'nz8','core20','host-'+side})
                        self.assertEqual(set(tasks['link-draft'].needs),{'nz5','host-draft'})
                    else:
                        side='ep20' if grid==20 else 'ep8'
                        self.assertEqual(set(tasks['link-'+side].needs),{'ep'+str(grid),'host-'+side})

    def test_build_options(self):
        for opt in ['--build-jobs','--micro-jobs']:
            with patch.object(sys,'argv',['host','micro','--soc','a2',opt,'4']), \
                 patch.object(host,'standalone') as fn:
                host.main()
                self.assertEqual(fn.call_args.args[0].micro_jobs,4)
        raw=experts()
        raw['config']['build_jobs']=6
        self.assertEqual(micro910.summarize(raw)['config']['build_jobs'],6)
        for value in (0,False,17,'six'):
            raw['config']['build_jobs']=value
            with self.assertRaisesRegex(ValueError,'concurrency'):
                micro910.summarize(raw)

    def test_parallel_cap_and_failure(self):
        lock=Lock()
        barrier=Barrier(2,timeout=5)
        active=peak=0
        def fake(cmd,**kw):
            nonlocal active,peak
            with lock:
                active+=1
                peak=max(peak,active)
            barrier.wait()
            with lock:
                active-=1
        with patch.object(build910.subprocess,'run',side_effect=fake),redirect_stdout(io.StringIO()):
            build910.execute({k:build910.Job((k,)) for k in 'abcd'},2)
        self.assertEqual(peak,2)
        jobs={'bad':build910.Job(('fail',)),'later':build910.Job(('skip',),('bad',))}
        with patch.object(build910.subprocess,'run',side_effect=subprocess.CalledProcessError(2,'fail')) as r, \
                redirect_stdout(io.StringIO()),self.assertRaises(subprocess.CalledProcessError):
            build910.execute(jobs,6)
        self.assertEqual(r.call_count,1)
        with self.assertRaisesRegex(ValueError,'Unresolved'):
            build910.execute({'later':jobs['later']},6)

    def test_image_graph(self):
        with TemporaryDirectory() as tmp:
            args=dict(nz8=True,stream_ep=True,share8=True,boundary=True,paged=True,dual=True,reuse=True,core=True)
            files=host.context(Path(tmp),**args)
            self.assertIn('deploy/ascend/build910.py',files)
            tasks=build910.graph(kernels=True,nz5=True,**args)
            self.assertEqual(tasks['boundary'].needs,('exact',))
            self.assertEqual(tasks['boundary'].command[1:],('1','1'))
            self.assertEqual({k[5:] for k in tasks if k.startswith('link-')},
                             {'main','draft','side6','resident','core20','ep8','ep20'})
            for task in tasks.values():
                self.assertIn(task.command[0],files)
                self.assertTrue(set(task.needs)<=set(tasks))
        self.assertEqual(build910.graph(),{})
        self.assertEqual(build910.graph(micro='tail'),{})

    def test_reject_options(self):
        for opts in [('micro','--build-jobs','0'),('build','--build-jobs','17'),
                     ('micro','--micro-jobs','1','--build-jobs','1'),('run','--build-jobs','3'),
                     ('all','--micro-jobs','3'),('micro','--profiles','native'),('micro','--diagnose'),('micro','--micro-layers','40'),
                     ('all','--micro-suite','ep'),('micro','--micro-suite','tp','--micro-layers','40','--micro-promote','overlap'),('micro','--micro-suite','tp','--micro-owner','0')]:
            with patch.object(sys,'argv',['host',*opts]),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                host.main()

    def test_results(self):
        for group in ('tp','ep'):
            raw=experts(group,40,64,'5')
            out=micro910.summarize(raw)['results']
            for key in ('t5','t6'):
                self.assertTrue(out[key]['comparisons']['overlap_vs_serial']['promising'])
            raw['rows'][1]['coverage']['captured']=0
            with self.assertRaisesRegex(ValueError,'coverage'):
                micro910.summarize(raw)
        raw=experts()
        raw['rows'][0]['us']['overlap'][-1]=float('nan')
        with self.assertRaisesRegex(ValueError,'duration'):
            micro910.summarize(raw)
        raw=experts()
        raw['rows'][0]['us']['overlap'][-2:]=[159.,159.]
        self.assertFalse(micro910.summarize(raw)['results']['t6']['comparisons']['overlap_vs_serial']['promising'])
        raw=experts()
        raw['rows'].pop()
        with self.assertRaisesRegex(ValueError,'target or draft'):
            micro910.summarize(raw)

    def test_archived_promotion(self):
        for key,criterion in [('tp','overlap'),('ep','serial')]:
            first,second=[micro910.read(DATA.parent/'micro'/f'{key}_{suffix}24.json')
                          for suffix in ('screen','full')]
            self.assertTrue(micro910.qualify(first,criterion))
            self.assertEqual(second['config'],dict(first['config'],layers=40,reused_draft=True))
            self.assertEqual(first['results']['t5'],second['results']['t5'])
            for run in (first,second):
                t6=run['results']['t6']
                self.assertEqual(t6['calls'],40)
                self.assertEqual(t6['packing_checked_bytes'],849346560)
                self.assertEqual(t6['comparisons']['overlap_vs_serial']['promising'],key=='tp')

    def test_share_pair(self):
        files=DATA.parent/'micro'
        for grid,name in ((20,'sharepair20.json'),(24,'sharepair.json')):
            raw=json.loads((files/name).read_text())
            result=micro910.summarize(raw)['results']['t6_shared_pair']
            self.assertEqual(raw['config']['grid'],grid)
            self.assertEqual(result['checked_per_path'],45964800)
            self.assertEqual(set(result['metrics']),{'cann','current','up','down','both'})
            self.assertEqual(result['comparisons']['both_vs_current']['samples'],32)
            for field,value in (('checked',45964799),('grid',44-grid),('down',0)):
                with self.subTest(grid=grid,field=field),patch.dict(raw['rows'][-1],{field:value}), \
                        self.assertRaisesRegex(ValueError,'shared projection'):
                    micro910.summarize(raw)
            with self.assertRaisesRegex(ValueError,'samples'):
                for row in raw['rows']:
                    row['us']*=2
                micro910.summarize(raw)
        jobs=build910.graph(micro='sharepair',grid=24)
        self.assertEqual(set(jobs['pair-link'].needs),{'pair-up','pair-down','pair-binding'})
        self.assertEqual(set(jobs),{'shared','pair-up','pair-down','pair-binding','pair-link'})

    def test_share_pair_container(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'results'
            args=['host','micro','--devices','5','--soc','a3','--offline','--runtime','ascend',
                  '--micro-suite','sharepair','--build-jobs','4','--output',str(dest)]
            archive=DATA.parent/'micro'/'sharepair.json'
            def fake(cmd,**kw):
                self.assertIn('ASCEND_VISIBLE_DEVICES=5',cmd)
                self.assertIn('--network=none',cmd)
                self.assertIn('--pull=never',cmd)
                self.assertIn(host.choose_base('a3',None,host.VERSION),cmd)
                self.assertNotIn('/weights',' '.join(cmd))
                self.assertNotIn('not-mounted',' '.join(cmd))
                self.assertIn('inside.sh micro --suite sharepair',cmd[-1])
                self.assertIn('--jobs 4',cmd[-1])
                context=Path(next(x.split(':')[0] for x in cmd if x.endswith(':/source:ro')))
                for name in ('pair.py','up.asc','down.asc','binding.cpp','pair_build.sh'):
                    self.assertTrue((context/'probes/engine8/shared_down'/name).is_file())
                self.assertFalse((context/'probes/w4a8/routes.npz').exists())
                (dest/'micro.json').write_bytes(archive.read_bytes())
            rev=json.loads(archive.read_text())['config']['revision']
            with patch.object(sys,'argv',args),patch.object(host,'revision',return_value=rev), \
                 patch.dict(host.os.environ,{'MODEL_DIR':'/not-mounted','BASE_IMAGE':''}), \
                 patch.object(host.subprocess,'run',side_effect=fake) as run,redirect_stdout(io.StringIO()):
                host.main()
                self.assertEqual(run.call_count,1)
                packet=feedback.micro(dest/'micro.json')
                result=feedback.write(packet,Path(tmp)/'packet',11,'observe')
            self.assertIn('-micro-sharepair-',result.name)
            self.assertNotIn('rows',packet['micro'])

    def test_ep_pair(self):
        for grid,name in ((20,'eppair20'),(24,'eppair')):
            path=DATA.parent/'micro'/(name+'.json')
            trial=json.loads(path.read_bytes())
            info=micro910.read(path)['results']['t6']
            self.assertEqual(info['checked_per_path'],39321600)
            self.assertEqual(info['joins_per_capture'],40)
            self.assertEqual(info['side_modes']['overlap'],[1,1])
            self.assertEqual(info['side_modes']['both'],[12,4] if grid==20 else [7,10])
            self.assertEqual(info['comparisons']['both_vs_overlap']['samples'],32)
            row,=trial['rows']
            for d,k,val in [(row['joins'],'overlap',39),(row['side_modes'],'overlap',[15,7]),
                            (row['us'],'both',[]),(row,'calls',4),(row,'checked_per_path',10),
                            (row,'packing_checked_bytes',None),(trial['config'],'route_source',None)]:
                with self.subTest(grid=grid,field=k),patch.dict(d,{k:val}),self.assertRaises(ValueError):
                    micro910.summarize(trial)
            self.assertIn('pair-link',build910.graph(micro='eppair',grid=grid))

    def test_ep_pair_container(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'result'
            archive=DATA.parent/'micro'/'eppair20.json'
            args=['host','micro','--soc','a3','--devices','5','--runtime','ascend','--offline',
                  '--micro-suite','eppair','--build-jobs','4','--micro-owner','busy',
                  '--kernel-cores','20','--output',str(dest)]
            def fake(cmd,**kw):
                self.assertIn('--network=none',cmd)
                self.assertNotIn('/weights',' '.join(cmd))
                self.assertIn('inside.sh micro --suite eppair',cmd[-1])
                self.assertIn('--grid 20 --owner busy --layers 4',cmd[-1])
                source=Path(next(x.split(':')[0] for x in cmd if x.endswith(':/source:ro')))
                for f in ('runner/share8.py','runner/ep8910.py','probes/w4a8/micro_experts.py',
                          'probes/engine8/shared_down/up.asc','probes/w4a8/routes.npz'):
                    self.assertTrue((source/f).is_file())
                (dest/'micro.json').write_bytes(archive.read_bytes())
            with patch.object(sys,'argv',args),patch.object(host,'revision',return_value='3da9d06-dirty'), \
                    patch.object(host.subprocess,'run',side_effect=fake),redirect_stdout(io.StringIO()):
                host.main()
                packet=feedback.micro(dest/'micro.json')
                result=feedback.write(packet,Path(tmp)/'packet',11,'observe')
                self.assertIn('-micro-eppair-l4-',result.name)
            with patch.object(sys,'argv',args+['--micro-promote','overlap']), \
                    redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                host.main()

    def test_device_runs(self):
        for key in micro910.SUITES:
            packet=feedback.micro(DATA.parent/'micro'/(key+'.json'))
            self.assertEqual(packet['soc'],'a3')
            self.assertEqual(packet['micro']['config']['suite'],key)
            self.assertNotIn('rows',packet['micro'])

    def test_archives(self):
        tail=list(map(json.loads,(DATA/'micro.jsonl').read_text().splitlines()))
        out=micro910.tail(tail)
        self.assertEqual(len(out),6)
        tail[2]['checked_head']-=1
        with self.assertRaisesRegex(ValueError,'equality'):
            micro910.tail(tail)
        share=list(map(json.loads,(DATA.parent/'tp_overlap/shared.jsonl').read_text().splitlines()))
        self.assertEqual(set(micro910.shared(share)),{'t6_shared'})

    def test_context(self):
        for suite in micro910.SUITES:
            with TemporaryDirectory() as tmp:
                files=host.context(Path(tmp),micro=suite,share8=suite!='tail',
                                   stream_ep=suite in micro910.EP_SUITES,nz8=suite=='tp')
                self.assertIn('deploy/ascend/micro910.py',files)
                self.assertFalse(any(f.endswith(('.safetensors','.so','.log')) for f in files))
                for grid in (20,24):
                    for job in build910.graph(micro=suite,grid=grid).values():
                        self.assertIn(job.command[0],files)
                if suite=='tp':
                    self.assertIn('probes/w4a8/nz_resident.asc',files)
                if suite not in micro910.ROUTED:
                    self.assertNotIn('probes/w4a8/routes.npz',files)


if __name__=='__main__':
    unittest.main()
