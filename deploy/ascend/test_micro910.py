"""CPU orchestration checks. No device, container daemon or checkpoint required."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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

    def test_reject_options(self):
        for opts in [('micro','--profiles','native'),('micro','--diagnose'),('micro','--micro-layers','40'),
                     ('all','--micro-suite','ep'),('micro','--micro-suite','tp','--micro-owner','0')]:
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
                                   stream_ep=suite=='ep',nz8=suite=='tp')
                self.assertIn('deploy/ascend/micro910.py',files)
                self.assertFalse(any(f.endswith(('.safetensors','.so','.log')) for f in files))
                for grid in (20,24):
                    for f,*_ in micro910.build_jobs(suite,grid):
                        self.assertIn(f,files)
                if suite=='tp':
                    self.assertIn('probes/w4a8/nz_resident.asc',files)
                if suite not in ('tp','ep'):
                    self.assertNotIn('probes/w4a8/routes.npz',files)


if __name__=='__main__':
    unittest.main()
