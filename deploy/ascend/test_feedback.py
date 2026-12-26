"""Exercise the local export with real report code and a synthetic benchmark."""
import io
import json
from copy import deepcopy
from contextlib import redirect_stdout
import unittest

import comm910
import feedback
import test_bench8
import route_data


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        fixture=test_bench8.FlowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.launch('--profiles','native-ep,fast-qb-ep','--diagnose','--operators')
        self.root=fixture.root
        plan=self.root/'plan.json'
        data=json.loads(plan.read_text())
        data.update(image_revision='a'*40+'-dirty',base_image='internal/path:secret',model='/hidden/area')
        plan.write_text(json.dumps(data))

    def test_safe_numeric_packet(self):
        old=self.root/'audit.json'
        old.write_text('preserve')
        pkt=feedback.benchmark(self.root)
        self.assertEqual(old.read_text(),'preserve')
        self.assertEqual(pkt['failed_comparisons'],[])
        self.assertTrue(pkt['comparisons']['fast-qb-ep']['greedy_replay_match'])
        self.assertEqual(pkt['lowest_observed_step']['128'],'fast-qb-ep')
        with redirect_stdout(io.StringIO()):
            p=feedback.write(pkt,self.root/'out',8,'observe')
        self.assertEqual(p.stat().st_mode & 0o777,0o600)
        s=p.read_text()
        for key in ('/hidden','internal','sensitive','sha256','prompt_token','/weights','image_id','password'):
            self.assertNotIn(key,s)
        self.assertIn('operator_table',s)
        partial=feedback.benchmark(self.root,['native-ep'])
        self.assertEqual(set(partial['profiles']),{'native-ep'})
        self.assertFalse((self.root/'audit-native-ep.json').exists())

    def test_accuracy(self):
        pkt=feedback.benchmark(self.root)
        for invalid in ('a=4/7','native-ep=201/200','native-ep=1/0','native-ep=0/0','native-ep=test'):
            with self.assertRaises(ValueError):
                feedback.accuracy(pkt,[invalid])
        with self.assertRaises(ValueError):
            feedback.accuracy(pkt,['native-ep=1/2']*2)
        with self.assertRaises(ValueError):
            feedback.accuracy({'kind':'comm'},['native-ep=1/2'])
        feedback.accuracy(pkt,['native-ep=199/200','fast-qb-ep=197/200'])
        self.assertEqual(pkt['reported_gsm8k']['native-ep'],{'correct':199,'total':200})

    def test_rejected_pair(self):
        f=self.root/'fast-qb-ep/canary.json'
        row=json.loads(f.read_text())
        row['output_sha256']='sensitive-canary-digest'
        f.write_text(json.dumps(row))
        pkt=feedback.benchmark(self.root)
        self.assertIn('fast-qb-ep',pkt['failed_comparisons'])
        self.assertNotIn('sensitive-canary',json.dumps(pkt))
        self.assertFalse(pkt['comparisons']['fast-qb-ep']['greedy_match'])
        self.assertNotIn('128',pkt['comparisons']['fast-qb-ep'])
        brief=feedback.brief(pkt)
        self.assertEqual(brief['failed_comparisons'],pkt['failed_comparisons'])
        self.assertEqual(brief['comparisons'],pkt['comparisons'])

    def test_layout_observations(self):
        for width,tp in [(320,'fast-qb-wo-tail-dq'),(288,'fast-qb-wo-add')]:
            with self.subTest(width=width):
                f=test_bench8.FlowTests()
                f.setUp()
                self.addCleanup(f.doCleanups)
                f.launch('--suite','layout','--build-jobs','8','--lengths','128,2048','--tokens','512',
                         '--repeat','3','--diagnose','--rank-trace','--record-routes',w2_k=width)
                path=f.root/'plan.json'
                plan=json.loads(path.read_text())
                ep='fast-qb-wo-tail-ep'
                self.assertEqual(plan['profiles'],[tp,ep])
                self.assertEqual(plan['build_profiles'],['fast-qb-wo-tail-dq',ep])
                self.assertEqual(plan['profiles_if_k288'],['fast-qb-wo-add',ep])
                self.assertEqual((plan['hccl_mode'],plan['sum_method']),('inherit','native'))
                self.assertEqual({p.parent.name for p in f.root.glob('*/done.json')},{'check',tp,ep})
                plan['image_revision']='b'*40
                path.write_text(json.dumps(plan))
                full=feedback.benchmark(f.root)
                self.assertEqual(full['tp8_w2_k'],width)
                self.assertEqual(full['comparisons'],{k:{'greedy_match':None} for k in (tp,ep)})
                for name in (tp,ep):
                    partial=feedback.benchmark(f.root,[name])
                    small=feedback.brief(partial)
                    self.assertEqual(list(small['profiles']),[name])
                    group=small['profiles'][name]
                    self.assertEqual(group['loaded_s'],1)
                    self.assertEqual(len(group.get('grid',[])),int(name!='fast-qb-wo-add'))
                    for n in ('128','2048'):
                        self.assertTrue(all(group['route_load'][n]['agreement'].values()))
                        self.assertIn('target_graph_ms',group['diagnostics']['event_mean_ms'][n])
                        trace=group['rank_trace'][n]
                        self.assertEqual((trace['world'],trace['cycles']),(8,6))
                        self.assertEqual(sum(trace['sections']['target_ffn']['longest_gap_counts']),40*6)
                        for key,value in group['metrics'][n].items():
                            self.assertEqual(value,full['profiles'][name]['metrics'][n][key])
                    with redirect_stdout(io.StringIO()):
                        result=feedback.write(small,f.root/'packets',1,'observe')
                    self.assertLess(result.stat().st_size,4096)
                    self.assertEqual(result.read_bytes().count(b'\n'),1)
                    for key in ('operator_table','intervals','requests','image_id','sha256','sensitive','/weights'):
                        self.assertNotIn(key,result.read_text())
                    self.assertIn('intervals',partial['profiles'][name]['rank_trace']['128'])

    def test_load_duration(self):
        path=self.root/'native-ep/done.json'
        data=json.loads(path.read_text())
        for value in (True,0,-5,'123',float('inf')):
            data['loaded_s']=value
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'load duration'):
                feedback.benchmark(self.root)
        del data['loaded_s']
        path.write_text(json.dumps(data))
        self.assertNotIn('loaded_s',feedback.brief(feedback.benchmark(self.root))['profiles']['native-ep'])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            feedback.benchmark(self.root,['../../invalid'])
        with self.assertRaises(ValueError):
            feedback.numbers({'x':'not a metric'})
        with self.assertRaises(ValueError):
            feedback.numbers({'bad /name':64})
        f=self.root/'plan.json'
        plan=json.loads(f.read_text())
        plan['image_revision']='private:tag'
        f.write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            feedback.benchmark(self.root)

    def test_rank_and_route_feedback(self):
        fixture=test_bench8.FlowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.launch('--profiles','native-ep,fast-qb-ep','--diagnose','--rank-trace','--record-routes')
        p=fixture.root/'plan.json'
        plan=json.loads(p.read_text())
        plan.update(image_revision='b'*40,model='/hidden/area')
        p.write_text(json.dumps(plan))
        packet=feedback.benchmark(fixture.root)
        for group in packet['profiles'].values():
            trace=group['rank_trace']['128']
            self.assertEqual(len(trace['intervals']),88)
            self.assertEqual(trace['world'],8)
            self.assertTrue(all(group['route_load']['128']['agreement'].values()))
        self.assertNotIn('samples',packet)
        route=feedback.route_packet(fixture.root,'fast-qb-ep')
        self.assertEqual(route['world'],8)
        self.assertEqual(len(route['samples']['256']['target'][0]),40)
        self.assertEqual(len(route['samples']['128']['draft'][0][2]),15)
        for key in ('/hidden','sensitive','sha256','prompt_token','/weights','image_id'):
            self.assertNotIn(key,json.dumps([packet,route]))
        with redirect_stdout(io.StringIO()):
            dest=feedback.write(route,fixture.root/'out',10,'observe')
        self.assertIn('-r10-routes-',dest.name)
        p=fixture.root/'fast-qb-ep'/'routes.json'
        data=json.loads(p.read_text())
        data['samples']['128']['agreement']['draft']=False
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'differ across ranks'):
            feedback.route_packet(fixture.root,'fast-qb-ep')
        packet=feedback.benchmark(fixture.root)
        self.assertFalse(packet['profiles']['fast-qb-ep']['route_load']['128']['agreement']['draft'])
        data['samples']['128']['target'][0][0][0]=1000
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'Invalid route ID'):
            feedback.benchmark(fixture.root)

    def test_route_aliases(self):
        row=[51,53,2,94,11,20]*6
        raw=[[row for _ in range(40)] for _ in range(10)]
        ids=route_data.aliases(raw,'target')
        self.assertEqual(ids[0][0],[48,49,0,50,1,2]*6)
        self.assertEqual(route_data.aliases(ids,'target'),ids)
        row[0]=row[1]
        with self.assertRaisesRegex(ValueError,'Repeated expert'):
            route_data.aliases(raw,'target')

    def test_precision_passes(self):
        results=[]
        for mode in comm910.PRECISION+comm910.PRECISION[::-1]:
            ranks=[dict(rank=i,env=dict(HCCL_OP_EXPANSION_MODE='AIV',HCCL_DETERMINISTIC=None),
                        device='private',ms=[1.0]*64,compute_ms=[8.]*64,combined_ms=[10.]*64,
                        fp_hashes=['redacted']*6,fp_max_abs=.02,exact_elements=comm910.ELEMENTS*15,
                        method=comm910.METHOD.get(mode,'bf16'),spaced_fp_hashes=['redacted']*6,
                        spaced_fp_max_abs=.02,fp_ref_mismatches=0,spaced_fp_ref_mismatches=0)
                   for i in range(8)]
            if mode=='aiv' and results:
                ranks[3]['spaced_fp_hashes'][2]='different'
            if mode=='aiv-fp32' and len(results)>3:
                for r in ranks:
                    r.update(fp_hashes=['changed']*6,spaced_fp_hashes=['changed']*6)
            results.append(comm910.summarize(ranks,8,64,mode))
        file=self.root/'comm.json'
        file.write_text(json.dumps(results))
        packet=feedback.communication(file)
        self.assertEqual([r['consistent_across_passes'] for r in packet],[False,False,True,True,False,False])
        self.assertTrue(packet[-1]['fp_ranks_equal'])
        self.assertFalse(packet[-1]['spaced_fp_ranks_equal'])
        self.assertFalse(packet[-1]['spaced_fp_replay_stable'])
        self.assertEqual(packet[1]['fp_ref_mismatches'],0)
        with redirect_stdout(io.StringIO()):
            compact=feedback.write(dict(kind='comm',soc='a2',passes=packet),self.root/'packet',12,'observe')
        self.assertEqual(compact.read_bytes().count(b'\n'),1)
        self.assertEqual(json.loads(compact.read_text())['passes'],packet)
        self.assertLess(compact.stat().st_size,4096)
        self.assertNotIn('redacted',json.dumps(packet))
        self.assertNotIn('private',json.dumps(packet))
        for bad in (results[:-1],results[1:]+results[:1],results[:3]+results[:3]):
            file.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):feedback.communication(file)
        for k,v in [('method','fp32'),('spaced_fp_hashes',[]),('fp_ref_mismatches',-1)]:
            altered=deepcopy(results)
            altered[2]['ranks'][0][k]=v
            file.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):feedback.communication(file)

    def test_collective(self):
        result=[]
        for mode in ('inherit','aiv'):
            rows=[dict(rank=i,env=comm910.settings(comm910.configured(mode)),device='internal',
                      ms=[1.0]*64,compute_ms=[8.]*64,combined_ms=[10.]*64,fp_hashes=['private']*6,
                      fp_max_abs=.01,exact_elements=comm910.ELEMENTS*15) for i in range(8)]
            result.append(comm910.summarize(rows,8,64,mode))
        file=self.root/'comm.json'
        file.write_text(json.dumps(result))
        out=feedback.communication(file)
        self.assertNotIn('internal',json.dumps(out))
        self.assertNotIn('private',json.dumps(out))
        self.assertEqual(out[1]['reduces'],88)
        result[0]['mean_ms']+=1
        file.write_text(json.dumps(result))
        with self.assertRaises(ValueError):
            feedback.communication(file)


if __name__=='__main__':
    unittest.main()
