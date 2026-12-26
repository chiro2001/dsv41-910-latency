"""Exercise the local export with real report code and a synthetic benchmark."""
import io
import json
from contextlib import redirect_stdout
import unittest

import comm910
import feedback
import test_bench8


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
