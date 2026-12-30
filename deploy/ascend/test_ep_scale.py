import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import host


def module(name):
    path=host.ROOT/'probes/engine8/ep_scale'/(name+'.py')
    spec=importlib.util.spec_from_file_location('ep_scale_'+name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class ScaleTest(unittest.TestCase):
    def test_count_and_ownership(self):
        from collections import Counter
        assign=module('replay').assign
        for e in (16,48):
            row=[0,e+1,0,e*3+3,2,e+1,e*7,e*2,e*2]
            for n in (1,2,4,8):
                vals=[]
                for rank in range(n):
                    self.assertEqual(assign(row,e,2,n,rank,'fixed'),(row,0))
                    self.assertEqual(assign(row,e,2,n,rank,'owners'),(row,rank*e))
                    ids,first=assign(row,e,2,n,rank,'even')
                    self.assertEqual(first,e*rank)
                    self.assertEqual([x for x in ids if x>=n*e],[x for x in row if x>=n*e])
                    vals.append(Counter(x for x in ids if first<=x<first+e))
                self.assertLessEqual(max(map(len,vals))-min(map(len,vals)),1)
                self.assertEqual(sorted(v for c in vals for v in c.values()),
                                 sorted(Counter(x for x in row if x<n*e).values()))

    def test_summary(self):
        summarize=module('launch').summarize
        keys=['fixed','fixed2','clone','owners','even']
        with TemporaryDirectory() as folder:
            dest=Path(folder)
            r=dict(world=1,rank=0,step=0,cases={k:dict(ms=[1,2,3],active=[5]*43) for k in keys})
            file=dest/'r0.json'
            file.write_text(json.dumps(r))
            self.assertEqual(summarize(dest)['fixed']['rank0_ms'],2.)
            r['cases']['even']['active'][1]+=1
            file.write_text(json.dumps(r))
            with self.assertRaises(ValueError):summarize(dest)
            file.unlink()
            with self.assertRaises(ValueError):summarize(dest)

    def test_selection(self):
        select=module('selection').select
        # Repeated token hits must count as a single expert. Owners rotate.
        samples=[[[0,0,1],[48,49]],[[0,48],[0,48]],[[0,0,48],[0,1,48]]]
        stats=select(samples,2)
        self.assertEqual(stats['sample_p50'],(.5,2))
        self.assertEqual(stats['sample_p95'],(2.,0))
        self.assertEqual(stats['first_rank'],3)

    def test_host_maxima(self):
        summarize=module('summary').host_maxima
        with TemporaryDirectory() as folder:
            dest=Path(folder)
            f=dest/'prepare-cpu.jsonl'
            rows=[dict(mode='single',repeat=i,greedy_match=True,ranks=[
                dict(rank=j,stats={k:dict(wall_us=10+i+j)
                     for k in ('inputs','metadata','lookup')}) for j in range(2)])
                  for i in range(2)]
            f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            self.assertEqual(summarize(dest,2)['lookup'],12.)
            with self.assertRaises(ValueError):
                summarize(dest,4)
            rows[1]['greedy_match']=False
            f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):
                summarize(dest,2)
