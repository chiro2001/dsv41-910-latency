"""Exercise allocation-only affinity and verify the model benchmark rejects missing data."""
import json
import os
from unittest import TestCase
from unittest.mock import patch

import feedback
import placement910 as place
import test_bench8


class PlacementTests(TestCase):
    def test_list(self):
        self.assertIsNone(place.engram_plan(None))
        self.assertEqual(place.engram_plan('x,x,0,2,x,x,x,x'),[None,None,0,2]+[None]*4)
        for value in ('','0,1','x,x,x,x,x,x,x,x','0,00,1,1,2,3,4,5','0,1,2,3,4,-1,6,7'):
            with self.assertRaises(ValueError):
                place.engram_plan(value)

    def test_affinity_and_exception(self):
        state=[{1,2,3,4}]
        observed=[]
        class Tables:
            _shared_group=None
            def _allocate_host_table(self,shape,dtype,device,name):
                observed.append(state[0])
                if dtype is None:
                    raise RuntimeError('allocation failed')
                return name
        plan=place.engram_plan('x,5,x,x,x,x,x,x')
        with patch.object(place,'node_cpus',return_value={2,3}) as cpus, \
                patch.object(os,'sched_getaffinity',side_effect=lambda pid:state[0]), \
                patch.object(os,'sched_setaffinity',side_effect=lambda pid,mask:state.__setitem__(0,mask)):
            stats=place.instrument_allocations(Tables,plan,lambda:1)
            obj=Tables()
            for _ in range(2):
                for name in ('_codes_uva','_scales_uva'):
                    self.assertEqual(obj._allocate_host_table(1,1,0,name),name)
                    self.assertEqual(state[0],{1,2,3,4})
            with self.assertRaisesRegex(RuntimeError,'allocation failed'):
                obj._allocate_host_table(1,None,0,'_scales_uva')
            self.assertEqual(state[0],{1,2,3,4})
            self.assertEqual(observed,[{2,3}]*5)
            self.assertEqual(stats,dict(rank=1,node=5,counts={'_codes_uva':2,'_scales_uva':2}))
            cpus.assert_called_with(5)
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                place.instrument_allocations(Tables,plan,lambda:0)
            obj._shared_group=object()
            with self.assertRaisesRegex(ValueError,'rank-local'):
                obj._allocate_host_table(1,1,0,'_codes_uva')

    def test_keep(self):
        class Tables:
            _shared_group=None
            def _allocate_host_table(self,*args):
                return 19
        plan=place.engram_plan('0,x,x,x,x,x,x,x')
        with patch.object(os,'sched_setaffinity') as setter:
            stats=place.instrument_allocations(Tables,plan,lambda:3)
            self.assertEqual(Tables()._allocate_host_table(None,None,0,'_codes_uva'),19)
            self.assertIsNone(stats['node'])
            setter.assert_not_called()

    def test_fake_model_and_redaction(self):
        fixture=test_bench8.FlowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.dummy_metadata()
        original=test_bench8.FakeLLM.collective_rpc
        def rpc(llm,method,args=()):
            rows=original(llm,method,args)
            if method=='lx_install':
                plan=place.engram_plan(os.environ['LX_ENGRAM_NODES'])
                for row in rows:
                    rank=row['rank']
                    row['engram_placement']=dict(rank=rank,node=plan[rank],
                                                 counts={'_codes_uva':2,'_scales_uva':2})
                    table=dict(registered=True,device_table=True)
                    row['target']['engram_buffers']=[dict(codes=table,scales=table)]*2
            return rows
        with patch.object(test_bench8.FakeLLM,'collective_rpc',rpc):
            fixture.launch('--profiles','fast-qb-wo-overlap-ep','--weights','dummy',
                           '--engram-nodes','x,9821,9821,x,x,x,x,x','--diagnose')
        p=fixture.root/'plan.json'
        plan=json.loads(p.read_text())
        plan['image_revision']='b'*40
        p.write_text(json.dumps(plan))
        packet=feedback.brief(feedback.benchmark(fixture.root))
        self.assertEqual(packet['settings']['engram_allocation_ranks'],[1,2])
        self.assertNotIn('9821',json.dumps(packet))
        q=fixture.root/'fast-qb-wo-overlap-ep/inspection.json'
        data=json.loads(q.read_text())
        next(t for t in data if t['rank']==2)['engram_placement']['node']=0
        q.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'pairs on rank 2'):
            feedback.benchmark(fixture.root)
