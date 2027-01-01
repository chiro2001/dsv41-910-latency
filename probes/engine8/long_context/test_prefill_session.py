from types import SimpleNamespace
import unittest

from prefill_session import Manager, check_plan, schedule, request_gate, STEPS

MODULES=('index','comm')
NAMES={'c2':['index'],'ffn':['comm'],'together':['index','comm']}
SHAPES=[(8192,1,64),(131072,1,256)]


class Dummy:
    def arm(self,worker,i,mode,length,batch):
        if hasattr(self,'mode'): raise RuntimeError()
        self.mode=mode
    def seal(self,worker,i):
        mode=self.mode
        del self.mode
        return dict(rank=worker.rank,case=i,mode=mode)
    def validate(self,reports,i,mode,length,batch):
        return len(reports)==8 and all(r['case']==i and mode==r['mode']for r in reports)


class Tests(unittest.TestCase):
    def test_probe(self):
        steps=schedule(NAMES,SHAPES,repeats=2)
        mgrs=[Manager(NAMES,steps,{k:Dummy() for k in MODULES})for _ in range(8)]
        for i,(label,mode,l,b,o,j) in enumerate(steps[1:],1):
            rows=[]
            for r,m in enumerate(mgrs):
                w=SimpleNamespace(rank=r)
                m.arm(w,i,mode,l,b)
                rows.append(m.seal(w,i))
            self.assertTrue(mgrs[0].validate(rows,i,mode,l,b))
            rows[0]['label']='wrong'
            with self.assertRaises(ValueError):
                mgrs[0].validate(rows,i,mode,l,b)
        self.assertEqual(len(steps),31)

    def test_candidate_check(self):
        steps=schedule(NAMES,SHAPES)
        i=next(i for i,r in enumerate(steps) if r[:2]==('together','check'))
        with self.assertRaises(ValueError):check_plan(steps[:i]+steps[i+1:],NAMES)


    def test_request_gate(self):
        gate=request_gate()
        self.assertEqual(len(STEPS),23)
        for i,(_,mode,length,batch,out,period) in enumerate(STEPS):
            self.assertEqual(gate.start(i),mode)
            requests=[dict(prompt_hash=length,output_hash=1,tokens=[0]*out,cached=0)]
            counters={'vllm:num_preemptions':0,'vllm:spec_decode_num_drafts':1,
                      'vllm:spec_decode_num_draft_tokens':5,'vllm:spec_decode_num_verified_tokens':5,
                      'vllm:spec_decode_num_accepted_tokens':3}
            if i==2:
                requests[0]['tokens'][0]=4
                with self.assertRaises(ValueError):gate.finish(i,requests,counters)
                requests[0]['tokens'][0]=0
            gate.finish(i,requests,counters)
        gate.complete()
