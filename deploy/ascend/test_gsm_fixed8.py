"""离线协议与评分边界测试。测试材料均为人工构造。"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import gsm_fixed8 as gsm
import engine

class Tokenizer:
    chat_template='synthetic'
    def __init__(self):self.calls=[]
    def apply_chat_template(self,messages,**kwargs):
        self.calls.append([dict(x)for x in messages]);return [1,2,3]
    def decode(self,ids,**kwargs):return {1:'#### 7',2:'#### 8',3:'unparsed'}[ids[0]]

class FixedEight(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.train=[dict(question=str(i),answer='#### 7')for i in range(8)]
        self.test=[dict(question=str(i),answer='#### 7')for i in range(200)]
        self.tok=Tokenizer();self.encoded=gsm.prompts(self.tok,self.train,self.test)
        self.rows=[dict(index=i,token_ids=[1])for i in range(200)]
    def setup_run(self):
        p=dict(weights='real',soc='a3',real_scenes=True,context=8192,draft='graph',
               profiles=gsm.GROUPS,devices=list(range(8)),evaluation=dict(count=200,
               temperature=0,max_tokens=512,sha256=sha256(self.encoded).hexdigest()))
        (self.root/'plan.json').write_text(json.dumps(p))
        for g in gsm.GROUPS:
            folder=self.root/g;folder.mkdir();self.save_rows(g,self.rows)
        return p
    def save_rows(self,g,rows,**finish):
        folder=self.root/g
        (folder/'eval-output.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in rows))
        (folder/'eval-finish.json').write_text(json.dumps(dict(stop=200,length=0,at_max_tokens=0,**finish)))
    def test_prompt_order_and_engine_contract(self):
        self.assertEqual(len(self.tok.calls),200)
        for i,msgs in enumerate(self.tok.calls):
            self.assertEqual(len(msgs),17)
            self.assertEqual([m['content']for m in msgs[::2]],list(map(str,range(8)))+[str(i)])
        p=self.root/'ids.jsonl';p.write_bytes(self.encoded)
        rows,spec=engine.eval_inputs(p,8192)
        self.assertEqual(len(rows),200);self.assertEqual(spec['sha256'],sha256(self.encoded).hexdigest())
        self.tok.chat_template=None
        self.assertRaises(ValueError,gsm.prompts,self.tok,self.train,self.test)
    def test_answer_protocol(self):
        self.assertEqual(gsm.answer('#### -1,234.5'),'−1234.5'.replace('−','-'))
        self.assertEqual(gsm.answer('#### 7 later #### 8'),'7')
        self.assertIsNone(gsm.answer('7'))
        self.assertNotEqual(gsm.answer('#### 7.0'),gsm.answer('#### 7'))
    def test_score_and_flips(self):
        self.setup_run()
        baseline=[dict(x)for x in self.rows];baseline[0]=dict(index=0,token_ids=[2]);self.save_rows(gsm.GROUPS[0],baseline)
        trial=[dict(x)for x in self.rows];trial[1]=dict(index=1,token_ids=[3]);self.save_rows(gsm.GROUPS[1],trial)
        s=gsm.score(self.root,self.tok,self.test,self.encoded)
        self.assertEqual((s['lost'],s['gained']),(1,1));self.assertEqual(s[gsm.GROUPS[1]]['unparsed'],1)
        self.assertNotIn('token_ids',json.dumps(s))
    def test_bad_input_and_finish(self):
        p=self.setup_run()
        self.assertRaises(ValueError,gsm.score,self.root,self.tok,self.test,b'other')
        p['weights']='dummy';(self.root/'plan.json').write_text(json.dumps(p))
        self.assertRaises(ValueError,gsm.score,self.root,self.tok,self.test,self.encoded)
        for ids in ([],[True],[-1],[129280],[1]*513):
            bad=[dict(x)for x in self.rows];bad[0]=dict(index=0,token_ids=ids)
            self.assertRaises(ValueError,gsm.evaluate,self.tok,self.test,bad)
        bad=[dict(x)for x in self.rows];bad[0]['index']=1
        self.assertRaises(ValueError,gsm.evaluate,self.tok,self.test,bad)
    def test_stop_at_limit_and_inconsistent_finish(self):
        self.setup_run()
        rows=[dict(x)for x in self.rows];rows[0]=dict(index=0,token_ids=[1]*512)
        self.save_rows(gsm.GROUPS[0],rows)
        p=self.root/gsm.GROUPS[0]/'eval-finish.json'
        p.write_text(json.dumps(dict(stop=200,length=0,at_max_tokens=1)))
        result=gsm.score(self.root,self.tok,self.test,self.encoded)
        self.assertEqual(result[gsm.GROUPS[0]]['truncated'],0)
        self.assertEqual(result[gsm.GROUPS[0]]['at_max_tokens'],1)
        p.write_text(json.dumps(dict(stop=199,length=1,at_max_tokens=0)))
        self.assertRaises(ValueError,gsm.score,self.root,self.tok,self.test,self.encoded)
    def test_source_integrity(self):
        raw=''.join(json.dumps(x)+'\n'for x in self.train).encode()
        (self.root/'train.jsonl').write_bytes(raw)
        with patch.dict(gsm.DATA,train=(sha256(raw).hexdigest(),8)):
            self.assertEqual(gsm.examples(self.root,'train'),self.train)
            (self.root/'train.jsonl').write_bytes(raw+b'\n')
            self.assertRaises(ValueError,gsm.examples,self.root,'train')
    def test_prepare_cli_offline_and_no_overwrite(self):
        out=self.root/'ids.jsonl';model=self.root/'model';model.mkdir()
        loader=SimpleNamespace(from_pretrained=lambda *a,**kw:self.tok)
        module=SimpleNamespace(AutoTokenizer=loader)
        args=['gsm_fixed8.py','prepare','--data',str(self.root),'--model',str(model),'--output',str(out)]
        with patch.dict('sys.modules',transformers=module),patch('sys.argv',args),patch.object(gsm,'examples',side_effect=[self.train,self.test]):gsm.main()
        self.assertEqual(out.read_bytes(),self.encoded)
        with patch.dict('sys.modules',transformers=module),patch('sys.argv',args),patch.object(gsm,'examples',side_effect=[self.train,self.test]):self.assertRaises(FileExistsError,gsm.main)
    def test_native_only_in_partial_two_profile_plan(self):
        self.setup_run()
        (self.root/gsm.GROUPS[1]/'eval-finish.json').unlink()
        result=gsm.score(self.root,self.tok,self.test,self.encoded,profile=gsm.GROUPS[0])
        self.assertEqual(result[gsm.GROUPS[0]]['correct'],200)
        self.assertNotIn('lost',result)
        self.assertRaises(ValueError,gsm.score,self.root,self.tok,self.test,self.encoded)

    def split_candidate(self):
        self.setup_run()
        candidate=self.root/'newrun';candidate.mkdir()
        base=json.loads((self.root/'plan.json').read_text())
        base.update(memory=.9,seed=77,temperature=1.,tokens=256,repeat=4,lengths=[128,2048],image='same')
        (self.root/'plan.json').write_text(json.dumps(base))
        trial=dict(base,profiles=[gsm.GROUPS[1]])
        (candidate/'plan.json').write_text(json.dumps(trial))
        import shutil
        shutil.copytree(self.root/gsm.GROUPS[1],candidate/gsm.GROUPS[1])
        (self.root/gsm.GROUPS[1]/'eval-finish.json').unlink()
        return candidate,trial

    def test_independent_pair_and_immutability(self):
        candidate,plan=self.split_candidate()
        files=[p for root in (self.root,candidate) for p in root.glob('*.json')]
        before={p:p.read_bytes() for p in files}
        result=gsm.score(candidate,self.tok,self.test,self.encoded,reference_run=self.root)
        self.assertEqual((result['lost'],result['gained']),(0,0))
        self.assertTrue(all(p.read_bytes()==raw for p,raw in before.items()))
        self.assertNotIn(str(candidate),json.dumps(result))

    def test_independent_parameter_mismatch(self):
        candidate,plan=self.split_candidate()
        for key,value in [('memory',.8),('devices',list(range(1,9))),('image','different'),
                          ('profiles',list(gsm.GROUPS)),('evaluation',dict(plan['evaluation'],sha256='other'))]:
            bad=dict(plan);bad[key]=value
            (candidate/'plan.json').write_text(json.dumps(bad))
            self.assertRaises(ValueError,gsm.score,candidate,self.tok,self.test,self.encoded,reference_run=self.root)
        bad=dict(plan);del bad['memory'];(candidate/'plan.json').write_text(json.dumps(bad))
        self.assertRaises(ValueError,gsm.score,candidate,self.tok,self.test,self.encoded,reference_run=self.root)

    def test_independent_symlink_rejected(self):
        candidate,plan=self.split_candidate()
        p=candidate/gsm.GROUPS[1]/'eval-output.jsonl';p.unlink()
        p.symlink_to(self.root/gsm.GROUPS[1]/'eval-output.jsonl')
        self.assertRaises(ValueError,gsm.score,candidate,self.tok,self.test,self.encoded,reference_run=self.root)

if __name__=='__main__':unittest.main()
