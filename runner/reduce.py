"""Construct a configuration-only DSv4.1 checkpoint for vLLM dummy loads."""
import argparse,json,math,re,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('conf/1214'))
    p.add_argument('--output',type=Path,default=Path('models/e16'))
    p.add_argument('--experts',type=int,default=16)
    p.add_argument('--draft-experts',type=int,default=8)
    p.add_argument('--engram-buckets',type=int,default=8192)
    p.add_argument('--vision',action='store_true')
    a=p.parse_args()
    c=json.loads((a.source/'config.json').read_text())
    t=c['text_config']
    assert t['num_hidden_layers']==40 and t['num_nextn_predict_layers']==3
    assert t['num_experts_per_tok']<=a.experts<=t['n_routed_experts']
    assert t['dspark_num_experts_per_tok']<=a.draft_experts<=t['dspark_n_routed_experts']
    t.update(n_routed_experts=a.experts,dspark_n_routed_experts=a.draft_experts)
    if a.engram_buckets:
        t['engram_vocab_size']=a.engram_buckets
        n=a.engram_buckets-1
        rows=[]
        for layer in t['engram_layer_ids']:
            total=0
            for _ in range((t['engram_max_ngram_size']-1)*t['engram_n_heads']):
                n+=1
                while any(n%i==0 for i in range(2,math.isqrt(n)+1)):n+=1
                total+=n
            rows.append(total)
        t['engram_num_embeddings']=rows
    else:
        t.update(engram_layer_ids=[],engram_num_embeddings=[])
    if not a.vision:
        c['vision_config']['num_hidden_layers']=0
    desc=json.loads((a.source/'quant_model_description.json').read_text())
    def keep(k):
        m=re.match(r'^(layers|mtp)\.\d+\.ffn\.experts\.(\d+)\.',k)
        return not m or int(m[2])<(a.experts if m[1]=='layers' else a.draft_experts)
    desc={k:v for k,v in desc.items() if keep(k)}
    assert desc['layers.2.ffn.experts.0.w1.weight']=='W4A8_DYNAMIC'
    assert desc['mtp.0.ffn.experts.0.w2.weight']=='W4A8_DYNAMIC'
    a.output.mkdir(exist_ok=True,parents=True)
    for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja','configuration.json'):
        if (a.source/name).exists():shutil.copyfile(a.source/name,a.output/name)
    for name,data in [('config.json',c),('quant_model_description.json',desc)]:
        (a.output/name).write_text(json.dumps(data,indent=1,ensure_ascii=False))
    print(a.output,len(desc),t['engram_num_embeddings'],t['n_routed_experts'],t['dspark_n_routed_experts'])
if __name__=='__main__':main()
