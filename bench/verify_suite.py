"""Pair two worker traces for timing and bit-exact token comparisons."""
import argparse
import json
import statistics
from pathlib import Path
from report import analyze,steps

def parse(path):
    with open(path) as f:
        meta=json.loads(next(f))
        seqs=[json.loads(row) for row in f]
    a=meta['args']
    assert len(seqs)==bool(a['warmup'])+a['repeat']*len(a['prompts'] or [a['prompt']])
    assert [q['summary']['run'] for q in seqs]==list(range(-int(bool(a['warmup'])),len(seqs)-int(bool(a['warmup']))))
    checks=0
    for q in seqs:
        s=q['summary']
        assert len(q['token_ids'])==s['tokens']==(a['out'] if s['run']>=0 else a['warmup'])
        assert len(q['details'])==a['tp']
        if s['run']<0:
            for rank in q['details']:
                for name,chk in rank['checks'].items():
                    assert chk['total']==chk['finite'],(path,name,chk)
                    checks+=1
            continue
        def shape(r):
            return (r['t'],r['k'],r['new'],r.get('target_graph'),r.get('draft_graph'),r.get('graph_limit'))
        ref=list(map(shape,q['details'][0]['rows']))
        for rank,d in enumerate(q['details']):
            assert list(map(shape,d['rows']))==ref
            assert steps(q,rank=rank)
            n=0
            good=lambda r:r['t']==6 and r['k']==5 and not r['new']
            rows=d['rows']
            pairs=[i for i in range(len(rows)-1) if good(rows[i]) and good(rows[i+1])]
            measured=set(pairs[3:-3] if len(pairs)>6 else pairs)
            for idx,item in enumerate(rows):
                if item['new'] or item['t']!=6 or item['k']!=5:continue
                n+=1
                assert item['target_graph']==6
                if idx in measured:
                    assert item.get('draft_graph')==5
                elif item.get('draft_graph')!=5:
                    assert idx>=len(rows)-3, (idx,len(rows),item)
                if item.get('graph_limit'):assert 6<=item['upper']<=item['graph_limit']
            assert n>6
    return a,seqs,checks

def verify(left,right):
    a,u,cu=parse(left)
    b,v,cv=parse(right)
    for k in ('model','tp','ep','draft','method','seed','accept','temp','warmup','out','prompts','repeat','context','bat','kv','compile','spec_params','params','extra','sync','eager','cpu_engram'):
        assert a[k]==b[k],(k,a[k],b[k])
    assert a.get('sweep_seed',False)==b.get('sweep_seed',False)
    report=dict(before=left.stem,after=right.stem,warmup_checks=[cu,cv],matches=[],times=[])
    for x,y in zip(u,v,strict=True):
        sx,sy=x['summary'],y['summary']
        for k in ('prompt','tokens','stats','run','seed'):assert sx.get(k)==sy.get(k),k
        if x['token_ids']!=y['token_ids']:
            raise ValueError((left,right,sx['run'],next(i for i,(b,c) in enumerate(zip(x['token_ids'],y['token_ids'])) if b!=c)))
        report['matches'].append(dict(prompt=sx['prompt'],run=sx['run'],n=sx['tokens'],seed=sx.get('seed',a['seed'])))
    for m,n in zip(analyze(left),analyze(right),strict=True):
        assert m['prompt']==n['prompt']
        report['times'].append(dict(prompt=m['prompt'],before_ms=m['mean'],after_ms=n['mean'],
                                        decrease=1-n['mean']/m['mean'],speedup=m['mean']/n['mean']))
    print(left.stem,right.stem,'matched',len(u),'requests including warmup',sum(i['n'] for i in report['matches']),'IDs')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('pairs',nargs='+',help='before/after with filenames relative to results (no extension)')
    parser.add_argument('-o',type=Path)
    args=parser.parse_args()
    checks=[verify(*(Path('results',name+'.jsonl') for name in p.split('/'))) for p in args.pairs]
    if args.o:args.o.write_text(json.dumps(checks,indent=2)+'\n')
