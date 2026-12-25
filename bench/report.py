"""Compute BS1 steady-state latency from raw per-worker start timestamps."""
import argparse,csv,statistics as st,math,json
from pathlib import Path
from collections import defaultdict,Counter


def steps(trial,spec=True,trim=3,rank=0):
    def keep(x):
        return x['t']==(6 if spec else 1) and x['k']==(5 if spec else 0) and not x['new']
    rows=trial['details'][rank]['rows']
    x=[(b['ns']-a['ns'])*1e-6 for a,b in zip(rows,rows[1:]) if keep(a) and keep(b)]
    if trim>0 and len(x)>2*trim:x=x[trim:-trim]
    return x


def analyze(path,trim=3):
    with open(path) as f:
        first=json.loads(next(f))
        args=first['args']
        records=defaultdict(list)
        for l in f:
            d=json.loads(l)
            if 'inspection' in d:raise ValueError(str(path)+' reused filename')
            s=d['summary']
            if s['run']<0:continue
            records[s['prompt']].append(d)
    spec=args['draft']!='off'
    for n,rs in records.items():
        ms=[]
        means=[]
        shapes=Counter()
        tokens=drafts=accepted=0
        elapsed=0
        decode_seconds=decode_tokens=0
        ttft=[]
        for trial in rs:
            s=trial['summary']
            x=steps(trial,spec,trim)
            if not x:continue
            ms.extend(x)
            means.append(st.mean(x))
            assert s['tokens']==args['out']==len(trial['token_ids'])
            tokens+=s['tokens']
            elapsed+=s['elapsed_s']
            if 'decode_s' in s:
                decode_seconds+=s['decode_s']
                decode_tokens+=s['tokens']-1
                ttft.append(s['ttft_ms'])
            drafts+=s['stats'].get('vllm:spec_decode_num_drafts',0)
            accepted+=s['stats'].get('vllm:spec_decode_num_accepted_tokens',0)
            active=trial['details'][0]['rows']
            for r in active:
                if r['t']==(6 if spec else 1) and r['k']==(5 if spec else 0) and not r['new']:
                    shapes[(r.get('target_graph',0),r.get('draft_graph',0))]+=1
        if not ms:continue
        ms.sort()
        yield dict(test=path.stem,tp=args['tp'],ep=args['ep'],model=Path(args['model']).name,
                   method=args.get('method','greedy') if spec else 'off',accept=args['accept'] if spec else 0,
                   prompt=n,out=args['out'],repeat=len(means),n=len(ms),mean=st.mean(ms),p50=st.median(ms),
                   p95=ms[math.ceil(.95*len(ms))-1],p99=ms[math.ceil(.99*len(ms))-1],
                   max=ms[-1],norm_tps=(4661 if spec else 1000)/st.mean(ms),
                   actual_decode_tps=decode_tokens/decode_seconds if decode_seconds else None,
                   ttft_ms=st.mean(ttft) if ttft else None,
                   e2e_tps=tokens/elapsed,avg_emit=(1+accepted/drafts if drafts else 1),
                   rep_sd=st.stdev(means) if len(means)>1 else None,
                   graphs=str(dict(shapes)),peak_gib=max(t['summary']['peak_gib'] for t in rs),
                   patches=first.get('env',{}).get('LX_PATCH',''))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--trim',type=int,default=3)
    p.add_argument('--csv',type=Path)
    a=p.parse_args()
    rows=[r for path in a.paths for r in analyze(path,a.trim)]
    if not rows:raise SystemExit('no measured steps')
    if a.csv:
        with a.csv.open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('test             tp ctx   n    mean    p50    p95    p99   norm_tps e2e_tps emit    graphs')
    for s in rows:
        print('{test:16} {tp:2d} {prompt:4d} {n:4d} {mean:7.3f} {p50:6.3f} {p95:6.3f} {p99:6.3f} {norm_tps:8.2f} {e2e_tps:7.2f} {avg_emit:5.3f}   {graphs}'.format(**s))
if __name__=='__main__':main()
