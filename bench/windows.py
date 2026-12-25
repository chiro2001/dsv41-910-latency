"""Latency by selected graph and sequence upper bound, using request traces."""
import argparse
import json
import statistics
from collections import defaultdict,Counter
from pathlib import Path

def report(path):
    by_graph=defaultdict(list)
    coverage=defaultdict(list)
    transitions=Counter()
    with open(path) as f:
        args=json.loads(next(f))['args']
        for line in f:
            req=json.loads(line)
            if req['summary']['run']<0:continue
            def active(rows):
                return [x for x in rows if x['t']==6 and x['k']==5 and not x['new']]
            rows=active(req['details'][0]['rows'])
            def pair(r):
                return (r['upper'],r['graph_limit'])
            for rank in req['details'][1:]:
                assert list(map(pair,rows))==list(map(pair,active(rank['rows'])))
            last=None
            for i,(a,b) in enumerate(zip(rows,rows[1:])):
                upper,limit=pair(a)
                assert upper>=6 and (limit==0 or limit>=upper)
                if last!=limit:
                    transitions[(last,limit)]+=1
                    last=limit
                if 3<=i<len(rows)-4:
                    by_graph[limit].append((b['ns']-a['ns'])*1e-6)
                    coverage[limit].append(upper)
    print(path,'graph transitions',dict(transitions))
    for limit,xs in sorted(by_graph.items()):
        print('  cap',limit or args['context'],'range',min(coverage[limit]),max(coverage[limit]),
              'n',len(xs),'mean ms',round(statistics.mean(xs),3),'p50 ms',round(statistics.median(xs),3))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    for f in p.parse_args().paths:report(f)
