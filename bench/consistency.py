"""Check equal generation and graph shapes for matching model/input experiments."""
import argparse, json, collections, sys
from pathlib import Path


def read(path):
    with open(path) as f:
        info=json.loads(next(f))
        a=info['args']
        records=collections.defaultdict(list)
        for ln in f:
            case=json.loads(ln)
            y=case['summary']
            key=(y.get('seed',a['seed']),y['prompt'],y['tokens'],a['model'],a['tp'],a['ep'],a['temp'],a.get('method'),a['accept'],a['draft'])
            records[key].append(case['token_ids'])
    return records


def compare(base, new):
    a,b=read(base),read(new)
    shared=sorted(set(a)&set(b))
    if not shared:raise ValueError('no matching input pairs')
    match=total=0
    for key in shared:
        for rep,(x,y) in enumerate(zip(a[key],b[key])):
            first=next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),len(x))
            ok=first==len(x) and len(y)==len(x)
            match+=ok
            total+=1
            print(str(new.stem),key[:3],'repeat',rep,'identical' if ok else f'first divergent ID at {first} (zero-based), common fraction {sum(p==q for p,q in zip(x,y))/len(x):.4f}')
    print(f'{new.stem} vs {base.stem} identical {match}/{total} matched requests')
    return match==total


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('tests',type=Path,nargs='+')
    a=p.parse_args()
    sys.exit(not all([compare(a.reference,x) for x in a.tests]))
