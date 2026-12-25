"""Archive paired A3 measurements without copying token sequences."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from report import measure, paired


def entries(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',default='../same_native.jsonl')
    parser.add_argument('--trace')
    args=parser.parse_args()
    out=measure('next/probe.log')
    rows=entries(root/'next/pair.log')
    out['pairs']=[]
    for t in (6,5):
        data={r['variant']:r['samples'] for r in rows if 'variant' in r and r['t']==t}
        assert data.keys()=={'native','204','static','next'}
        assert len({len(s) for s in data.values()})==1
        checks=[d for d in rows if d.get('t')==t and d.get('kind')=='paired']
        assert len(checks)==4 and all(not any(d['changed'].values()) for d in checks)
        stats={name:statistics.median(val) for name,val in data.items()}
        compare={}
        for name in ('native','204','static'):
            diff=[v-a for v,a in zip(data[name],data['next'])]
            compare[name]={'wins':sum(d>0 for d in diff),
                           'median_saved_us':statistics.median(diff),
                           'median_saved_pct':statistics.median(100*d/v for d,v in zip(diff,data[name]))}
        out['pairs'].append(dict(tokens=t,rounds=len(data['next']),median_us=stats,comparison=compare,
                                 samples_us=data,checks=checks))
    assert len(out['checks'])==6 and all(not any(d['changed'].values()) for d in out['checks'])
    if args.trace:
        out['engine']=paired(args.trace,args.native,0)
    source=[p for p in (root/'next').iterdir() if p.suffix in {'.cpp','.asc','.h','.py','.sh'}]
    source += [root/'cube.h',root/'fast/vector.h',root/'binding.cpp',root/'prepare.py',root.parent/'csrc/mhc910.asc']
    source += sorted((root/'build/next').glob('*.so'))
    out['sha256']={str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source}
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
