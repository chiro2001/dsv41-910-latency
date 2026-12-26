"""Audit the shared TP8 branch, native-equivalent dummy outputs and rank-0 traces."""
import gzip
from math import isfinite
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory

from verify_core import engine, records

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'tp_overlap'


def shared():
    rows=records(DATA/'shared.jsonl')
    assert [(r['up'],r['down']) for r in rows]==[(0,0),(1,1),(15,7),(17,5)]
    for r in rows:
        assert r['seed']==14929 and r['layers']==40
        assert r['checked']==40*6*32*(576+288+1+5120)
        assert len(r['us'])==32 and all(isfinite(x) and x>0 for x in r['us'])
        assert r['median_us']==median(r['us'])
        print('W8 T6 modes',r['up'],r['down'],'checked',r['checked'],'median us',round(r['median_us'],4))
    for blocks,parts in [(2,18),(2,20),(6,18),(5,20)]:
        assert sorted(i*blocks+b for b in range(blocks) for i in range(parts//blocks))==list(range(parts))


def archive(name,n,grid,overlap):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        shutil.copyfile(DATA/(name+'.jsonl'),root/(name+'.jsonl'))
        for suffix in ('kernels.csv','Lkernels.csv'):
            with gzip.open(DATA/(name+suffix+'.gz'),'rb') as src, (root/(name+suffix)).open('xb') as dst:
                shutil.copyfileobj(src,dst)
        engine(name,n,grid,overlap=overlap,data=root)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    shared()
    for grid in (20,24):
        for n,label in [(1,'a'),(2,'b')]:
            for group in ('tpRef','tpSplit'):
                archive(f'{group}{grid}{label}',n,grid,group=='tpSplit')
