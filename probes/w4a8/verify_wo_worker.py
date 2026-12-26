"""A3 0.35.0rc1 Wo_A/B queue, layout probes and exact replay checks."""
import statistics as st
import sys
from pathlib import Path
from verify_s4 import read


def verify(root):
    layout=read(root,'wolayout')
    expected=[(p,t,l) for p,layouts in [('a',('ND','NZ')),('b',('ND','NT','NZ'))]
              for t in (6,5) for l in layouts]
    assert [(r['proj'],r['t'],r['layout']) for r in layout]==expected
    for r in layout:
        a=r['proj']=='a'
        assert r['k']==(128 if a else 64) and r['groups']==(64 if a else 320)
        assert r['checked']==r['groups']*(32 if a else 16)**2
        assert r['orders']==(20 if r['layout']=='ND' else 1)
    workers=read(root,'woworker')
    assert [(r['nz'],r['t']) for r in workers]==[(nz,t) for nz in (False,True) for t in (6,5)]
    for r in workers:
        assert r['seed']==6202+r['nz'] and r['layers']==40 and r['replays']==32
        assert r['capture'] and not r['errors'] and r['checked']==32*3*40*r['t']*(1024+5120)
        cov=r['coverage']
        assert cov['a6']==cov['b6']==40 and cov['a5']==cov['b5']==(40 if r['t']==5 else 0)
        assert sum(cov['layouts'].values())==40
        assert len(r['us'])==4 and [st.median(v) for v in r['us']]==r['median_us']
        assert all(len(v)==32 and min(v)>0 for v in r['us'])
        print('Wo',r['nz'],r['t'],'native / A / B / A+B us',*[round(v,4) for v in r['median_us']])
    print('Wo BF16 compared',sum(r['checked'] for r in workers))


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
