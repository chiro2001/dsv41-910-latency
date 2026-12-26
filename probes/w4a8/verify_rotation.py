"""Recompute TP8 attention rotation and exact C2 FP32 projection trials."""
import statistics as st
import sys
from pathlib import Path
from compare_rank import read,compare
from verify_short import CP


def verify(root):
    b=CP+'+sa0+end20'
    r=CP+'+sa1+end20'
    keys=[b,r,b+'+cp9',r+'+cp9',r+'+cp6',CP+'+sa2+end20+cp9',r+'+cp2']
    lines=(root/'srchecks.txt').read_text().splitlines()
    assert lines[:5]==[f'short checked {j} 3 {(j+1)*3*2*6*8*512}' for j in (0,8,16,32,63)]
    assert lines[5]=='order checked 64 40 40 20'
    assert lines[6:17]==[f'initial {j} 0 0.0 0.0' for j in range(-1,10)]
    rot=read(root,'srscreen')
    assert [(v['ratio'],v['mode']) for v in rot]==[(i,j) for i in (2,1) for j in range(-1,3)]
    cp=read(root,'fp32screen')
    assert [v['mode'] for v in cp]==list(range(-1,10))
    for v in rot+cp:
        assert min(v['us'])>0 and st.median(v['us'])==v['median']
        if 'ratio' in v:assert v['seed']==11250 and len(v['us'])==32
        else:
            assert v['seed']==4541 and len(v['us'])==64 and v['copies']==12
            assert v['diffs']==[0,0.,64*3*6*1024]
    print('attention with inverse RoPE us',[(r['ratio'],r['mode'],round(r['median'],4)) for r in rot])
    print('FP32 C2 us',[(r['mode'],round(r['median'],4)) for r in cp])
    def trace(rows,seed,key):
        rotate='+sa0' not in key
        assert len(rows)==(776-38*int(rotate))*7
        a=[r for r in rows if 'lx_short' in r['Name']]
        b=[r for r in rows if 'lx_c2_fp32' in r['Name']]
        assert len(a)==38*7 and len(b)==(3*7 if '+cp' in key else 0)
        assert all(int(r['Block Num'])==22 and r['Mix Block Num']=='0' for r in b)
        print(seed,'short ms/replay',round(sum(float(r['Duration(us)']) for r in a)/7000,5))
        if b:print(seed,'FP32 C2 us',round(st.mean(float(r['Duration(us)']) for r in b),4))
    compare(root,'sr',keys,lines,trace=trace,packed=keys)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
