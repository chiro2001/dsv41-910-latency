"""Check token-local W2 layout conversion and pipelined vector reduction."""
from pathlib import Path
import sys
from compare_rank import QB,compare,samples


def verify(root):
    b=QB+'+gs0+res12'
    keys=[b+x for x in ('','+td0','+td3','+tm5','+td16','+td19','+tm25')]
    lines=(root/'tdchecks.txt').read_text().splitlines()
    assert lines[:3]==[f'down checked {j} 32 14745600' for j in (0,16,31)]
    assert lines[3:6]==[f'mixed checked {j} 32 15974400' for j in (0,16,31)]
    for name,seed in [('tdscreen',2627),('tdmixed',2356)]:
        d=samples(root,name,32,seed)
        assert set(d)==set(range(-1,32))
        print(name,'40 layers ms',[(k,round(float(d[k].mean()),5)) for k in (-1,0,3,5,16,19,25)])
    def trace(rows,seed,k):
        assert len(rows)==808*7
        name='lx_flat_down' if k==b+'+b' else 'lx_tokdown'
        g=[r for r in rows if name in r['Name']]
        assert len(g)==40*7
        assert all(r['Block Num']=='24' and r['Mix Block Num']=='0' for r in g)
        print(seed,k,'W2 ms/replay',round(sum(float(r['Duration(us)']) for r in g)/7000,5))
    compare(root,'td',keys,lines,trace=trace,packed=keys[4:],profiled=[b+'+td19+b',b+'+b'])


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
