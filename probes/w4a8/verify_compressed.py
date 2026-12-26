"""Verify short-context C1/C2 cache updates and the two TP8 trials."""
import ast
from pathlib import Path
import statistics as st
import sys

from compare_rank import QB,compare,read

TD=QB+'+gs0+res12+td16'


def verify(root):
    keys=[TD+s for s in ('','+cmp4','+cmp4+kv','+kv')]
    lines=(root/'cpchecks.txt').read_text().splitlines()
    for line,j in zip(lines[:5],(0,16,31,63,127),strict=True):
        prefix=f'publish checked {j} {(j+1)*7680} '
        assert line.startswith(prefix)
        errors=ast.literal_eval(line[len(prefix):])
        assert set(errors)==set(range(-1,8)) and errors[4]==[0,0]
    rows=read(root,'cpscreen')
    assert [r['mode'] for r in rows]==list(range(-1,8))
    for r in rows:
        assert r['diffs']==errors[r['mode']]
        assert r['seed']==7353 and r['copies']==32 and r['elements']==983040
        us=r['us']
        assert len(us)==128 and min(us)>0 and st.median(us)==r['median']
        print('four publications us',r['mode'],round(r['median'],5),'C1/C2 differences',r['diffs'])
    def trace(rows,seed,key):
        fused='+cmp4' in key
        assert len(rows)==(776 if fused else 808)*7
        for r,blocks,n in ((1,6,1),(2,9,3)):
            pub=[x for x in rows if f'lx_compressedILi{r}E' in x['Name']]
            assert len(pub)==(n*7 if fused else 0)
            assert all(int(x['Block Num'])==blocks and x['Mix Block Num']=='0' for x in pub)
            if pub:print(seed,'C'+str(r),'us',round(st.mean(float(x['Duration(us)']) for x in pub),4))
        assert sum('SparseFlashMlaVllm' in x['Name'] for x in rows)==43*7
    compare(root,'cp',keys,lines,trace=trace,packed=keys)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
