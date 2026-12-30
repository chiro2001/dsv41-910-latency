"""Two-launch W2 and merge, fixed replay on a power-of-two device ladder."""
import argparse
from pathlib import Path

import numpy as np

from column_gen import source as original
from column_probe import schedule
from generate import once


def workload(ids,rank,world,uniform):
    if world not in (1,2,4,8) or rank not in range(world):
        raise ValueError('Invalid physical group')
    plans=np.stack([schedule(ids,i,8) for i in range(8)])
    if world==8 and not uniform:
        return plans[rank]
    tags=plans[:,:,0].astype(np.int64)
    rows=(tags>=0).sum(-1)
    unique=((tags>=0)&(np.diff(tags>>8,axis=-1,prepend=-1)!=0)).sum(-1)
    owners=np.arange(8) if uniform else np.arange(rank,8,world)
    choice=owners[(unique[owners]*37+rows[owners]).argmax(0)]
    return plans[choice,np.arange(40)]


def source(world):
    if world not in (1,2,4,8):
        raise ValueError(world)
    raw=original(8)
    src=raw[:raw.index('namespace epjoin {')]
    begin=raw.index('namespace epjoin {')
    ref=raw[begin:raw.index('extern "C" void column_run')]
    body=raw[raw.index('extern "C" void column_run'):raw.index('    if(mode==0) {')]
    calls=raw[raw.index('    if(mode==0) {'):raw.index('    } else if(mode==1)')]
    for mode,batch in enumerate((0,4,7)):
        ns='ladder'+str(mode)
        p=world if batch else 1
        expr=once(ref,'namespace epjoin {','namespace '+ns+' {')
        if p<8:
            # A single publication wave suffices with at most three peers.
            left=expr.index('    int order=block%7;')
            right=expr.index('        fence<HardEvent::V_MTE3>();',expr.index('// Pair adjacent'))
            end=expr.index('}\n}',right)
            tail=expr[right:end]
            if p==1:
                tx='    DataCopy(gm<B>(y)[block*D],input[rank*len],len);\n    PipeBarrier<PIPE_ALL>();\n'
            else:
                tx="""
    int order=block%(P-1);
    for(int delta=1;delta<P;delta++){
        int peer=(rank+1+(order+delta-1)%(P-1))&(P-1);
        DataCopy(gm<B>(addr(table,peer)+base)[block*D],input[rank*len],len);
    }
    fence<HardEvent::MTE3_S>();fence<HardEvent::S_MTE3>();
    for(int delta=1;delta<P;delta++){
        int peer=(rank+1+(order+delta-1)%(P-1))&(P-1);
        DataCopy(gm<int>(addr(table,peer)+base+SLAB+block*LANE),tick,8);
    }
    bool ok=true;
    for(int delta=1;delta<P;delta++){
        int peer=(rank+P-1-(order+delta-1)%(P-1))&(P-1);
        auto in=addr(table,W+peer)+base;
        if(!wait_for(gm<int>(in+SLAB+block*LANE),gen)){fault(state,block,gen,peer);ok=false;break;}
        fence<HardEvent::S_MTE2>();
        DataCopy(input[peer*len],gm<B>(in)[block*D],len);
    }
    fence<HardEvent::MTE2_V>();fence<HardEvent::MTE3_V>();
    if(ok){
        Cast(val,input,RoundMode::CAST_NONE,len*P);
        vbar();
        if constexpr(P==4) {
            Add(val,val,val[len],len);
            Add(val[2*len],val[2*len],val[3*len],len);
            vbar();Cast(input,val,RoundMode::CAST_RINT,len);
            Cast(input[len],val[2*len],RoundMode::CAST_RINT,len);
            vbar();Cast(val,input,RoundMode::CAST_NONE,2*len);
            vbar();
        }
        Add(val,val,val[len],len);
        vbar();Cast(result,val,RoundMode::CAST_RINT,len);
"""+tail
                tx='    constexpr int P='+str(p)+';\n'+tx
            expr=expr[:left]+tx+expr[end:]
        else:
            expr=once(expr,'publish<4>',f'publish<{batch}>')
        src+=expr
        body+=once(once(calls,'mode==0',f'mode=={mode}'),'epjoin::',ns+'::')+'    }\n'
    return src+body+'}\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for n in (1,2,4,8):
        (args.out/f'column{n}.asc').write_text(source(n))
