"""One device launch for routed W2, exact local combine and the BF16 peer sum."""
import argparse
from pathlib import Path
from generate import down_source, once

HERE = Path(__file__).resolve().parent


def source(peers):
    if peers not in (1,2,8):
        raise ValueError('Invalid test group')
    down = down_source('stagger').split('#define STREAM_LAUNCH')[0]
    down = once(down, 'namespace {', 'namespace down {')
    down = once(down, '}  // namespace\n', '')
    early = down[:down.index('template<uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>\n__global__')]
    early = once(early, 'namespace down {', 'namespace prefix {')
    early = once(early, 'if constexpr (N==4608 || N==5120)', 'if constexpr (N==4608)')
    early = once(early, '                uint32_t row=head;', '                bool notified=false;\n                uint32_t row=head;')
    early = once(early, '                    if(!more)break;', """                    if(!notified && row+size>=4){
                        CrossCoreSetFlag<2,PIPE_FIX>(3);
                        notified=true;
                    }
                    if(!more)break;""")
    early = once(early, '                return;\n            }\n        }\n        uint32_t cursor',
                 '                if(!notified)CrossCoreSetFlag<2,PIPE_FIX>(3);\n                return;\n            }\n        }\n        uint32_t cursor')
    ref = (HERE.parent/'fast8/reduce/merge.asc').read_text()
    ref = once(ref, 'int peer=(8+rank-delta)&7;', 'int peer=(rank+7-(order+delta-1)%7)&7;')
    tree = ref[ref.index('            // Pair adjacent'):ref.index('        fence<HardEvent::V_MTE3>();',ref.index('            // Pair adjacent'))]
    body = once((HERE/'column.h').read_text(), '// TREE', tree.rstrip())
    intro = '#include "hop.asc"\n#include "lane_clock.h"\n'
    ref = ref[ref.index('namespace epjoin {'):ref.index('extern "C" void all_ep')]
    if peers!=8:
        left = ref.index('    PipeBarrier<PIPE_ALL>();\n    Adds(input')
        ref = ref[:left]+'''
    LaneClock clock;
    col::finish<PEERS,1280,1>(y,table,state,rank,block,gen,bf,tick,clock);
}
}
'''
    call = '''
extern "C" void column_run(void* stream, GM_ADDR x,GM_ADDR tags,GM_ADDR w,GM_ADDR sc,GM_ADDR raw,
    GM_ADDR bias, GM_ADDR scales, GM_ADDR idx, GM_ADDR scores, GM_ADDR y, GM_ADDR shared,
    GM_ADDR table, GM_ADDR state, int rank, GM_ADDR log,int mode) {
    if(mode==0) {
        down::lx_ep8_gemm<2304,5120,256,1152,192><<<20,nullptr,stream>>>(x,tags,w,sc,raw,36,48,0);
        epjoin::lx_ep8_sum<6,6,4,true><<<24,nullptr,stream>>>(raw,bias,scales,idx,tags,scores,y,shared,table,state,rank);
    } else if(mode==1) {
        col::column<PEERS,1><<<20,nullptr,stream>>>(x,tags,w,sc,raw,bias,scales,idx,scores,y,shared,table,state,rank,log);
    } else if(mode==2) {
        col::column<PEERS,2><<<20,nullptr,stream>>>(x,tags,w,sc,raw,bias,scales,idx,scores,y,shared,table,state,rank,log);
    }
}
'''
    second = call[call.index('    } else if(mode==2)'):call.rindex('    }')]
    call = call[:call.rindex('    }')]+''.join(second.replace('mode==2',f'mode=={v}').replace('PEERS,2',f'PEERS,{v}') for v in (3,4,5,6))+'    }\n}\n'
    return '\n'.join([intro,down,'}',early,'}',body,ref,call]).replace('PEERS',str(peers))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dir',type=Path)
    a=p.parse_args()
    a.dir.mkdir(exist_ok=True,parents=True)
    for group in (1,2,8):
        (a.dir/f'column{group}.asc').write_text(source(group))
