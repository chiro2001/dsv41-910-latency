"""Generate independent traced versions of fast8 merge and attention reuse."""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent.parent / 'fast8'


def patch(s, old, new, count=1):
    if s.count(old) != count:
        raise ValueError(f"{old!r} occurs {s.count(old)}, expected {count}")
    return s.replace(old, new)


def merge():
    text = (ROOT/'reduce/merge.asc').read_text()
    text = patch(text, 'namespace epjoin {', '#include "edge.h"\nnamespace epjoin {')
    text = patch(text, 'state,int rank)', 'state,int rank,GM_ADDR log)', 2)
    text = patch(text, '    constexpr int D=', '    EdgeClock m; m.mark(1);\n    constexpr int D=')
    text = patch(text, '    int local[K]', '    m.mark(2);\n    int local[K]')
    text = patch(text, '    for(int j=0;j<live;', '    m.mark(3);\n    for(int j=0;j<live;')
    text = patch(text, '    int order=', '    m.mark(4);\n    int order=')
    text = patch(text, '    bool ok=true;', '    m.mark(5);\n    bool ok=true;')
    text = patch(text, '        if(!wait_for', '        m.mark(6+delta);\n        if(!wait_for')
    text = patch(text, '        fence<HardEvent::S_MTE2>();',
                 '        m.z[6+delta]=GetSystemCycle()-m.z[6+delta];\n        fence<HardEvent::S_MTE2>();')
    text = patch(text, '    if(ok){', '    m.mark(6);\n    if(ok){')
    text = patch(text, '    PipeBarrier<PIPE_ALL>();\n}',
                 '    PipeBarrier<PIPE_ALL>();\n    m.mark(14); m.z[15]=live; m.flush(log,id);\n}')
    text = patch(text, 'tab,state,rank);', 'tab,state,rank,log);')
    text = patch(text, 'void all_ep(', 'void edge_merge(')
    text = patch(text, "uint8_t* state,int rank,GM_ADDR log", "uint8_t* state,int rank,uint8_t* log")
    cpp = (ROOT/'reduce/merged.cpp').read_text()
    cpp = patch(cpp, '#include "op.cpp"', (ROOT/'reduce/op.cpp').read_text().split('extern "C"')[0])
    cpp = patch(cpp, 'all_ep(', 'edge_merge(', 2)
    cpp = patch(cpp, 'U,int);', 'U,int,U);')
    cpp = patch(cpp, 'int64_t rank) {', '''int64_t rank,const T& log) {
    TORCH_CHECK(log.device()==y.device() && log.scalar_type()==at::kLong && log.is_contiguous()
                && log.sizes()==at::IntArrayRef({65,64,16}) && uintptr_t(log.data_ptr())%128==0);
    auto trace=static_cast<U>(log.data_ptr());''')
    cpp = patch(cpp, 'tb,s,rank);', 'tb,s,rank,trace);')
    cpp = patch(cpp, 'lxhop,m', 'lx_edge,m')
    cpp = patch(cpp, 'int rank) ->', 'int rank, Tensor(c!) log) ->')
    return text, cpp


def join():
    src = (ROOT/'join/p8.asc').read_text()
    i = src.index('template<int n,bool Aux,int Ratio,bool Sparse> __global__')
    head, body = src[:i], src[i:]
    body = patch(body, 'Qa6FinishDesc f,At147 d) {', 'Qa6FinishDesc f,At147 d,GM_ADDR log) {')
    body = patch(body, '    auto nc=', '    EdgeClock m; m.mark(1);\n    auto nc=')
    cube, vec = body.split('    } else {\n        if(id<3*n){')
    for index, snippet in enumerate([
        'if(id<G) load_part(b,id,0);', 'CrossCoreWaitFlag(6);', 'CrossCoreWaitFlag(5);',
        'project<512,true,1024,true,true>(tmp,n,id,b);', 'CrossCoreWaitFlag(10);',
        'CrossCoreSetFlag<2,PIPE_FIX>(7);', 'CrossCoreSetFlag<2,PIPE_FIX>(8);',
        'CrossCoreWaitFlag(13);', 'if(id<16) qbnext::run(qi,qw,qbraw,n,id,pref);',
        'CrossCoreSetFlag<2,PIPE_FIX>(15);'], 2):
        cube = patch(cube, snippet, snippet+f' m.mark({index});')
    cube = patch(cube, '        CrossCoreWaitFlag(10);', '        m.mark(12); CrossCoreWaitFlag(10);')
    vec = patch(vec, '                epmerge::ep_sum', '                m.mark(2); epmerge::ep_sum')
    vec = patch(vec, '                post_collapse', '                m.mark(3); post_collapse')
    vec = patch(vec, '        CrossCoreSetFlag<0,PIPE_MTE3>(5);', '        m.mark(4); CrossCoreSetFlag<0,PIPE_MTE3>(5);')
    for index, snippet in enumerate(['CrossCoreWaitFlag(5);', 'CrossCoreSetFlag<2,PIPE_MTE3>(10);',
                                     'CrossCoreWaitFlag(7);', 'CrossCoreWaitFlag(15);'], 5):
        vec = patch(vec, snippet, snippet+f' m.mark({index});', [1, 2, 1, 3][index-5])
    vec = patch(vec, 'if(id<6) CrossCoreSetFlag<2,PIPE_MTE3>(10); m.mark(6);',
                'if(id<6) CrossCoreSetFlag<2,PIPE_MTE3>(10);')
    vec = patch(vec, '        CrossCoreWaitFlag(7);', '        m.mark(9); CrossCoreWaitFlag(7);')
    vec = patch(vec, '\n}\nextern "C" void bridge147_launch', '''
    m.mark(14);
    if ASCEND_IS_AIC { m.flush(log,id+24); } else { m.flush(log,id+44); }
}
extern "C" void edge_join''')
    vec = patch(vec, 'rounds,f,d);', 'rounds,f,d,a[37]);', 8)
    text = head+'#include "edge.h"\n'+cube+'    } else {\n        if(id<3*n){'+vec
    cpp = (ROOT/'join/p8.cpp').read_text()
    cpp = patch(cpp, 'bridge147_launch', 'edge_join', 2)
    cpp = patch(cpp, 'bool sp){', 'bool sp,const T& log){')
    cpp = patch(cpp, 'std::array<U,37> args{};', '''std::array<U,38> args{};
    TORCH_CHECK(log.device()==x[0].device() && log.is_contiguous() && log.scalar_type()==at::kLong
                && log.sizes()==at::IntArrayRef({65,64,16}) && uintptr_t(log.data_ptr())%128==0);
    args[37]=static_cast<U>(log.data_ptr());''')
    cpp = patch(cpp, 'bool sp) ->', 'bool sp, Tensor(b!) log) ->')
    cpp = patch(cpp, 'lx147,m', 'lx_edge_join,m')
    return text, cpp


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    out = cli.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for func in (merge, join):
        for suffix, data in zip(['asc', 'cpp'], func(), strict=True):
            (out/f'{func.__name__}.{suffix}').write_text(data)
