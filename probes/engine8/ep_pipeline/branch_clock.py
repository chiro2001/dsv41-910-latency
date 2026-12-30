"""Emit independent diagnostic kernels retaining each original stream boundary."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from generate import once
import route_clock
import edge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def clock_arg(where):
    return '''const T& log) {
    TORCH_CHECK(log.device()=='''+where+'''.device() && log.is_contiguous() &&
                log.scalar_type()==at::kLong && log.sizes()==at::IntArrayRef({65,72,16}) &&
                uintptr_t(log.data_ptr())%128==0);
    auto stamp=static_cast<uint8_t*>(log.data_ptr());'''


def gate():
    base = HERE.parent/'fast8/gate'
    s = (base/'gate.asc').read_text()
    s = once(s,'template<bool DO_QUANT>\n__global__', '#include "branch.h"\ntemplate<bool DO_QUANT>\n__global__')
    s = once(s,'uint32_t lo, uint32_t wide) {','uint32_t lo, uint32_t wide,GM_ADDR log) {')
    s = once(s,'    // Phase 1: post_collapse', '    EdgeClock clock; clock.mark(1);\n    // Phase 1: post_collapse')
    s = once(s,'    // Phase 2: project_ovl', '    clock.mark(2);\n    // Phase 2: project_ovl')
    s = once(s,'    // Phase 3 (30', '    clock.mark(3);\n    // Phase 3 (30')
    s = once(s,'\n}\n\nextern "C" {\nvoid launch_gate_route_quant', '''
    clock.mark(4);
    if ASCEND_IS_AIC {clock.flush(log,id);} else {clock.flush(log,id+20);}
}
extern "C" {
void launch_gate_route_quant''')
    s = once(s,'uint32_t lo,uint32_t wide) {','uint32_t lo,uint32_t wide,GM_ADDR log) {')
    s = once(s,'a[19],lo,wide);','a[19],lo,wide,log);')
    c = (base/'binding.cpp').read_text()
    c = once(c,'uint32_t,uint32_t,uint32_t);','uint32_t,uint32_t,uint32_t,U);')
    c = once(c,'int64_t lo) {','int64_t lo,'+clock_arg('x[0]'))
    c = once(c,'first,lo,wide);','first,lo,wide,stamp);')
    c = once(c,'int lo) ->','int lo, Tensor(a!) log) ->')
    return s.replace('launch_gate_route_quant','gate_marked'), c.replace('launch_gate_route_quant','gate_marked').replace('lxr_gq24','lxr_mark_gate')


def upper(dest):
    (dest/'tpbuild').mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'probes/w4a8/sharegen.py')],cwd=dest,check=True,
                   env={**os.environ,'QB8_SOURCE':str(ROOT/'qkv/qb8.asc')})
    s = (dest/'tpbuild/share.asc').read_text()
    s = s[:s.index('template<int Blocks>\n__global__ __aicore__ void lx_share_limited_down')]
    s = once(s,'template<int Blocks>\n__global__', '#include "branch.h"\ntemplate<int Blocks>\n__global__')
    s = once(s,'int mode) {\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n    static_assert',
             'int mode,GM_ADDR log) {\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n    EdgeClock clock; clock.mark(1);\n    static_assert')
    s = s.rstrip()[:-1]+'''
    clock.mark(4); clock.flush(log,60+GetBlockIdx());
}
extern "C" void upper_marked(void* stream,uint8_t* x,uint8_t* w,uint8_t* y,int t,int mode,GM_ADDR log) {
    lx_share_limited_up<6><<<6,nullptr,stream>>>(x,w,y,t,1,log);
}
'''
    c = (ROOT/'qkv/share8_binding.cpp').read_text().split('at::Tensor down(')[0]
    c = once(c,'int,int);','int,int,uint8_t*);')
    c = once(c,'int64_t mode) {','int64_t mode,'+clock_arg('input')+'\n    TORCH_CHECK(input.size(0)==6 && mode==17);')
    c = once(c,'x,w,y,t,mode);','x,w,y,t,mode,stamp);')
    c += '''
}
TORCH_LIBRARY(lxr_mark_upper,m) {
    m.def("up(Tensor input, Tensor weight, int mode, Tensor(a!) log) -> Tensor");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
}
'''
    return s, c.replace('namespace {','namespace {\nusing T=at::Tensor;').replace('shared_up','upper_marked')


def lower():
    base = HERE.parent/'shared_down'
    s = (base/'down.asc').read_text()
    s = once(s,'template<int C,int R,int D>\n__global__','#include "branch.h"\ntemplate<int C,int R,int D>\n__global__')
    s = once(s,'GM_ADDR raw,GM_ADDR y) {','GM_ADDR raw,GM_ADDR y,GM_ADDR log) {')
    s = once(s,'    int id=GetBlockIdx();','    EdgeClock clock; clock.mark(1);\n    int id=GetBlockIdx();')
    s = once(s,'\n}\n#define CASE', '''
    clock.mark(4);
    if ASCEND_IS_AIC {clock.flush(log,66+id);} else {clock.flush(log,68+id);}
}
#define CASE''')
    s = once(s,'(x,w,ws,xs,raw,y);break','(x,w,ws,xs,raw,y,log);break')
    s = once(s,'uint32_t plan) {','uint32_t plan,GM_ADDR log) {')
    c = (base/'binding.cpp').read_text()
    c = c[:c.index('#ifdef LX_SHARED_PAIR')]+c[c.index('at::Tensor down('):]
    c = c[:c.index('#ifdef LX_SHARED_PAIR')]+c[c.index('    m.def("down('):]
    c = once(c,'uint32_t);','uint32_t,uint8_t*);')
    c = once(c,'const at::Tensor& xs,int64_t mode) {','const at::Tensor& xs,int64_t mode,'+clock_arg('act')+'\n    TORCH_CHECK(mode==4);')
    c = once(c,'e,f,static_cast<uint32_t>(mode));','e,f,static_cast<uint32_t>(mode),stamp);')
    c = once(c,'Tensor xs, int mode) ->','Tensor xs, int mode, Tensor(a!) log) ->')
    c = c.replace('namespace {','namespace {\nusing T=at::Tensor;').replace('lxr_d84','lxr_mark_lower')
    return s.replace('share84','lower_marked'), c.replace('share84','lower_marked')


def route():
    s = route_clock.source()
    s = once(s,'if constexpr(W==256)', 'if constexpr(W==192)',2)
    s = once(s,'4608,256,1024,256,209><<<18','4608,192,1280,256,209><<<24')
    s = once(s,'*74+lane','*80+lane')
    s = once(s,'log,54,0','log,60,0')
    s = once(s,'log,18,0','log,24,0')
    c = (HERE/'route_binding.cpp').read_text()
    return s, once(once(c,'65,74,16','65,80,16'),'grid==18','grid==24')


def stage(dest):
    dest=dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'branch.h').write_text(once((HERE/'edge.h').read_text(),'*64+lane','*72+lane'))
    for name,(s,c) in [('gate',gate()),('upper',upper(dest)),('lower',lower()),('route',route()),('merge',edge.merge()),('join',edge.join())]:
        if name=='merge':
            s=once(s,'int peer=(8+rank-delta)&7;','int peer=(rank+7-(order+delta-1)%7)&7;')
        (dest/f'{name}.asc').write_text(s)
        (dest/f'{name}.cpp').write_text(c)
    (dest/'branch_route.py').write_text(once((HERE/'route_hook.py').read_text(),'65, 74, 16','65, 80, 16'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    stage(p.parse_args().output)
