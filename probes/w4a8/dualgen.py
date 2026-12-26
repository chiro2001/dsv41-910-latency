"""Add separate W8 and split-W4 quantizers to one mHC/router launch."""
from pathlib import Path
from splitgen import render

render()
s=Path('tpbuild/splitgate.asc').read_text()
s=s[:s.index('extern "C" void launch_split')]
s=s.replace('#include "gate_split.h"','#include "gate_split.h"\n#include "../quant/quant.h"')
s=s.replace('template<int Parts,int D,bool Ahead>','template<int Parts,int D,int Early,int Prefix,int When>')
old='constexpr int Early=Ahead?4096:0,Prefix=Ahead?0:1024;'
if s.count(old)!=1:
    raise ValueError('Unexpected split prefetch schedule')
s=s.replace(old,'')
s=s.replace('lx_split_gate','lx_dual_gate').replace('GM_ADDR sx,int tokens','GM_ADDR sx,GM_ADDR sq,GM_ADDR ss,int tokens')
hook='        if(id>=5*n && id<6*n) normalize(y,y,gamma,nullptr,id-5*n,NE,1,true);'
assert s.count(hook)==1
s=s.replace(hook,hook+'''
        if constexpr(When==1){
            if(id>=5*n && id<6*n) quantize_y(sq,ss,id-5*n,0);
        }''')
s=s.replace('        if(id>=6*n-Parts*n', '''        if constexpr(When==0){
            if(id>=3*n && id<4*n){
                DataCopy(ub<B>(0,H),gm<B>(y)[(id-3*n)*H],H);
                fence<HardEvent::MTE2_V>();
                quantize_y(sq,ss,id-3*n,0);
            }
        }
        if constexpr(When==2){
            if(id>=5*n && id<6*n){
                quantize_y(sq,ss,id-5*n,0);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if(id>=6*n-Parts*n''')
s+='''
extern "C" void dual_gate(void* stream,uint8_t** a,int mode) {
'''
# Modes 0..5 use the original 0/1024 schedule. Mode 6 changes only
# the prefetch distances of mode 4, retaining the same FP32 addition order.
for mode in range(7):
    early,prefix,when=(2048,2048,1) if mode==6 else (0,1024,mode%3)
    s+=f"    if(mode=={mode}) lx_dual_gate<1,{256 if mode<3 else 512},{early},{prefix},{when}><<<20,nullptr,stream>>>("
    s+=','.join(f'a[{i}]' for i in range(21))+',6,384);\n'
s+='}\n'
assert 'GM_ADDR ss,int tokens' in s
Path('tpbuild/dualgate.asc').write_text(s)
