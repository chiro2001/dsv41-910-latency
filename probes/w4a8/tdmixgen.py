"""Attach local AIV consumers to the token-major W2 Cube."""
from pathlib import Path

s=Path('token_down.asc').read_text()
s=s[:s.index('#define RUN')]
s=s.replace('template<int W,int STAGES,bool Across,bool Packed>', '''#include "tdfinish.h"
template<int W,int STAGES,bool Across,bool Packed,int GROUP>''')
s=s.replace('lx_tokdown','lx_tdmix')
s=s.replace('GM_ADDR y,int mode){','''GM_ADDR y,
    GM_ADDR bias,GM_ADDR sm,GM_ADDR scores,GM_ADDR shared,GM_ADDR result,int mode){''')
s=s.replace('    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);','''    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        finish<GROUP>(y,tags,bias,sm,scores,shared,result,mode);
        return;
    }
    if ASCEND_IS_AIC {''')
s=s.replace('        if(i+2<cnt)SetFlag', '''        if((i+1)%(GROUP*2)==0)CrossCoreSetFlag<2,PIPE_FIX>((i+1)/(GROUP*2));
        if(i+2<cnt)SetFlag''')
s+='''}
#define RUN(P,G) lx_tdmix<640,4,false,P,G><<<24,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],mode)
extern "C" void tdmix(void* stream,int mode,uint8_t** a){
'''
for group in (1,2,3,6):
    for packed in (0,1):
        index=(1,2,3,6).index(group)+packed*4
        s+=f'    if(mode/4=={index}){{RUN({packed},{group});}}\n'
Path('tpbuild/tdmix.asc').write_text(s+'}\n')
