"""Generate T6/Top6 W4A8 kernels for untouched TP8 ModelSlim NZ storage."""
from pathlib import Path

here=Path(__file__).resolve().parent
dest=here/'tpbuild'
dest.mkdir(exist_ok=True)
moe=here.parents[1]/'moe'


def put(name,code):
    (dest/f'nz8_{name}.asc').write_text(code)


def quant():
    put('quant','''#include "kernel_operator.h"
using namespace AscendC;
namespace {
using B=bfloat16_t;
constexpr int H=5120;
template<class T> __aicore__ inline GlobalTensor<T> gm(GM_ADDR p){
    GlobalTensor<T> g;g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));return g;
}
template<class T> __aicore__ inline LocalTensor<T> ub(int off,int len){
    return LocalTensor<T>(TPosition::VECCALC,off,len);
}
template<HardEvent E> __aicore__ inline void fence(){SetFlag<E>(0);WaitFlag<E>(0);}
__aicore__ inline void vbar(){PipeBarrier<PIPE_V>();}
}
#include "gate_split.h"
template<int Parts>
__global__ __aicore__ void lx_nz8_quant(GM_ADDR x,GM_ADDR q,GM_ADDR sx){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int token=GetBlockIdx()%6, part=GetBlockIdx()/6;
    if(part==0){
        DataCopy(ub<B>(0,H),gm<B>(x)[token*H],H);
        fence<HardEvent::MTE2_V>();
    }
    split_gate<Parts>(x,q,sx,token,part);
}
extern "C" void nz8_quant(void* stream,uint8_t* x,uint8_t* q,uint8_t* sx,int mode){
    if(mode==0)lx_nz8_quant<1><<<6,nullptr,stream>>>(x,q,sx);
    if(mode==1)lx_nz8_quant<2><<<12,nullptr,stream>>>(x,q,sx);
    if(mode==2)lx_nz8_quant<4><<<24,nullptr,stream>>>(x,q,sx);
}
''')


def up():
    s=(moe/'a3_stream.asc').read_text()
    s=s[:s.index('}  // namespace')]+'''}
template<int W,int Slice,int Step>
__global__ __aicore__ void lx_nz8_up(GM_ADDR x,GM_ADDR ids,GM_ADDR w,GM_ADDR sc,GM_ADDR y,int mode){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TPipe pipe;
    Data data;
    data.init(pipe,x,ids,w,sc,y);
    constexpr int cols=576/W;
    for(int task=GetBlockIdx();task<36*cols;task+=24){
        int slot=task/cols;
        int e=data.info.GetValue(slot);
        if(static_cast<unsigned>(e)>=384)e=0;
        data.x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x)+(slot/6)*5120);
        data.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y)+slot*1152);
        data.product<5120,576,W,Slice,Step>(0,2,e,(task%cols)*W,mode);
    }
    data.end();
}
#define UP(W,S,D) lx_nz8_up<W,S,D><<<24,nullptr,stream>>>(x,ids,w,sc,y,mode%8)
extern "C" void nz8_up(void* stream,uint8_t* x,uint8_t* ids,uint8_t* w,uint8_t* sc,uint8_t* y,int mode){
    if(mode/8==0){UP(192,1280,256);}
    if(mode/8==1){UP(192,640,320);}
    if(mode/8==2){UP(64,2560,512);}
    if(mode/8==3){UP(64,5120,1024);}
}
'''
    put('up',s)


def act():
    s=(here/'vec320.asc').read_text()
    s=s[:s.index('extern "C" void launch_vec')].replace('lx_v320','lx_nz8_act')
    s=s.replace('info.GetValue(row) >> 8','info.GetValue(row)').replace('n==H ? row*pitch : row','row/6')
    assert 'const' in s and s.count('lx_split::split_row(bytes, result[row*i], i);')==1
    s=s.replace('lx_split::split_row(bytes, result[row*i], i);','''// 8 has two zero signed nibbles in this MSD representation.
        // Pad only L0A's activation. Weights remain 288 channels in GM.
        Duplicate(bytes[288].ReinterpretCast<int16_t>(),static_cast<int16_t>(0x0808),16);
        PipeBarrier<PIPE_V>();
        lx_split::split_row(bytes, result[row*320], 320);''')
    s+='''
extern "C" void nz8_act(void *stream,uint8_t *raw,uint8_t *ids,uint8_t *bias,
                        uint8_t *sx,uint8_t *out,uint8_t *sm){
    lx_nz8_act<576,1,true><<<36,nullptr,stream>>>(raw,ids,bias,sx,out,sm,384);
}
'''
    put('act',s)


def down():
    s=(here/'token_down.asc').read_text().replace('lx_tokdown','lx_nz8_down')
    s=s.replace('i))*K)/2]','i))*288)/2]')
    assert 'i))*288)/2]' in s and s.count('DataCopy(b[(i%STAGES)*K*W/2],src,K*W/2);')==1
    s=s.replace('DataCopy(b[(i%STAGES)*K*W/2],src,K*W/2);','''// Each NZ plane in GM contains exactly 288 x 32 bytes. Fill the
    // remaining 32 rows with a valid duplicate, paired with two zero nibbles.
    auto dst=b[(i%STAGES)*K*W/2];
    DataCopy(dst,src,DataCopyParams{W/64,288,0,32});
    DataCopy(dst[288*32],src,DataCopyParams{W/64,32,256,288});''')
    s=s[:s.index('extern "C" void tokdown')]+'''extern "C" void nz8_down(void* stream,uint8_t* x,uint8_t* ids,uint8_t* w,uint8_t* sc,uint8_t* y,int mode){
    if(mode/4==0){RUN(640,4,0,0);}
    if(mode/4==1){RUN(640,4,1,0);}
    if(mode/4==2){RUN(640,2,0,0);}
    if(mode/4==3){RUN(320,6,0,0);}
}
'''
    put('down',s)


def routed():
    # Preserve the individual BF16 rounding points before adding the shared result.
    s=(here/'flatend.asc').read_text().split('#define CALL')[0]
    s=s.replace('lx_flat_end','lx_nz8_sum').replace('bool Scalar>', 'bool Scalar,bool Merge>')
    s=s.replace('    DataCopy(sh,','    if constexpr(Merge) DataCopy(sh,')
    s=s.replace('    Cast(add,sh,','    if constexpr(Merge) Cast(add,sh,')
    start=s.index('    Cast(sum,values,RoundMode::CAST_NONE,D);')
    stop=s.index('    fence<HardEvent::V_MTE3>();',start)
    block=''.join('    '+line for line in s[start:stop].splitlines(keepends=True))
    s=s[:start]+'    if constexpr(Merge) {\n'+block+'    }\n'+s[stop:]
    assert s.count('if constexpr(Merge)')==3
    s+='''
extern "C" void nz8_sum_fused(void* stream,uint8_t* raw,uint8_t* bias,uint8_t* sm,
                         uint8_t* ids,uint8_t* weights,uint8_t* result,uint8_t* shared) {
    if(shared) {
        lx_nz8_sum<4,true,true,true><<<24,nullptr,stream>>>(raw,bias,sm,ids,weights,shared,result,0);
    } else {
        lx_nz8_sum<4,true,true,false><<<24,nullptr,stream>>>(raw,bias,sm,ids,weights,nullptr,result,0);
    }
}
// Keep the original routed-only C entry point for existing callers.
extern "C" void nz8_sum(void* stream,uint8_t* raw,uint8_t* bias,uint8_t* sm,
                        uint8_t* ids,uint8_t* weights,uint8_t* result) {
    nz8_sum_fused(stream,raw,bias,sm,ids,weights,result,nullptr);
}
'''
    put('sum',s)


if __name__=='__main__':
    quant()
    up()
    act()
    down()
    routed()
