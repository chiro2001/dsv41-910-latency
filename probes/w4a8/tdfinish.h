#pragma once
// Each pair of vector cores consumes only tiles produced by its own Cube.
// Up to six distinct FIX notifications. No global barrier or inverse sorting.
namespace {
template<class T> __aicore__ inline LocalTensor<T> ub(int offset,int n){
    return LocalTensor<T>(TPosition::VECCALC,offset,n);
}
template<HardEvent E> __aicore__ inline void fence(){
    SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vb(){PipeBarrier<PIPE_V>();}
template<class T> __aicore__ inline void six(LocalTensor<T> a,GlobalTensor<T> b){
    DataCopyPad(a,b,DataCopyExtParams{1,24,0,0,0},DataCopyPadExtParams<T>{true,0,2,0});
}

template<int GROUP>
__aicore__ inline void finish(GM_ADDR raw,GM_ADDR labels,GM_ADDR bias,GM_ADDR sm,
                              GM_ADDR scores,GM_ADDR shared,GM_ADDR result,int mode){
    constexpr int D=640;
    constexpr int L=6*D;
    static_assert(6%GROUP==0);
    int id=GetBlockIdx(),pid=id/2;
    int t=mode&2?pid%6:pid/4;
    int col=(mode&2?pid/6:pid%4)*P+(id%2)*D;
    auto eid=ub<int32_t>(0,8);
    auto prob=ub<float>(32,8);
    auto sc=ub<float>(64,8);
    auto alpha=ub<bfloat16_t>(96,16);
    auto weights=ub<float>(128,64);
    auto scales=ub<float>(384,64);
    auto sh=ub<bfloat16_t>(1024,D);
    auto add=ub<float>(4096,D);
    auto total=ub<float>(8192,D);
    auto bs=ub<float>(12288,L);
    auto parts=ub<half>(28672,2*L);
    auto v=ub<float>(45056,2*L);
    auto values=ub<bfloat16_t>(77824,L);
    six(eid,gm<int32_t>(labels)[t*6]);
    SetFlag<HardEvent::MTE2_S>(0);
    six(sc,gm<float>(sm)[t*6]);
    six(prob,gm<float>(scores)[t*6]);
    DataCopy(sh,gm<bfloat16_t>(shared)[t*N+col],D);
    fence<HardEvent::MTE2_V>();
    Brcb(scales,sc,1,{1,8});
    Cast(alpha,prob,RoundMode::CAST_RINT,8);
    Cast(add,sh,RoundMode::CAST_NONE,D);vb();
    Cast(prob,alpha,RoundMode::CAST_NONE,8);vb();
    Brcb(weights,prob,1,{1,8});
    WaitFlag<HardEvent::MTE2_S>(0);
    #pragma unroll
    for(int j=0;j<6;j++) {
        uint32_t e=eid.GetValue(j);
        if(e>=384)e=0;
        DataCopy(bs[j*D],gm<float>(bias)[e*N+col],D);
    }
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    #pragma unroll
    for(int g=0;g<6/GROUP;g++) {
        CrossCoreWaitFlag(1+g);
        constexpr int length=GROUP*D;
        int first=g*length;
        auto base=gm<half>(raw)[(t*6+g*GROUP)*2*N+col];
        DataCopy(parts[2*first],base,DataCopyParams{2*GROUP,D/16,(N-D)/16,0});
        fence<HardEvent::MTE2_V>();
        auto z=v[2*first];
        Cast(z,parts[2*first],RoundMode::CAST_NONE,length*2);vb();
        // Each expert contributes two FP16 rows, high then low.
        #pragma unroll
        for(int i=0;i<GROUP;i++)Muls(z[2*i*D],z[2*i*D],16.f,D);
        vb();
        #pragma unroll
        for(int i=0;i<GROUP;i++)Add(z[2*i*D],z[2*i*D],z[(2*i+1)*D],D);
        vb();
        #pragma unroll
        for(int i=0;i<GROUP;i++)Add(z[2*i*D],z[2*i*D],bs[first+i*D],D);
        vb();
        #pragma unroll
        for(int i=0;i<GROUP;i++)
            Mul(z[2*i*D],z[2*i*D],scales[8*(g*GROUP+i)],64,D/64,bc);
        vb();
        #pragma unroll
        for(int i=0;i<GROUP;i++)
            Cast(values[first+i*D],z[2*i*D],RoundMode::CAST_RINT,D);
        vb();
        Cast(z,values[first],RoundMode::CAST_NONE,length);vb();
        #pragma unroll
        for(int i=0;i<GROUP;i++)
            Mul(z[i*D],z[i*D],weights[8*(g*GROUP+i)],64,D/64,bc);
        vb();
        #pragma unroll
        for(int i=0;i<GROUP;i++) {
            if(g==0 && i==0) DataCopy(total,z,D);
            else Add(total,total,z[i*D],D);
            vb();
        }
    }
    Cast(values,total,RoundMode::CAST_RINT,D);vb();
    Cast(total,values,RoundMode::CAST_NONE,D);vb();
    Add(total,total,add,D);vb();
    Cast(values,total,RoundMode::CAST_RINT,D);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<bfloat16_t>(result)[t*N+col],values,D);
}
}
