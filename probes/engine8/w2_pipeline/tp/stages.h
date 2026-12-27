#include "transfer.h"
namespace {
template<bool NORMALIZE,bool STORE_XF=false,int S=5>
__aicore__ inline void post_collapse(GM_ADDR X,GM_ADDR R,GM_ADDR PRE,GM_ADDR POST,
    GM_ADDR COMB,GM_ADDR GAMMA,GM_ADDR NEXT,GM_ADDR Y,GM_ADDR TMP,float eps,int block, GM_ADDR inbox, GM_ADDR peer) {
    // Per-strip signal and count have space for at most 64 stripes.
    static_assert(S==4 || S==5 || S==10 || S==8);
    constexpr int D = H/S;
    const uint32_t idx = block, t = idx/S, lane = idx%S;
    const uint32_t xo = t*H + lane*D, ro = t*4*H + lane*D;
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    const DataCopyParams rows{4, D/16, (H-D)/16, 0};
    const DataCopyParams rows_out{4, D/16, 0, (H-D)/16};
    auto coeff = ub<float>(0,32);
    auto scale = ub<float>(256,256);
    auto raw = ub<B>(2048, 6*D);
    auto xf = ub<float>(16*D, 6*D);
    auto dst = ub<float>(40*D, 4*D);
    auto p = ub<float>(56*D, 4*D);
    auto newr = ub<B>(72*D,4*D);
    auto yf = ub<float>(80*D,D);
    auto yb = ub<B>(84*D,D);
    auto sq = ub<float>(88*D,D);
    auto rm = ub<float>(92*D,128);


    static_assert(!NORMALIZE && (D==1024 || D==1280 || D==512 || D==640));
    auto count=gm<int>(inbox+73728+128*idx);
    auto ready=gm<int>(inbox+65536+128*idx);
    auto signal=gm<int>(peer+65536+128*idx);
    auto tick=ub<int>(96*D,8);
    // The local BF16 result was written directly to raw by local_sum.
    invalidate(count);
    int phase=count.GetValue(0)+1;
    if(phase<=0) return;
    Duplicate(tick,phase,8);
    fence<HardEvent::V_MTE3>();
    fence<HardEvent::MTE2_MTE3>();
    DataCopy(gm<B>(peer)[xo],raw,D);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(signal,tick,8);
    DataCopy(count,tick,8);
    // Load the residual and the local coefficients while the peer pushes.
    DataCopyPad(coeff, gm<float>(PRE)[t*4], DataCopyExtParams{1,16,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopyPad(coeff[8], gm<float>(POST)[t*4], DataCopyExtParams{1,16,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopy(coeff[16],gm<float>(COMB)[t*16],16);

    DataCopy(raw[D],gm<B>(R)[ro],rows);
    fence<HardEvent::MTE2_V>();
    Brcb(scale,coeff,4,{1,8});
    Cast(xf,raw,RoundMode::CAST_NONE,5*D);
    fence<HardEvent::MTE3_S>();
    if(!wait_for(ready,phase)) {
        // Preserve the failure across graph replays. The host rejects the run.
        count.SetValue(0,-1);
        invalidate(count);
        return;
    }
    fence<HardEvent::S_MTE2>();
    DataCopy(raw[5*D],gm<B>(inbox)[xo],D);
    fence<HardEvent::MTE2_V>();
    Cast(xf[5*D],raw[5*D],RoundMode::CAST_NONE,D);
    vbar();
    Add(xf,xf,xf[5*D],D);
    // Match the BF16 rounding at the original two-rank HCCL output.
    vbar();
    Cast(raw,xf,RoundMode::CAST_RINT,D);
    vbar();
    Cast(xf,raw,RoundMode::CAST_NONE,D);
    vbar();
    #pragma unroll
    for(int j=0;j<4;++j)
        Mul(dst[j*D],xf,scale[(8+j)*8],64,D/64,bc);
    // The stock A3 HcPost adds the residual paths after multiplying x by post.
    #pragma unroll
    for(int i=0;i<4;++i) {
        #pragma unroll
        for(int j=0;j<4;++j)
            Mul(p[j*D],xf[(i+1)*D],scale[(16+4*i+j)*8],64,D/64,bc);
        vbar();
        Add(dst,dst,p,4*D);
        vbar();
    }
    Cast(newr,dst,RoundMode::CAST_RINT,4*D);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(NEXT)[ro],newr,rows_out);
    vbar();
    Cast(dst,newr,RoundMode::CAST_NONE,4*D);
    vbar();
    if constexpr(STORE_XF) {
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(TMP)[ro],dst,DataCopyParams{4,D/8,0,(H-D)/8});
    }
    Mul(yf,dst,scale,64,D/64,bc);
    #pragma unroll
    for(int i=1;i<4;++i) {
        vbar();
        MulAddDst(yf,dst[i*D],scale[i*8],static_cast<uint64_t>(64),D/64,bc);
    }
    vbar();
    Cast(yb,yf,RoundMode::CAST_RINT,D);
    if constexpr(NORMALIZE) {
        // HcPre returns BF16. Preserve this rounding before RMSNorm.
        vbar();
        Cast(yf,yb,RoundMode::CAST_NONE,D);
        vbar();
        Mul(sq,yf,yf,D);
        vbar();
        WholeReduceSum(rm,sq,64,D/64,1,1,8);
        vbar();
        WholeReduceSum(rm[32],rm,D/64,1,1,1,1);
        vbar();
        Brcb(rm[64],rm[32],1,{1,8});
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(TMP)[idx*8],rm[64],8);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(rm,gm<float>(TMP)[t*S*8],S*8);
        fence<HardEvent::MTE2_V>();
        Add(rm[48],rm,rm[16],16);
        vbar();
        Add(rm[64],rm[48],rm[56],8);
        vbar();
        Add(rm[64],rm[64],rm[32],8);
        vbar();
        Muls(rm[64],rm[64],1.0f/H,8);
        vbar();
        Adds(rm[64],rm[64],eps,8);
        Duplicate(rm[72],1.0f,8);
        vbar();
        Sqrt(rm[64],rm[64],8);
        vbar();
        Div(rm[64],rm[72],rm[64],8);
        vbar();
        Mul(yf,yf,rm[64],64,D/64,bc);
        vbar();
        Mul(yf,yf,xf[5*D],D);
        vbar();
        Cast(yb,yf,RoundMode::CAST_RINT,D);
    }
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(Y)[xo],yb,D);
}
template<bool NORMALIZE,bool STORE_XF=false,int S=5>
__aicore__ inline void post_prepared(GM_ADDR X,GM_ADDR R,GM_ADDR PRE,GM_ADDR POST,
    GM_ADDR COMB,GM_ADDR GAMMA,GM_ADDR NEXT,GM_ADDR Y,GM_ADDR TMP,float eps,int block, GM_ADDR inbox, GM_ADDR peer, int phase) {
    // Per-strip signal and count have space for at most 64 stripes.
    static_assert(S==4 || S==5 || S==10 || S==8);
    constexpr int D = H/S;
    const uint32_t idx = block, t = idx/S, lane = idx%S;
    const uint32_t xo = t*H + lane*D, ro = t*4*H + lane*D;
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    const DataCopyParams rows{4, D/16, (H-D)/16, 0};
    const DataCopyParams rows_out{4, D/16, 0, (H-D)/16};
    auto coeff = ub<float>(0,32);
    auto scale = ub<float>(D==1024?115712:90400,256);
    auto raw = ub<B>(2048, 6*D);
    auto xf = ub<float>(16*D, 6*D);
    auto dst = ub<float>(40*D, 4*D);
    auto p = ub<float>(D==1024?126976:110592, 16*D);
    auto newr = ub<B>(72*D,4*D);
    auto yf = ub<float>(80*D,D);
    auto yb = ub<B>(84*D,D);
    auto sq = ub<float>(88*D,D);
    auto rm = ub<float>(92*D,128);


    static_assert(!NORMALIZE && (D==1024 || D==1280 || D==512 || D==640));
    auto count=gm<int>(inbox+73728+128*idx);
    auto ready=gm<int>(inbox+65536+128*idx);
    auto signal=gm<int>(peer+65536+128*idx);
    auto tick=ub<int>(D==1024?116736:91520,8);
    // The local BF16 result was written directly to raw by local_sum.
    if(phase<=0)return;
    fence<HardEvent::V_MTE3>();
    fence<HardEvent::MTE2_MTE3>();
    DataCopy(gm<B>(peer)[xo],raw,D);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(signal,tick,8);
    DataCopy(count,tick,8);
    Cast(xf,raw,RoundMode::CAST_NONE,D);
    fence<HardEvent::MTE3_S>();
    if(!wait_for(ready,phase)) {
        // Preserve the failure across graph replays. The host rejects the run.
        count.SetValue(0,-1);
        invalidate(count);
        return;
    }
    fence<HardEvent::S_MTE2>();
    DataCopy(raw[5*D],gm<B>(inbox)[xo],D);
    fence<HardEvent::MTE2_V>();
    Cast(xf[5*D],raw[5*D],RoundMode::CAST_NONE,D);
    vbar();
    Add(xf,xf,xf[5*D],D);
    // Match the BF16 rounding at the original two-rank HCCL output.
    vbar();
    Cast(raw,xf,RoundMode::CAST_RINT,D);
    vbar();
    Cast(xf,raw,RoundMode::CAST_NONE,D);
    vbar();
    #pragma unroll
    for(int j=0;j<4;++j)
        Mul(dst[j*D],xf,scale[(8+j)*8],64,D/64,bc);
    // Same four left-associated sums as the stock HcPost, only Mul moved up.
    vbar();
    #pragma unroll
    for(int i=0;i<4;++i) {
        Add(dst,dst,p[4*i*D],4*D);
        vbar();
    }
    Cast(newr,dst,RoundMode::CAST_RINT,4*D);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(NEXT)[ro],newr,rows_out);
    vbar();
    Cast(dst,newr,RoundMode::CAST_NONE,4*D);
    vbar();
    if constexpr(STORE_XF) {
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(TMP)[ro],dst,DataCopyParams{4,D/8,0,(H-D)/8});
    }
    Mul(yf,dst,scale,64,D/64,bc);
    #pragma unroll
    for(int i=1;i<4;++i) {
        vbar();
        MulAddDst(yf,dst[i*D],scale[i*8],static_cast<uint64_t>(64),D/64,bc);
    }
    vbar();
    Cast(yb,yf,RoundMode::CAST_RINT,D);
    if constexpr(NORMALIZE) {
        // HcPre returns BF16. Preserve this rounding before RMSNorm.
        vbar();
        Cast(yf,yb,RoundMode::CAST_NONE,D);
        vbar();
        Mul(sq,yf,yf,D);
        vbar();
        WholeReduceSum(rm,sq,64,D/64,1,1,8);
        vbar();
        WholeReduceSum(rm[32],rm,D/64,1,1,1,1);
        vbar();
        Brcb(rm[64],rm[32],1,{1,8});
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(TMP)[idx*8],rm[64],8);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(rm,gm<float>(TMP)[t*S*8],S*8);
        fence<HardEvent::MTE2_V>();
        Add(rm[48],rm,rm[16],16);
        vbar();
        Add(rm[64],rm[48],rm[56],8);
        vbar();
        Add(rm[64],rm[64],rm[32],8);
        vbar();
        Muls(rm[64],rm[64],1.0f/H,8);
        vbar();
        Adds(rm[64],rm[64],eps,8);
        Duplicate(rm[72],1.0f,8);
        vbar();
        Sqrt(rm[64],rm[64],8);
        vbar();
        Div(rm[64],rm[72],rm[64],8);
        vbar();
        Mul(yf,yf,rm[64],64,D/64,bc);
        vbar();
        Mul(yf,yf,xf[5*D],D);
        vbar();
        Cast(yb,yf,RoundMode::CAST_RINT,D);
    }
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(Y)[xo],yb,D);
}

template<int S>
__aicore__ inline int precalc(GM_ADDR R,GM_ADDR PRE,GM_ADDR POST,GM_ADDR COMB,int idx,GM_ADDR inbox) {
    constexpr int D=H/S;
    static_assert((D<=640 && 16384+18*6*D<=90112)||(D==1024 && 16384+16*6*D<=115200));
    static_assert((D==1024?126976:110592)+4*16*D<=188*1024);
    const int t=idx/S,lane=idx%S;
    const int ro=t*4*H+lane*D;
    const DataCopyParams rows{4,D/16,(H-D)/16,0};
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    auto coeff=ub<float>(D==1024?115200:90112,32);
    auto scale=ub<float>(D==1024?115712:90400,256);
    auto tick=ub<int>(D==1024?116736:91520,8);
    auto raw=ub<B>(D==1024?0:91648,4*D);
    auto xf=ub<float>(D==1024?8192:98304,4*D);
    auto p=ub<float>(D==1024?126976:110592,16*D);
    auto count=gm<int>(inbox+73728+128*idx);
    invalidate(count);
    const int phase=count.GetValue(0)+1;
    DataCopyPad(coeff,gm<float>(PRE)[t*4],DataCopyExtParams{1,16,0,0,0},DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopyPad(coeff[8],gm<float>(POST)[t*4],DataCopyExtParams{1,16,0,0,0},DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopy(coeff[16],gm<float>(COMB)[t*16],16);
    DataCopy(raw,gm<B>(R)[ro],rows);
    Duplicate(tick,phase,8);
    fence<HardEvent::MTE2_V>();
    Brcb(scale,coeff,4,{1,8});
    Cast(xf,raw,RoundMode::CAST_NONE,4*D);
    vbar();
    #pragma unroll
    for(int i=0;i<4;++i) {
        #pragma unroll
        for(int j=0;j<4;++j) Mul(p[(4*i+j)*D],xf[i*D],scale[(16+4*i+j)*8],64,D/64,bc);
    }
    vbar();
    if constexpr(D==1024)fence<HardEvent::V_MTE2>();
    return phase;
}
__aicore__ inline void col_norm(LocalTensor<float> m, LocalTensor<float> a,float eps) {
    Add(a[16],m,m[8],8); vbar();
    Add(a[16],a[16],m[16],8); vbar();
    Add(a[16],a[16],m[24],8); vbar();
    Adds(a[16],a[16],eps,8);
    vbar();
    Div(m,m,a[16],32,1,BinaryRepeatParams{1,1,0,8,8,0});
    vbar();
}
template<bool First>
__aicore__ inline void row_norm(LocalTensor<float> m, LocalTensor<float> a,float eps) {
    WholeReduceSum(a,m,4,4,1,1,1);
    vbar();
    if constexpr(!First) {
        Adds(a,a,eps,4);
        vbar();
    }
    Brcb(a[32],a,1,{1,8});
    vbar();
    Div(m,m,a[32],32);
    vbar();
    if constexpr(First) {
        Adds(m,m,eps,32);
        vbar();
    }
}
}
