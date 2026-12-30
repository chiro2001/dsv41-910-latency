#pragma once

namespace {
// The normalization AIV retained the rounded BF16 y in UB[0:H*2].
// Quantization runs concurrently with finish() on a disjoint set of AIVs.
__aicore__ inline void quantize_y(GM_ADDR Q,GM_ADDR S,int t,int mode) {
    auto yb=ub<B>(0,H);
    auto yf=ub<float>(24576,H);
    auto ab=ub<float>(49152,H);
    auto ii=ub<int32_t>(73728,H);
    auto i16=ub<int16_t>(73728,H);
    auto qh=ub<half>(12288,H);
    auto qs=ub<int8_t>(102400,H);
    auto tmp=ub<float>(98304,512);
    Cast(yf,yb,RoundMode::CAST_NONE,H); vbar();
    Abs(ab,yf,H);
    Duplicate(tmp[224],127.f,8); vbar();
    // 80 maxima, followed by 2 maxima and the maximum over these 2.
    WholeReduceMax(tmp,ab,64,80,1,1,8,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    WholeReduceMax(tmp[80],tmp,40,2,1,1,5,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    WholeReduceMax(tmp[96],tmp[80],2,1,1,1,0,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    Brcb(tmp[128],tmp[96],1,{1,8}); vbar();
    Div(tmp[192],tmp[224],tmp[128],8);
    Muls(tmp[208],tmp[128],1.f/127.f,8); vbar();
    // The older generic tiling stores reciprocal(127 / absmax).
    if(mode&1) {
        fence<HardEvent::V_S>();
        const float inv=1.f/tmp.GetValue(192);
        Duplicate(tmp[208],inv,8);
    }
    Mul(yf,yf,tmp[192],64,80,BinaryRepeatParams{1,1,0,8,8,0}); vbar();
    if(mode&2) {
        Cast(ii,yf,RoundMode::CAST_RINT,H); vbar();
        SetDeqScale(static_cast<half>(1.f)); vbar();
        Cast(qh,ii,RoundMode::CAST_ROUND,H);
    } else {
        Cast(i16,yf,RoundMode::CAST_RINT,H); vbar();
        Cast(qh,i16,RoundMode::CAST_ROUND,H);
    }
    vbar();
    Cast(qs,qh,RoundMode::CAST_TRUNC,H);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<int8_t>(Q)[t*H],qs,H);
    DataCopyPad(gm<float>(S)[t],tmp[208],DataCopyExtParams{1,4,0,0,0});
}
}
