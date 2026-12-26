#pragma once
namespace {
// Each token's normalization core retains the rounded y. The other shards
// recompute the same row maximum so the last phase needs no further SyncAll.
template<int Parts>
__aicore__ inline void split_gate(GM_ADDR input, GM_ADDR dst, GM_ADDR scales, int token, int sub) {
    constexpr int W=Parts==3?1792:H/Parts;
    int first=sub*W, len=sub==Parts-1 ? H-first : W;
    auto in=ub<B>(0,H);
    auto xf=ub<float>(12288,H);
    auto ab=ub<float>(36864,H);
    auto peak=ub<float>(10240,256);
    auto q=ub<int16_t>(65536,H);
    auto mask=ub<int16_t>(77824,H);
    auto lo=ub<int16_t>(90112,H);
    auto f=ub<half>(102400,H);
    auto g=ub<half>(114688,H);
    auto packed=ub<int8_t>(126976,H);
    if(sub!=0) {
        DataCopy(in,gm<B>(input)[token*H],H);
        fence<HardEvent::MTE2_V>();
    }
    Cast(xf,in,RoundMode::CAST_NONE,H); vbar();
    Abs(ab,xf,H);
    Duplicate(mask,static_cast<int16_t>(15),len);
    vbar();
    WholeReduceMax(peak,ab,64,80,1,1,8,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    WholeReduceMax(peak[80],peak,40,2,1,1,5,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    WholeReduceMax(peak[96],peak[80],2,1,1,1,0,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    // A vector division by 127 differs by one ULP on some rows.
    fence<HardEvent::V_S>();
    const float scale=peak.GetValue(96)/127.f;
    fence<HardEvent::S_V>();
    Duplicate(peak[192],scale,8); vbar();
    Div(ab,xf[first],peak[192],64,len/64,BinaryRepeatParams{1,1,0,8,8,0}); vbar();
    Cast(q,ab,RoundMode::CAST_RINT,len); vbar();
    And(lo,q,mask,len);
    Cast(f,q,RoundMode::CAST_ROUND,len); vbar();
    Cast(g,lo,RoundMode::CAST_ROUND,len);
    Muls(f,f,static_cast<half>(.0625f),len); vbar();
    Cast(packed.ReinterpretCast<int4b_t>(),f,RoundMode::CAST_FLOOR,len);
    Adds(g,g,static_cast<half>(-8.f),len); vbar();
    Cast(packed[H/2].ReinterpretCast<int4b_t>(),g,RoundMode::CAST_NONE,len);
    fence<HardEvent::V_MTE3>();
    auto output=gm<int8_t>(dst)[token*H+first/2];
    DataCopy(output,packed,len/2);
    DataCopy(output[H/2],packed[H/2],len/2);
    if(sub==0) DataCopyPad(gm<float>(scales)[token],peak[192],DataCopyExtParams{1,4,0,0,0});
}
}
