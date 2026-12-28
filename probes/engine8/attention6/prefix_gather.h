// Match physical address order within each two-key DMA of the native
// sparse attention implementation. Keep terminal and padded pairs in
// logical order. The order affects rounding of BF16 attention outputs.
template<int Ratio,int C>
__global__ __aicore__ void attn6_lx_sparse_gather(GM_ADDR keys,GM_ADDR indices,GM_ADDR ct,GM_ADDR result,GM_ADDR seq,GM_ADDR counts,
                                           int cap,int physical,int stride){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    static_assert(C%6==0);
    constexpr int Per=C/6, W=(512+8*Per-1)/(8*Per)*8, P=128/Ratio;
    static_assert(W<=128);
    int query=GetBlockIdx()/Per;
    int begin=(GetBlockIdx()%Per)*W;
    int start=query*512+begin;
    int total=gm<int32_t>(seq).GetValue(0);
    if(total<6 || total>cap)total=6;
    int end=(total-5+query)/Ratio;
    int valid=gm<int32_t>(counts).GetValue(query);
    if(valid<=begin || valid>512 || valid>end)return;
    int len=valid-begin;
    if(len>W)len=W;
    auto ids=ub<int32_t>(0,W);
    auto pages=ub<int32_t>(512,128);
    auto data=ub<B>(1024,W*512);
    DataCopy(ids,gm<int32_t>(indices)[start],(len+7)&~7);
    DataCopyPad(pages,gm<int32_t>(ct),DataCopyExtParams{1,(uint32_t)(cap/128*4),0,0,0},
                DataCopyPadExtParams<int32_t>{false,0,0,0});
    fence<HardEvent::MTE2_S>();
    auto src=gm<B>(keys);
    #pragma unroll 4
    for(int j=0;j+1<len;j+=2){
        unsigned x=ids.GetValue(j),y=ids.GetValue(j+1);
        unsigned i0=x<cap/Ratio?x:0, i1=y<cap/Ratio?y:0;
        unsigned p0=pages.GetValue(i0/P),p1=pages.GetValue(i1/P);
        if(p0>=physical)p0=0;
        if(p1>=physical)p1=0;
        int64_t a=int64_t(p0)*stride+(i0%P)*512, b=int64_t(p1)*stride+(i1%P)*512;
        // CANN uses separate reads when its byte stride is outside
        // [0, INT32_MAX). A BF16 key occupies 512 elements.
        constexpr int64_t MaxDelta=512+(2147483647LL-1)/sizeof(B);
        bool ordered=((a>b) & (a-b<=MaxDelta) & (x<end-1) & (y<end-1) & (end>0));
        int64_t left=ordered?b:a;
        int64_t right=ordered?a:b;
        if(valid==512){
            DataCopy(data[j*16],src[left],DataCopyParams{32,1,0,63});
            DataCopy(data[(j+1)*16],src[right],DataCopyParams{32,1,0,63});
        }else{
            DataCopy(data[j*512],src[left],512);
            DataCopy(data[(j+1)*512],src[right],512);
        }
    }
    if(len&1){
        unsigned x=ids.GetValue(len-1);
        if(x>=cap/Ratio)x=0;
        unsigned p=pages.GetValue(x/P);
        if(p>=physical)p=0;
        DataCopy(data[(len-1)*512],src[int64_t(p)*stride+(x%P)*512],512);
    }
    if(valid==512){
        fence<HardEvent::MTE2_MTE3>();

        DataCopy(gm<B>(result)[query*512*512+begin*16],data,DataCopyParams{32,64,0,448});
    }else{
        fence<HardEvent::MTE2_MTE3>();
        DataCopy(gm<B>(result)[start*512],data,len*512);
    }
}
#define LX_G(R,C) attn6_lx_sparse_gather<R,C><<<C,nullptr,stream>>>(a[9],a[11],a[10],a[12],a[3],a[13],capacity,cpages,stride)
