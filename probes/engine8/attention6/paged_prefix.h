// Included by shortkv.asc. One T6 query and eight local heads per Cube.
// When every compressed key is visible the logical order is [0, end / ratio).
#include "prefix_gather.h"
namespace {
template<int Ratio,bool Sparse>
__aicore__ inline void read_cmp(const LocalTensor<B>& dst, GM_ADDR cache, GM_ADDR table,
                               int rows, int k, int channels, int stride, int pages) {
    if constexpr(Sparse) {
        if(rows==512){DataCopy(dst,gm<B>(cache)[k*512],rows*channels);return;}
        Nd2NzParams cp{1,(uint16_t)rows,(uint16_t)channels,0,H,(uint16_t)width(rows),1,0};
        DataCopy(dst,gm<B>(cache)[k],cp);
        return;
    }
    constexpr int Page=128/Ratio;
    for(int i=0;i<rows;i+=Page){
        int page=gm<int32_t>(table).GetValue(i/Page);
        if(page<0 || page>=pages)page=0;
        int count=rows-i;
        if(count>Page)count=Page;
        Nd2NzParams cp{1,(uint16_t)count,(uint16_t)channels,0,H,(uint16_t)width(rows),1,0};
        DataCopy(dst[i*16],gm<B>(cache)[int64_t(page)*stride+k],cp);
    }
}
template<bool PV,int D,bool Warm=false>
__aicore__ inline void gemm_tile(const LocalTensor<B>& a,const LocalTensor<B>& b,const LocalTensor<float>& c,
                                 const LocalTensor<B>& tile,int first,int span,int rows) {
    int n=width(rows);
    for(int k=0;k<span;k+=D) {
        int j=(k/D)%2;
        if(k>=2*D) WaitFlag<HardEvent::M_MTE1>(j);
        auto part=b[16384*j];
        if constexpr(PV){if(!Warm || k>=2*D)tx(part,tile[k*n],n,D);}
        else ld(part,tile[k*n],n*D);
        fence<HardEvent::MTE1_M>(j);
        if constexpr(PV)mm(c[(first+k)*M],a,part,D,rows,true);
        else mm(c,a[(first+k)*M],part,n,D,(first+k)==0);
        if constexpr(!PV){if(n<160)PipeBarrier<PIPE_M>();}
        SetFlag<HardEvent::M_MTE1>(j);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}
template<int Ratio,bool Sparse>
__aicore__ inline void prefix_cube(GM_ADDR query, GM_ADDR swa, GM_ADDR cmp, GM_ADDR score,
                                   GM_ADDR prob, GM_ADDR pv, int end, int t, GM_ADDR ot, GM_ADDR ct,
                                   int pages, int windowStride, int cpages, int stride,int count){
    // 32 KiB for Q and P, 128 KiB for SWA and 352 KiB for the prefix.
    auto q=LocalTensor<B>(TPosition::A1,0,M*H);
    auto p=LocalTensor<B>(TPosition::A1,16384,M*MaxRows);
    auto win=LocalTensor<B>(TPosition::B1,32768,128*H);
    auto cm=LocalTensor<B>(TPosition::B1,163840,352*H);
    auto a=LocalTensor<B>(TPosition::A2,0,M*(H+2*MaxRows));
    auto b=LocalTensor<B>(TPosition::B2,0,32768);
    auto c=LocalTensor<float>(TPosition::CO1,0,2*M*(MaxRows+H));
    int rows=len(end,Ratio,0);
    int span=count>352 ? 160 : H;
    read(q,gm<B>(query)[t*Heads*H],Heads,H,M);
    SetFlag<HardEvent::MTE2_MTE1>(2);
    read_pages<128>(win,swa,ot,end-rows,rows,pages,windowStride);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    if(count) {
        read_cmp<Ratio,Sparse>(cm,cmp,ct,count,0,span,stride,cpages);
        SetFlag<HardEvent::MTE2_MTE1>(1);
        if(span<H){
            read_cmp<Ratio,Sparse>(cm[160*width(count)],cmp,ct,count,160,192,stride,cpages);
            SetFlag<HardEvent::MTE2_MTE1>(3);
        }
    }
    WaitFlag<HardEvent::MTE2_MTE1>(2);
    ld(a,q,M*H);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    gemm_tile<false,(Ratio==1?64:128)>(a,b,c,win,0,H,rows);
    fence<HardEvent::M_FIX>(0);
    store(gm<float>(score)[t*2*MaxRows*Heads],c,width(rows));
    CrossCoreSetFlag<2,PIPE_FIX>(1);
    if(count) {
        auto right=c[M*MaxRows];
        WaitFlag<HardEvent::MTE2_MTE1>(1);
        if(count<=256)gemm_tile<false,64>(a,b,right,cm,0,span,count);
        else gemm_tile<false,32>(a,b,right,cm,0,span,count);
        if(span<H) {
            fence<HardEvent::MTE1_MTE2>();
            read_cmp<Ratio,Sparse>(cm,cmp,ct,count,352,160,stride,cpages);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            WaitFlag<HardEvent::MTE2_MTE1>(3);
            gemm_tile<false,32>(a,b,right,cm[160*width(count)],160,192,count);
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            gemm_tile<false,32>(a,b,right,cm,352,160,count);
        }
        fence<HardEvent::M_FIX>(1);
        store(gm<float>(score)[(t*2+1)*MaxRows*Heads],right,width(count));
        CrossCoreSetFlag<2,PIPE_FIX>(2);
    }
    for(int i=0;i<(count?2:1);i++){
        int actual=i?count:rows, n=width(actual);
        auto pa=a[M*(H+i*MaxRows)];
        auto dest=c[2*M*MaxRows+i*M*H];
        if(i)fence<HardEvent::MTE1_MTE2>();
        if(i==0){
            tx(b,win,n,(Ratio==1?64:128));
            tx(b[16384],win[(Ratio==1?64:128)*n],n,(Ratio==1?64:128));
        }
        if(i){
            if(count<=256){
                tx(b,cm,n,64);
                tx(b[16384],cm[64*n],n,64);
            }else{
                tx(b,cm,n,32);
                tx(b[16384],cm[32*n],n,32);
            }
        }
        CrossCoreWaitFlag(3+i);
        read(p,gm<B>(prob)[(t*2+i)*MaxRows*Heads],Heads,n,M);
        fence<HardEvent::MTE2_MTE1>();
        ld(pa,p,M*n);
        if(!i)gemm_tile<true,(Ratio==1?64:128),true>(pa,b,dest,win,0,H,actual);
        else if(count<=256)gemm_tile<true,64,true>(pa,b,dest,cm,0,H,count);
        else {
            // For a wide prefix keep the latter 352 channels from QK.
            gemm_tile<true,32,true>(pa,b,dest,cm,H-span,span,count);
            if(span<H){
                fence<HardEvent::MTE1_MTE2>();
                read_cmp<Ratio,Sparse>(cm,cmp,ct,count,0,span,stride,cpages);
                SetFlag<HardEvent::MTE2_MTE1>(3);
                gemm_tile<true,32>(pa,b,dest,cm[160*width(count)],160,192,count);
                WaitFlag<HardEvent::MTE2_MTE1>(3);
                gemm_tile<true,32>(pa,b,dest,cm,0,span,count);
            }
        }
        fence<HardEvent::M_FIX>(i);
        store(gm<float>(pv)[(t*2+i)*H*Heads],dest,H);
        CrossCoreSetFlag<2,PIPE_FIX>(5+i);
    }
}
}
template<int Ratio,bool Sparse,int Rotate>
__aicore__ inline void lx_attention_body(GM_ADDR q,GM_ADDR swa,GM_ADDR sink,GM_ADDR seq,
        GM_ADDR score,GM_ADDR prob,GM_ADDR pv,GM_ADDR out,GM_ADDR table,GM_ADDR cmp,GM_ADDR ct,
        int capacity,int pages,int windowStride,int cpages,int stride,GM_ADDR lengths,
        GM_ADDR co,GM_ADDR sn,GM_ADDR lut,int cs,int ss){

    int i=GetBlockIdx();
    int t=i;
#ifdef LX_TWO_VECTOR
    if ASCEND_IS_AIV t=i/2;
#endif
    int total=gm<int32_t>(seq).GetValue(0);
    if(total<6 || total>capacity || (!Sparse && total/Ratio>512))total=6;
    int end=total-5+t;
    int count=end/Ratio;
    if constexpr(Sparse){
        int k=gm<int32_t>(lengths).GetValue(t);
        count=(k>=0 && k<=512 && k<=count)?k:0;
        cmp+=t*512*H*sizeof(B);
    }
    if ASCEND_IS_AIC prefix_cube<Ratio,Sparse>(q,swa,cmp,score,prob,pv,end,t,table,ct,pages,windowStride,cpages,stride,count);
    if ASCEND_IS_AIV {
#ifdef LX_TWO_VECTOR
        const int lane=i%2;
#else
        const int lane=0;
#endif
        if(count>0)vector<Rotate,2>(sink,score,prob,pv,out,end,Ratio,t,lane,co,sn,lut,count,cs,ss);
        else vector<Rotate,1>(sink,score,prob,pv,out,end,Ratio,t,lane,co,sn,lut,count,cs,ss);
    }
}
template<int Ratio,int Rotate>
__global__ __aicore__ void attn6_lx_paged_prefix(GM_ADDR q,GM_ADDR swa,GM_ADDR sink,GM_ADDR seq,
        GM_ADDR score,GM_ADDR prob,GM_ADDR pv,GM_ADDR out,GM_ADDR table,GM_ADDR cmp,GM_ADDR ct,
        int capacity,int pages,int windowStride,int cpages,int stride,
        GM_ADDR co,GM_ADDR sn,GM_ADDR lut,int cs,int ss){
#ifdef LX_TWO_VECTOR
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif
    lx_attention_body<Ratio,false,Rotate>(q,swa,sink,seq,score,prob,pv,out,table,cmp,ct,
                                   capacity,pages,windowStride,cpages,stride,nullptr,co,sn,lut,cs,ss);
}
template<int Ratio,int Rotate>
__global__ __aicore__ void attn6_lx_paged_sparse(GM_ADDR q,GM_ADDR swa,GM_ADDR sink,GM_ADDR seq,
        GM_ADDR score,GM_ADDR prob,GM_ADDR pv,GM_ADDR out,GM_ADDR table,GM_ADDR cmp,GM_ADDR lens,
        int capacity,int pages,int windowStride,
        GM_ADDR co,GM_ADDR sn,GM_ADDR lut,int cs,int ss){
#ifdef LX_TWO_VECTOR
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif
    lx_attention_body<Ratio,true,Rotate>(q,swa,sink,seq,score,prob,pv,out,table,cmp,nullptr,
                                  capacity,pages,windowStride,0,0,lens,co,sn,lut,cs,ss);
}
#define LX_SPARSE_CALL(R,Q) attn6_lx_paged_sparse<R,Q><<<6,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[12],a[13],capacity,pages,windowStride,a[14],a[15],a[16],cs,ss)
extern "C" void attn6_lx_sparse(void *stream,int ratio,int capacity,int pages,int windowStride,int cpages,int stride,int cs,int ss,uint8_t** a){
    if(ratio==1){if(a[11]){LX_G(1,48);}if(a[14]){LX_SPARSE_CALL(1,2);}else{LX_SPARSE_CALL(1,0);}}
    if(ratio==2){if(a[11]){LX_G(2,48);}if(a[14]){LX_SPARSE_CALL(2,2);}else{LX_SPARSE_CALL(2,0);}}
}
#define LX_PREFIX_CALL(R,Q) attn6_lx_paged_prefix<R,Q><<<6,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],capacity,pages,windowStride,cpages,stride,a[14],a[15],a[16],cs,ss)
extern "C" void attn6_lx_prefix(void *stream,int ratio,int capacity,int pages,int windowStride,int cpages,int stride,int cs,int ss,uint8_t** a){
    if(ratio==1){if(a[14]){LX_PREFIX_CALL(1,2);}else{LX_PREFIX_CALL(1,0);}}
    if(ratio==2){if(a[14]){LX_PREFIX_CALL(2,2);}else{LX_PREFIX_CALL(2,0);}}
}
