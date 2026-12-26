// TP8 mHC plus Q_A / KV. Reuse the exact pre/post mHC operations in mix.asc.
// The two AIVs paired with each Cube perform only that Cube's dequantization.
namespace {
template<int D>
__aicore__ inline void qk_pipe(GM_ADDR q,GM_ADDR b,GM_ADDR out,int idx,int n) {
    static_assert(S%(2*D)==0 && 2*W*D<=65536);
    auto ax=LocalTensor<int8_t>(TPosition::A1,0,16*H);
    auto a=LocalTensor<int8_t>(TPosition::A2,0,2*16*D);
    auto w=LocalTensor<int8_t>(TPosition::B2,0,2*W*D);
    auto c=LocalTensor<int32_t>(TPosition::CO1,0,16*W);
    Nd2NzParams cp{1,(uint16_t)n,H,0,H,16,1,0};
    DataCopy(ax,gm<int8_t>(q),cp);
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams la{},lb{};
    la.srcStride=1;la.repeatTimes=D/32;
    lb.srcStride=1;lb.repeatTimes=W*D/512;
    #pragma unroll
    for(int p=0;p<4;p++){
        if(p>=2)WaitFlag<HardEvent::MTE2_MTE1>(p%2);
        #pragma unroll
        for(int k=0;k<S;k+=D){
            int j=(k/D)&1;
            if(p||k>=2*D)WaitFlag<HardEvent::M_MTE1>(j);
            LoadData(a[j*16*D],ax[16*(p*S+k)],la);
            LoadData(w[j*W*D],slot(p)[k*W],lb);
            SetFlag<HardEvent::MTE1_M>(j);
            WaitFlag<HardEvent::MTE1_M>(j);
            MmadParams mm{};
            mm.m=n;mm.n=W;mm.k=D;
            mm.cmatrixInitVal=p==0 && k==0;
            Mmad(c,a[j*16*D],w[j*W*D],mm);
            PipeBarrier<PIPE_M>();
            if(p*S+k+2*D<H)SetFlag<HardEvent::M_MTE1>(j);
        }
        if(p+2<4){
            fence<HardEvent::MTE1_MTE2>();
            load_part(b,idx,p+2);
            SetFlag<HardEvent::MTE2_MTE1>(p%2);
        }
    }
    fence<HardEvent::M_FIX>();
    FixpipeParamsV220 fp{};
    fp.nSize=idx==G-1?64:W;
    fp.mSize=n;fp.srcStride=16;fp.dstStride=OUT;
    fp.quantPre=QuantMode_t::NoQuant;
    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(gm<int32_t>(out)[idx*W],c,fp);
}

template<int Width>
__aicore__ inline void local_dequant(GM_ADDR result,GM_ADDR ws,GM_ADDR sx,GM_ADDR ab,
                                      int id,int n,int mode) {
    constexpr int L=Width*6;
    int base=mode==1?0:(id&1)*3;
    int rows=mode==1?n:(base?n-3:3);
    int off=(id/2)*W;
    auto x=ub<int32_t>(0,L);
    auto f=ub<float>(4096,L),sc=ub<float>(8192,L);
    auto w=ub<B>(12288,Width),y=ub<B>(16384,L);
    auto v=ub<float>(20480,8);
    auto br=ub<float>(20512,64);
    if(mode==1 && (id&1)){
        CrossCoreWaitFlag(7);
        return;
    }
    DataCopy(w,gm<B>(ws)[off],Width);
    DataCopyPad(v,gm<float>(sx)[base],DataCopyExtParams{1,(uint32_t)(rows*4),0,0,0},
                DataCopyPadExtParams<float>{true,0,(uint8_t)(8-rows),0});
    fence<HardEvent::MTE2_V>();
    Cast(sc,w,RoundMode::CAST_NONE,Width);
    if(mode==3)Brcb(br,v,1,{1,8});
    vbar();
    if(mode!=3)fence<HardEvent::MTE2_S>();
    for(int j=rows-1;j>=0;j--){
        if(mode==3)Mul(sc[Width*j],sc,br[8*j],Width/2,2,BinaryRepeatParams{1,1,0,Width/16,Width/16,0});
        else Muls(sc[Width*j],sc,v.GetValue(j),Width);
    }
    CrossCoreWaitFlag(7);
    DataCopy(x,gm<int32_t>(result)[base*OUT+off],DataCopyParams{(uint16_t)rows,Width/8,(OUT-Width)/8,0});
    fence<HardEvent::MTE2_V>();
    Cast(f,x,RoundMode::CAST_NONE,rows*Width);vbar();
    Mul(f,f,sc,rows*Width);vbar();
    Cast(y,f,RoundMode::CAST_RINT,rows*Width);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(ab)[base*OUT+off],y,DataCopyParams{(uint16_t)rows,Width/16,0,(OUT-Width)/16});
}
}
template<int D,int Pre>
__global__ __aicore__ void lx_pair_qkv(ARGS,int n,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int id=GetBlockIdx();
    if ASCEND_IS_AIC {
        load_cube_w(w);
        preload_b();
        if(id<G){
            if constexpr(Pre>=1)load_part(b,id,0);
            if constexpr(Pre>=2)load_part(b,id,1);
        }
    } else {
        if(id<5*n)post_collapse<false,true>(x,r,pre,post,comb,gamma,nr,y,tmp+n*OFF*sizeof(float),NE,id);
        else if(id<6*n)prepare_gamma(gamma);
    }
    barrier();
    if ASCEND_IS_AIC {
        project<512,true,1024,true,true>(tmp,n,id);
        if(id<G){
            if constexpr(Pre<1)load_part(b,id,0);
            if constexpr(Pre<2)load_part(b,id,1);
        }
    } else {
        if(id<3*n)prepare_mixer(scale,base,id/n);
        if(id>=5*n && id<6*n){
            normalize(y,y,gamma,nullptr,id-5*n,NE,1,true);
            quantize_y(q,sx,id-5*n,0);
        }
    }
    barrier();
    if ASCEND_IS_AIV {
        if(id<3*n)finish(tmp,scale,base,na,np,nc,n,NE,HE,20,id,false,true,true);
        if(mode && id<2*G){
            PipeBarrier<PIPE_ALL>();
            if(id/2==G-1)local_dequant<64>(out,ws,sx,ab,id,n,mode);
            else local_dequant<96>(out,ws,sx,ab,id,n,mode);
        }
    } else {
        if(id<G){
            if constexpr(D==0)qkv(q,b,out,id,n,true);
            else qk_pipe<D>(q,b,out,id,n);
            if(mode)CrossCoreSetFlag<2,PIPE_FIX>(7);
        }
    }
    if(!mode){
        barrier();
        if ASCEND_IS_AIV {if(id<n)dequant(out,ws,sx,ab,id);}
    }
}
#define RX(D,P) lx_pair_qkv<D,P><<<20,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8], \
    a[9],a[10],a[11],a[12],a[13],a[14],a[15],a[16],a[17],a[18],a[19],a[20],n,mode%4)
extern "C" void roll_pair(void* stream,int n,int rounds,int mode,uint8_t** a) {
    if(mode/4==0){RX(0,0);}
    if(mode/4==1){RX(320,0);}
    if(mode/4==2){RX(320,1);}
    if(mode/4==3){RX(320,2);}
    if(mode/4==4){RX(160,1);}
    if(mode/4==5){RX(0,1);}
}
