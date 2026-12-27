namespace compact {
__aicore__ inline void load_cube_w(GM_ADDR W) {
    auto l1b=LocalTensor<float>(TPosition::B1,0,32768);
    Nd2NzParams p{};
    p.ndNum=1; p.nValue=24; p.dValue=MIX_K;
    p.srcNdMatrixStride=1; p.srcDValue=4*H;
    p.dstNzC0Stride=32; p.dstNzNStride=1; p.dstNzMatrixStride=1;
    DataCopy(l1b,gm<float>(W)[GetBlockIdx()*MIX_K],p);
}
__aicore__ inline void preload_b() {
    auto l1b=LocalTensor<float>(TPosition::B1,0,32768);
    auto b=LocalTensor<float>(TPosition::B2,0,16384);
    LoadData2DParams ld{};
    ld.startIndex=0; ld.repeatTimes=128; ld.srcStride=1; ld.dstGap=0;
    fence<HardEvent::MTE2_MTE1>();
    LoadData(b,l1b,ld);
}

template<int STEPK, bool SEPARATE, int SQK=STEPK, bool PACK=false, bool PRELOAD=false>
__aicore__ inline void project(GM_ADDR TMP,int n, int bid=GetBlockIdx()) {
    static_assert(512%STEPK==0 && 1024%SQK==0);
    auto l1a=LocalTensor<float>(TPosition::A1,0,16384);
    auto l1b=LocalTensor<float>(TPosition::B1,0,32768);
    auto a=LocalTensor<float>(TPosition::A2,0,16384);
    auto b=LocalTensor<float>(TPosition::B2,0,16384);
    auto c=LocalTensor<float>(TPosition::CO1,0,768);
    auto x=gm<float>(TMP)[n*OFF+bid*MIX_K];
    Nd2NzParams p{};
    p.ndNum=1; p.nValue=n; p.dValue=MIX_K; p.srcNdMatrixStride=1;
    p.srcDValue=K; p.dstNzC0Stride=16; p.dstNzNStride=1; p.dstNzMatrixStride=1;
    DataCopy(l1a,x,p);
    if constexpr(!SEPARATE) {
        p.dstNzC0Stride=32;
        DataCopy(l1b[24*8],x,p);
    }
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams ld{};
    ld.startIndex=0; ld.repeatTimes=128; ld.srcStride=1; ld.dstGap=0;
    LoadData(a,l1a,ld);
    SetHF32TransMode(1);
    SetHF32Mode(1);
    #pragma unroll
    for(int i=0;i<2;++i) {
        if(i>0) fence<HardEvent::M_MTE1>();
        if(!PRELOAD || i>0) LoadData(b,l1b[i*16384],ld);
        fence<HardEvent::MTE1_M>();
        for(int j=0;j<512;j+=STEPK) {
            MmadParams mm;
            mm.m=16; mm.n=SEPARATE ? 24 : 32; mm.k=STEPK;
            mm.cmatrixInitVal=(i==0 && j==0);
            mm.cmatrixSource=false;
            mm.unitFlag=0;
            Mmad(c,a[i*8192+j*16],b[j*32],mm);
            if constexpr(STEPK<512) PipeBarrier<PIPE_M>();
        }
    }
    SetHF32Mode(0);
    if constexpr(SEPARATE) {
        fence<HardEvent::M_MTE1>();
        LoadData(b,l1a,ld);
        fence<HardEvent::MTE1_M>();
        for(int j=0;j<MIX_K;j+=SQK) {
            MmadParams mm;
            mm.m=16; mm.n=16; mm.k=SQK;
            mm.cmatrixInitVal=(j==0);
            mm.cmatrixSource=false;
            mm.unitFlag=0;
            Mmad(c[512],a[j*16],b[j*16],mm);
            if constexpr(SQK<512) PipeBarrier<PIPE_M>();
        }
    }
    fence<HardEvent::M_FIX>();
    DataCopyCO12DstParams out{};
    out.nSize=SEPARATE ? 24 : 32; out.mSize=n; out.quantPre=QuantMode_t::NoQuant;
    out.nz2ndEn=true; out.dstStride=32; out.srcStride=16;
    out.unitFlag=0;
    SetFixpipeNz2ndFlag(1,1,1);
    DataCopy(gm<float>(TMP)[bid*n*32],c,out);
    if constexpr(SEPARATE) {
        if constexpr(PACK) {
            // Only rows/columns 0..5 are consumed. Keep the row stride at
            // 32, so the vector stage can reduce both projections at once.
            out.nSize=8;
            DataCopy(gm<float>(TMP)[bid*n*32+24],c[512],out);
        } else {
            out.mSize=n; out.nSize=16; out.dstStride=16; out.nz2ndEn=false;
            DataCopy(gm<float>(TMP)[sq_offset(n)+bid*256],c[512],out);
        }
    }
}


}
