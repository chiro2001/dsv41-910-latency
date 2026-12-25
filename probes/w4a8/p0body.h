    }
    __aicore__ inline void end() { PipeBarrier<PIPE_ALL>(); }
    template<HardEvent E> __aicore__ inline void waitpipe() {
        SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0);
    }
    template<uint32_t W, uint32_t SL>
    __aicore__ inline void read(uint64_t base,uint32_t part,uint32_t slot,uint32_t schedule) {
        auto src=w[base+part*SL*(W/2)];
        if(!(schedule&1)) src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(wb.Get<int8_t>()[slot*B_BYTES],src,W*SL/2);
    }
    template<uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>
    __aicore__ inline void product(uint32_t row,uint32_t m,uint32_t eid,uint32_t col,uint32_t schedule) {
        static_assert(N%W==0 && W%64==0 && K%SL==0 && SL%VK==0 && VK%64==0);
        static_assert(W*SL/2<=B_BYTES && W*VK/2<=2*AB0_BYTES && 16*K/2<=A_BYTES);
        constexpr uint32_t count=K/SL;
        auto ax=xa.Get<int8_t>();
        auto sx=sc.Get<uint64_t>();
        auto co=c0.Get<int32_t>();
        uint32_t channel=eid*N+col;
        uint64_t base=uint64_t(channel)*(K/2);
        uint32_t phase=schedule&4?GetBlockIdx()%count:0;
        Nd2NzParams cp{1,static_cast<uint16_t>(m),K/2,0,K/2,16,1,0};
        DataCopy(ax,x[row*(K/2)],cp);
        DataCopy(sx,scale[channel],DataCopyParams{1,W/4,0,0});
        waitpipe<HardEvent::MTE2_MTE1>();
        auto a=a0.Get<I4>();
        LoadData2DParams la{},lb{};
        la.srcStride=1;la.repeatTimes=K/64;
        lb.srcStride=1;lb.repeatTimes=(VK/64)*(W/16);
        LoadData(a,ax.ReinterpretCast<I4>(),la);
        read<W,SL>(base,phase,0,schedule);
        for(uint32_t part=0;part<count;part++) {
            uint32_t at=(phase+part)%count;
            uint32_t next=(at+1)%count;
            waitpipe<HardEvent::MTE2_MTE1>();
            if(!(schedule&2) && part+1<count) read<W,SL>(base,next,(part+1)&1,schedule);
            auto bx=wb.Get<int8_t>()[(part&1)*B_BYTES].ReinterpretCast<I4>();
            for(uint32_t off=0;off<SL;off+=VK){
                if(part || off) PipeBarrier<PIPE_ALL>();
                auto b=b0.Get<I4>();
                LoadData(b,bx[off*W],lb); PipeBarrier<PIPE_MTE1>();
                waitpipe<HardEvent::MTE1_M>();
                MmadParams mm{};
                mm.m=16;mm.n=W;mm.k=VK;mm.cmatrixInitVal=(part==0 && off==0);
                Mmad(co,a[(at*SL+off)*16],b,mm); PipeBarrier<PIPE_M>();
            }
            waitpipe<HardEvent::MTE1_MTE2>();
            if((schedule&2) && part+1<count) read<W,SL>(base,next,(part+1)&1,schedule);
        }
        waitpipe<HardEvent::M_FIX>();
        FixpipeParamsV220 fp{};
        fp.nSize=W;fp.mSize=m;fp.srcStride=16;fp.dstStride=N;fp.quantPre=QuantMode_t::VDEQF16;
        Fixpipe<half,int32_t,CFG_ROW_MAJOR>(y[row*N+col],co,sx,fp);
        PipeBarrier<PIPE_ALL>();
    }
