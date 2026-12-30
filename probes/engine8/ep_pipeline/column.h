#include <type_traits>
// Single writer for each column, generation and data block. Width is the
// FIX stripe for the paired case and the old five-stripe tile otherwise.
namespace col {
constexpr int H=5120;
template<typename T> __aicore__ inline void small(LocalTensor<T> dst,GlobalTensor<T> src,int n) {
    DataCopyPad(dst,src,DataCopyExtParams{1,uint32_t(n*sizeof(T)),0,0,0},
                DataCopyPadExtParams<T>{false,0,0,0});
}
template<int P, int D, int R>
__aicore__ inline void finish(GM_ADDR y,GM_ADDR table,GM_ADDR state,int rank,int block,int gen,
                              LocalTensor<B> bf,LocalTensor<int> tick,LaneClock& clock) {
    constexpr int len=R*D;
    const int dst=D==256 ? (block%2)*R*H+(block/2)*D : block*D;
    auto input=ub<B>(0,len*8);
    auto val=ub<float>(65536,len*8);
    auto result=ub<B>(65536+len*8*4,len);
    PipeBarrier<PIPE_ALL>();
    Adds(input[rank*len].ReinterpretCast<int16_t>(),bf.ReinterpretCast<int16_t>(),int16_t(0),len);
    fence<HardEvent::V_MTE3>();
    int order=block%7;
    const int base=524288+(gen&1)*BANK;
    if constexpr(P==8) {
        publish<4>(table,base,block,rank,order,block*len,len,input,tick);
    } else if constexpr(P==2) {
        auto target=addr(table,rank^1)+base;
        DataCopy(gm<B>(target)[block*len],input[rank*len],len);
        fence<HardEvent::MTE3_S>(); fence<HardEvent::S_MTE3>();
        DataCopy(gm<int>(target+SLAB+block*LANE),tick,8);
    }
    clock.mark(6);
    bool ok=true;
    for(int delta=1;delta<P;delta++){
        int peer=P==8 ? (rank+7-(order+delta-1)%7)&7 : rank^1;
        auto in=addr(table,W+peer)+base;
        if(!wait_for(gm<int>(in+SLAB+block*LANE),gen)){fault(state,block,gen,peer);ok=false;break;}
        fence<HardEvent::S_MTE2>();
        DataCopy(input[peer*len],gm<B>(in)[block*len],len);
    }
    fence<HardEvent::MTE2_V>();
    fence<HardEvent::MTE3_V>();
    clock.mark(7);
    if(ok){
        if constexpr(P==8) {
            // TREE
        } else if constexpr(P==2) {
            Cast(val,input,RoundMode::CAST_NONE,2*len); vbar();
            Add(val,val,val[len],len); vbar();
            Cast(result,val,RoundMode::CAST_RINT,len);
        } else {
            Adds(result.ReinterpretCast<int16_t>(),input.ReinterpretCast<int16_t>(),int16_t(0),len);
        }
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<B>(y)[dst],result,DataCopyParams{R,D/16,0,(H-D)/16});
    }
    PipeBarrier<PIPE_ALL>();
    clock.mark(8);
}

template<int P,int Mode>
__aicore__ inline void consume(GM_ADDR raw, GM_ADDR bias, GM_ADDR scales, GM_ADDR idx,
        GM_ADDR tags, GM_ADDR scores, GM_ADDR y, GM_ADDR shared, GM_ADDR table, GM_ADDR state,
        int rank, LaneClock& clock) {
    constexpr bool paired=(Mode>=2 && Mode!=6);
    constexpr int D=paired ? 256:1280,R=paired ? 3:1, K=6,N=36,L=K*D*R;
    int block=GetBlockIdx();
    if constexpr(Mode==1 || Mode==6) {
        if(block>=24) {
            if constexpr(Mode==1) CrossCoreWaitFlag(2);
            return;
        }
    }
    const int first=paired?(block%2)*3:block/4, off=paired?(block/2)*D:(block%4)*D;
    auto rows=ub<int32_t>(0,24);
    auto p=ub<float>(128,24);
    auto rounded=ub<B>(256,32);
    auto weights=ub<float>(320,24);
    auto info=ub<uint32_t>(448,40);
    auto sm=ub<float>(640,40);
    auto a=ub<half>(1024,2*L);
    auto b=ub<float>(1024+4*L,L);
    auto v=ub<float>(1024+8*L,2*D*R);
    auto sum=ub<float>(1024+8*L+8*D*R,D*R);
    auto extra=ub<B>(1024+8*L+12*D*R,D*R);
    auto bf=ub<B>(108*1024,D*R);
    auto tick=ub<int>(190*1024,8);
    static_assert(1024+8*L+14*D*R<=108*1024);
    small(rows,gm<int32_t>(idx)[first*K],K*R);
    small(info,gm<uint32_t>(tags),N);
    small(sm,gm<float>(scales),N);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(extra,gm<B>(shared)[first*H+off],DataCopyParams{R,D/16,(H-D)/16,0});
    small(p,gm<float>(scores)[first*K],K*R);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto epoch=gm<int>(state+STAMP+block*LANE);
    invalidate(epoch);
    int gen=epoch.GetValue(0)+1;
    epoch.SetValue(0,gen);invalidate(epoch);
    Duplicate(tick,gen,8);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    int local[K*R], source[K*R], live=0;
#pragma unroll
    for(int j=0;j<K*R;j++) {
        uint32_t row=static_cast<uint32_t>(rows.GetValue(j));
        if(row<N) {
            uint32_t expert=info.GetValue(row)>>8;
            if(expert<48) {
                DataCopy(b[live*D],gm<float>(bias)[expert*H+off],D);
                local[live]=row; source[live]=j; live++;
            }
        }
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(rounded,p,RoundMode::CAST_RINT,K*R);
    vbar(); Cast(weights,rounded,RoundMode::CAST_NONE,K*R);
    Duplicate(sum,0.0f,D*R);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    clock.mark(1);
    constexpr int Steps=Mode==4?2:1;
    auto parts=ub<float>(81920,L);
    static_assert(Mode!=4 || 81920+L*4<=108*1024);
#pragma unroll
    for(int phase=0;phase<Steps;++phase){
    if constexpr(Mode==4){
        if(phase==0) CrossCoreWaitFlag(3);
        else CrossCoreWaitFlag(2);
    } else if constexpr(Mode==5 || Mode==6) {
        constexpr int sources=D/256;
        for(int k=0;k<sources;k++) {
            const int core=off/256+k;
            if(!wait_for(gm<int>(state+300032+core*128),gen))fault(state,block,gen,core);
        }
        fence<HardEvent::S_MTE2>();
    } else CrossCoreWaitFlag(2);
    clock.mark(2);
    for(int j=0;j<live;j++){
        if constexpr(Mode==4){if(int(local[j]>=4)!=phase)continue;}
        DataCopy(a[j*D],gm<half>(raw)[2*local[j]*H+off],
                 DataCopyParams{2,D/16,(H-D)/16,(L-D)/16});
    }
    fence<HardEvent::MTE2_V>();
    if(phase==0) WaitFlag<HardEvent::V_S>(EVENT_ID0);
    clock.mark(3);
    for(int j=0;j<live;j++){
        if constexpr(Mode==4){if(int(local[j]>=4)!=phase)continue;}
        int pos=j*D, row=(source[j]/K)*D;
        Cast(v,a[pos],RoundMode::CAST_NONE,D);
        Cast(v[D],a[L+pos],RoundMode::CAST_NONE,D);
        vbar(); Muls(v,v,16.0f,D);
        vbar(); Add(v,v,v[D],D);
        vbar(); Add(v,v,b[pos],D);
        vbar(); Muls(v,v,sm.GetValue(local[j]),D);
        vbar(); Cast(bf,v,RoundMode::CAST_RINT,D);
        vbar(); Cast(v,bf,RoundMode::CAST_NONE,D);
        vbar(); Muls(v,v,weights.GetValue(source[j]),D);
        vbar();
        if constexpr(Mode==4) Adds(parts[pos].ReinterpretCast<int16_t>(),v.ReinterpretCast<int16_t>(),int16_t(0),2*D);
        else Add(sum[row],sum[row],v,D);
        vbar();
    }
    if constexpr(Mode==4) {
        if(phase==0) {clock.mark(4);fence<HardEvent::V_MTE2>();}
    }
    }
    if constexpr(Mode==4){
        for(int j=0;j<live;j++){
            int row=(source[j]/K)*D;
            vbar();Add(sum[row],sum[row],parts[j*D],D);
        }
    }
    vbar(); Cast(bf,sum,RoundMode::CAST_RINT,D*R);
    vbar(); Cast(v,extra,RoundMode::CAST_NONE,D*R);
    Cast(sum,bf,RoundMode::CAST_NONE,D*R);
    vbar(); Add(v,v,sum,D*R);
    vbar(); Cast(bf,v,RoundMode::CAST_RINT,D*R);
    clock.mark(5);
    finish<P,D,R>(y,table,state,rank,block,gen,bf,tick,clock);
}

template<int P,int Mode>
__global__ __aicore__ void column(GM_ADDR x,GM_ADDR tags,GM_ADDR w,GM_ADDR sc,GM_ADDR raw,
        GM_ADDR bias,GM_ADDR scales,GM_ADDR idx,GM_ADDR scores,GM_ADDR y,GM_ADDR shared,
        GM_ADDR table,GM_ADDR state,int rank,GM_ADDR log) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    LaneClock clock; clock.mark(0);
    if ASCEND_IS_AIC {
        TPipe pipe;
        using Projection=typename std::conditional<Mode==4,prefix::Data,down::Data>::type;
        Projection data;
        data.init(pipe,x,tags,w,sc,raw);
        data.template run<2304,5120,256,1152,192>(36,48,0);
        clock.mark(1);
        if constexpr(Mode==3 || Mode==4) CrossCoreSetFlag<2,PIPE_FIX>(2);
        data.end();
        clock.mark(2);
        if constexpr(Mode==1) {
            CrossCoreSetFlag<0,PIPE_FIX>(6);
            CrossCoreWaitFlag(6);
        }
        if constexpr(Mode<3) CrossCoreSetFlag<2,PIPE_FIX>(2);
        if constexpr(Mode==5 || Mode==6) {
            // Data::end drained both FIX -> MTE2 event slots. Publish
            // from S after MTE2 and use one writer per cache line.
            fence<HardEvent::MTE2_S>();
            auto line=gm<int>(state+300032+128*GetBlockIdx());
            invalidate(line);
            int step=line.GetValue(0)+1;
            line.SetValue(0,step);
            invalidate(line);
        }
        clock.mark(3);
    } else {
        consume<P,Mode>(raw,bias,scales,idx,tags,scores,y,shared,table,state,rank,clock);
    }
    clock.flush(log,20);
}
}
