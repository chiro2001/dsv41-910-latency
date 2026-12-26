"""Generate a per-Cube notification variant from the same mHC/QKV helpers."""
from pathlib import Path
base=Path('mix.asc').read_text()
s=base[:base.index('extern "C" __global__')]
if s.count('    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(gm<int32_t>(out)[idx*W],c,fp);')!=1:
    raise ValueError('Unexpected mHC/QKV projection epilogue')
s=s.replace('    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(gm<int32_t>(out)[idx*W],c,fp);','''    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(gm<int32_t>(out)[idx*W],c,fp);
    CrossCoreSetFlag<2,PIPE_FIX>(8);''')
s+=r"""
namespace {
template<int D,bool Both>
__aicore__ inline void part(GM_ADDR result,GM_ADDR ws,GM_ADDR sx,GM_ADDR ab,int idx,int n,int which) {
    int first=Both ? which*3 : 0;
    int rows=Both ? (which==0 ? 3:n-3) : n;
    constexpr int SIZE=6*D;
    auto x=ub<int32_t>(0,SIZE);
    auto v=ub<float>(4096,SIZE),sc=ub<float>(8192,SIZE);
    auto w=ub<B>(12288,D),y=ub<B>(16384,SIZE);
    auto h=ub<float>(20480,8), sf=ub<float>(20608,64);
    DataCopy(w,gm<B>(ws)[idx*W],D);
    DataCopyPad(h,gm<float>(sx)[first],DataCopyExtParams{1,static_cast<uint32_t>(4*rows),0,0,0},
        DataCopyPadExtParams<float>{true,0,static_cast<uint8_t>(8-rows),0.f});
    fence<HardEvent::MTE2_V>();
    Cast(v,w,RoundMode::CAST_NONE,D);
    Brcb(sf,h,1,{1,8});vbar();
    for(int j=0;j<rows;++j){
        Mul(sc[j*D],v,sf[j*8],64,1,BinaryRepeatParams{1,1,0,8,8,0});
        if constexpr(D!=64) Mul(sc[j*D+64],v[64],sf[j*8],32,1,BinaryRepeatParams{1,1,0,8,8,0});
    }
    vbar();
    CrossCoreWaitFlag(8);
    int base=first*OUT+idx*W;
    DataCopy(x,gm<int32_t>(result)[base],DataCopyParams{static_cast<uint16_t>(rows),D/8,(OUT-D)/8,0});
    fence<HardEvent::MTE2_V>();
    Cast(v,x,RoundMode::CAST_NONE,rows*D);vbar();
    Mul(v,v,sc,rows*D);vbar();
    Cast(y,v,RoundMode::CAST_RINT,rows*D);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(ab)[base],y,DataCopyParams{static_cast<uint16_t>(rows),D/16,0,(OUT-D)/16});
}
}
extern "C" __global__ __aicore__ void lx_roll_piece(ARGS,int n,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int id=GetBlockIdx();
    bool both=mode&1;
    bool shift=mode&2;
    int early=mode/4;
    int ix=shift ? id : ((id&1)*20+id/2);
    if ASCEND_IS_AIC {
        load_cube_w(w);
        preload_b();
        if(id<G && early>0) {
            load_part(b,id,0);
            if(early==2)load_part(b,id,1);
        }
    } else {
        if(ix<5*n) post_collapse<false,true>(x,r,pre,post,comb,gamma,nr,y,tmp+n*OFF*sizeof(float),NE,ix);
        else if(ix<6*n) prepare_gamma(gamma);
    }
    barrier();
    if ASCEND_IS_AIC {
        project<512,true,1024,true,true>(tmp,n,id);
        if(id<G && early<2) {
            if(early==0)load_part(b,id,0);
            load_part(b,id,1);
        }
    } else {
        if(ix<3*n) prepare_mixer(scale,base,ix/n);
        if(ix>=5*n && ix<6*n) {
            normalize(y,y,gamma,nullptr,ix-5*n,NE,1,true);
            quantize_y(q,sx,ix-5*n,0);
        }
    }
    barrier();
    if ASCEND_IS_AIC {
        if(id<G) qkv(q,b,out,id,n,true);
    } else {
        if(ix<3*n){
            finish(tmp,scale,base,na,np,nc,n,NE,HE,20,ix,false,true,true);
            PipeBarrier<PIPE_ALL>();
        }
        int idx=id/2;
        if(idx>=G)return;
        if(both){
            if(idx==G-1) part<64,true>(out,ws,sx,ab,idx,n,id&1);
            else part<96,true>(out,ws,sx,ab,idx,n,id&1);
        } else if(id&1) {
            if(idx==G-1) part<64,false>(out,ws,sx,ab,idx,n,0);
            else part<96,false>(out,ws,sx,ab,idx,n,0);
        } else {CrossCoreWaitFlag(8);}
    }
}
extern "C" void roll_piece(void* stream,int n,int rounds,int mode,uint8_t** a){
    lx_roll_piece<<<20,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],
        a[9],a[10],a[11],a[12],a[13],a[14],a[15],a[16],a[17],a[18],a[19],a[20],n,mode);
}
"""
Path('roll_piece.asc').write_text(s)
