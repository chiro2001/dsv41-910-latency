// One shifted mHC boundary plus the projection that consumes its BF16 output.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>
using T = at::Tensor;
using U = uint8_t*;
extern "C" void qa6_bridge_launch(void*,int,int,int,U*);

struct Qa6FinishDesc {
    uint64_t kg, cos, sin, lut, cache, xy, wb, qout;
    int cs, ss, st, np, block, width;
    int64_t ps, rs;
};

struct At147 { uint64_t arg[17];int cap,pages,ws,np,st,cs,ss; };
extern "C" void bridge147_launch(void*,int,int,int,U*,Qa6FinishDesc,At147,int,int);
namespace {
T join147(const at::TensorList x, const T& packed, const T& ws, const T& qg, const T& qw,
                const T& kg, const T& c, const T& s, const T& lut, T cache, const T& xy, const T& wb,
                const at::TensorList outs, int64_t mode, int64_t pref,const at::TensorList a,int64_t ratio,bool sp){
    TORCH_CHECK(x.size()==9 && x[0].dim()==2 && outs.size()==11);
    const int n=x[0].size(0);
    TORCH_CHECK(n==6);
    std::array<U,37> args{};
    auto check=[&](int pos,const T& v,at::ScalarType dtype,at::IntArrayRef shape) {
        TORCH_CHECK(v.device()==x[0].device() && v.is_contiguous() && v.scalar_type()==dtype &&
                    v.sizes()==shape && reinterpret_cast<uintptr_t>(v.data_ptr())%32==0,
                    "bad fused tensor ",pos," ",v.sizes()," ",v.dtype());
        args[pos]=static_cast<U>(v.data_ptr());
    };
    check(0,x[0],at::kBFloat16,{n,5120});
    check(1,x[1],at::kBFloat16,{n,4,5120});
    check(2,x[2],at::kFloat,{n,4});
    check(3,x[3],at::kFloat,{n,4});
    check(4,x[4],at::kFloat,{n,4,4});
    check(5,x[5],at::kFloat,{24,20480});
    check(6,x[6],at::kFloat,{3});
    check(7,x[7],at::kFloat,{24});
    check(8,x[8],at::kBFloat16,{5120});
    check(9,outs[0],at::kBFloat16,{n,4,5120});
    check(10,outs[1],at::kBFloat16,{n,5120});
    args[11]=static_cast<U>(outs[2].data_ptr());
    check(15,outs[3],at::kChar,{n,5120});
    check(17,packed,at::kChar,{19,160,96,32});
    check(18,outs[4],at::kInt,{n,1792});
    check(19,ws,at::kBFloat16,{1792});
    TORCH_CHECK((n==5||n==6) && (mode==2||mode==102||(n==6&&(mode==3||mode==103))));
    check(30,outs[5],at::kBFloat16,{n,5120});
    TORCH_CHECK(pref==4 && (mode==2 || mode==3));
    check(31,qg,at::kBFloat16,{1280});
    check(32,qw,at::kChar,{8,512*1280});
    check(33,outs[6],at::kBFloat16,{n,1280});
    check(34,outs[7],at::kChar,{n,1280});
    check(35,outs[8],at::kFloat,{n});
    check(36,outs[9],at::kInt,{n,4096});
    TORCH_CHECK(outs[10].device()==x[0].device() && outs[10].scalar_type()==at::kBFloat16 &&
                outs[10].is_contiguous() && outs[10].sizes()==at::IntArrayRef({n,4096}));
    TORCH_CHECK(kg.is_contiguous() && kg.numel()==512 && kg.scalar_type()==at::kBFloat16);
    TORCH_CHECK(wb.is_contiguous() && wb.numel()==4096 && wb.scalar_type()==at::kBFloat16);
    TORCH_CHECK(lut.is_contiguous() && lut.numel()==128 && lut.scalar_type()==at::kInt);
    for (const auto& t : {c, s}) {
        TORCH_CHECK(t.device()==x[0].device() && t.scalar_type()==at::kFloat && t.dim()>=2 &&
                    t.size(0)>=n && t.size(-1)==64 && t.stride(-1)==1);
    }
    TORCH_CHECK(xy.device()==x[0].device() && (xy.scalar_type()==at::kInt || xy.scalar_type()==at::kLong) &&
                xy.dim()==2 && xy.size(0)>=n && xy.size(1)==2 && xy.stride(1)==1);
    TORCH_CHECK(cache.dim()==4 && cache.size(2)==1 && cache.size(3)==512 && cache.stride(3)==1);

    Qa6FinishDesc f{};
    f.kg    = reinterpret_cast<uint64_t>(kg.data_ptr());
    f.cos   = reinterpret_cast<uint64_t>(c.data_ptr());
    f.sin   = reinterpret_cast<uint64_t>(s.data_ptr());
    f.lut   = reinterpret_cast<uint64_t>(lut.data_ptr());
    f.cache = reinterpret_cast<uint64_t>(cache.data_ptr());
    f.xy    = reinterpret_cast<uint64_t>(xy.data_ptr());
    f.wb    = reinterpret_cast<uint64_t>(wb.data_ptr());
    f.qout  = reinterpret_cast<uint64_t>(outs[10].data_ptr());
    f.cs    = c.stride(0);
    f.ss    = s.stride(0);
    f.st    = xy.stride(0);
    f.np    = cache.size(0);
    f.block = cache.size(1);
    f.width = xy.element_size();
    f.ps    = cache.stride(0);
    f.rs    = cache.stride(1);


    TORCH_CHECK(n==6 && (ratio==1 || ratio==2) && a.size()==10);
    const T &kv=a[0], &sink=a[1], &seq=a[2], &tab=a[3], &cmp=a[4], &ct=a[5],
            &lens=a[6], &co=a[7], &sn=a[8], &lut2=a[9];
    TORCH_CHECK(outs[2].numel()>=192+n*(20480+20*32+2560) && outs[2].scalar_type()==at::kFloat);
    TORCH_CHECK(kv.data_ptr()==cache.data_ptr() && kv.sizes()==cache.sizes() && kv.strides()==cache.strides());
    TORCH_CHECK(kv.size(0)>0 && kv.size(1)==128 && kv.stride(1)==512 && kv.stride(0)>=65536 && kv.stride(0)<=INT_MAX);
    auto score=at::empty({6,2,8,512},sink.options());
    auto pv=at::empty_like(score);
    auto prob=at::empty({6,2,8,512},kv.options());
    auto y=at::empty({6,8,512},kv.options());
    At147 d{};
    auto add=[&](int i,const T& t,at::ScalarType typ,bool dense=true){
        TORCH_CHECK(t.scalar_type()==typ && t.device()==cache.device() && (!dense || t.is_contiguous()));
        d.arg[i]=reinterpret_cast<uint64_t>(t.data_ptr());
    };
    add(0,outs[10],at::kBFloat16);add(1,kv,at::kBFloat16,false);
    add(2,sink,at::kFloat);add(3,seq,at::kInt);add(4,score,at::kFloat);add(5,prob,at::kBFloat16);
    add(6,pv,at::kFloat);add(7,y,at::kBFloat16);add(8,tab,at::kInt);
    TORCH_CHECK(sink.numel()==8 && seq.numel()==1 && tab.dim()==2 && tab.size(0)==1 && tab.size(1)==64);
    d.cap=8192;d.pages=kv.size(0);d.ws=kv.stride(0);
    if(sp) {
        TORCH_CHECK(cmp.sizes()==at::IntArrayRef({6,512,512}) && lens.numel()==6);
        add(12,cmp,at::kBFloat16);add(13,lens,at::kInt);
    } else {
        TORCH_CHECK(cmp.dim()==4 && cmp.size(1)==128/ratio && cmp.size(2)==1 && cmp.size(3)==512);
        TORCH_CHECK(cmp.size(0)>0 && cmp.stride(1)==512 && cmp.stride(3)==1 && cmp.stride(0)>=65536/ratio && cmp.stride(0)<=INT_MAX);
        TORCH_CHECK(ct.dim()==2 && ct.size(0)==1 && ct.size(1)>=64);
        add(9,cmp,at::kBFloat16,false);add(10,ct,at::kInt);
        d.np=cmp.size(0);d.st=cmp.stride(0);
    }
    for(auto& t:{co,sn})TORCH_CHECK(t.size(0)==6 && t.numel()==384 && t.stride(-1)==1 && t.stride(0)>=64 && t.stride(0)%8==0);
    TORCH_CHECK(lut2.numel()==128);
    add(14,co,at::kFloat,false);add(15,sn,at::kFloat,false);add(16,lut2,at::kInt);
    d.cs=co.stride(0);d.ss=sn.stride(0);
    void* stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("qa_attention_147").SetCustomHandler([=](){
        auto copy=args;
        bridge147_launch(stream,n,pref,mode,copy.data(),f,d,int(ratio),int(sp));
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return y;
}
}
TORCH_LIBRARY(lx147,m) {
    m.def("run(Tensor[] x, Tensor packed, Tensor ws, Tensor qg, Tensor qw, Tensor kg, Tensor c, Tensor s, Tensor lut, Tensor(a!) cache, Tensor xy, Tensor wb, Tensor[] outs, int mode, int pref, Tensor[] a, int ratio, bool sp) -> Tensor");
    m.impl("run",c10::DispatchKey::PrivateUse1,&join147);
}
