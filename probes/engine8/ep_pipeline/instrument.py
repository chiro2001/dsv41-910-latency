"""Make a separate diagnostic build. Store scalar issue and wait-return ticks per lane."""


def instrument(s, grid=20):
    def edit(old, new, count=1):
        nonlocal s
        if s.count(old) != count:
            raise ValueError(old)
        s = s.replace(old, new)

    edit("GM_ADDR dy, uint32_t first)", "GM_ADDR dy, GM_ADDR log, uint32_t first)")
    edit("GM_ADDR dy,\n    uint32_t first", "GM_ADDR dy, GM_ADDR log,\n    uint32_t first")
    edit("idx,dw,ds,dy,first);", "idx,dw,ds,dy,log,first);", 5)
    edit("    uint64_t mask=0, masks[6];", """    uint64_t marks[8]={};
    marks[0]=GetSystemCycle();
    uint64_t mask=0, masks[6];""")
    for idx, (a, v) in enumerate([
        ("d.init(x,labels,w,scale,raw);", "const bool now=e>=48 || ((early>>(e&63))&1);"),
        ("CrossCoreSetFlag<2,PIPE_FIX>(2);", "wait_up<2>();"),
        ("CrossCoreSetFlag<2,PIPE_FIX>(3);", "if(now && id<36) pack_row(raw,info,bias,scales,out,ts,labels,idx,first);"),
        ("CrossCoreWaitFlag(8);", "if constexpr(EarlyDown) publish_rows<8>();"),
        ("project_rows(proj,row,early,masks);" if grid == 20 else "project_rows(proj,row,early,masks,rest);", "wait_up<3>();"),
        ("CrossCoreWaitFlag(9);", "if(!now && id<36) pack_row(raw,info,bias,scales,out,ts,labels,idx,first);"),
        ("proj.end();", "publish_rows<9>();"),
    ], 1):
        for name in (a, v):
            edit(name, name+f"\n        marks[{idx}]=GetSystemCycle();", 2 if idx==6 and name==a else 1)
    edit("\n}\n\nextern", """
    // One cache line per lane. Store after the last stage only.
    unsigned lane = GetBlockIdx();
    if ASCEND_IS_AIV { lane += 20; }
    GlobalTensor<uint64_t> dst;
    dst.SetGlobalBuffer((__gm__ uint64_t*)(log+lane*128));
#pragma unroll
    for(unsigned j=0;j<8;j++) dst.SetValue(j,marks[j]);
    __asm__ __volatile__("":::"memory");
    DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(dst);
}

extern""")
    edit("void launch_wave(", "void launch_wave_ticks(")
    if grid == 24:
        edit("lane += 20", "lane += 24")
    return s
