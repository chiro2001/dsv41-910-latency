"""Generate a separate dummy T6 entry. Keep the deployed 48-expert tensors intact."""
from pathlib import Path
import argparse
from generate import once
from online_route import source

ROOT = Path(__file__).resolve().parent


def route():
    s = source()
    s = once(s, 'GlobalTensor<int8_t> x, w;', 'GlobalTensor<int8_t> x, w, spare;', 2)
    s = once(s, 'auto src = w[base + part * SL * 32];', '''constexpr uint64_t bound=48ull*(K==5120?4608:5120)*(K/2);
        auto src = w[base + part * SL * 32];
        if (base>=bound) src = spare[base-bound+part*SL*32];''', 2)
    s = once(s, 'GM_ADDR y,uint32_t s,uint32_t first) {', 'GM_ADDR y,uint32_t s,uint32_t first,GM_ADDR replica) {')
    s = once(s, '    a.run<K,N,W,SL,VK,Mode>', '''    a.spare.SetGlobalBuffer((__gm__ int8_t*)replica);
    a.run<K,N,W,SL,VK,Mode>''')
    s = once(s, '    uint32_t rows, uint32_t experts, uint32_t schedule) {',
             '    uint32_t rows, uint32_t experts, uint32_t schedule,GM_ADDR replica) {')
    s = once(s, '    data.run<K,N,W,SL,VK>', '''    data.spare.SetGlobalBuffer((__gm__ int8_t*)replica);
    data.run<K,N,W,SL,VK>''')
    s = once(s, 'if(eid>=51) tag=64+((g.GetValue(50)>>(8*(eid-51)))&63);',
             'if(eid>=51) { tag=(g.GetValue(50)>>(8*(eid-51)))&63; hits|=128; }')
    s = once(s, '// 64..111 retain the original owner\'s bias identity. W2 stops\n    // at these tags. Merge decodes the low six bits of the expert.',
             '// Keep the original bias ID. W2 ignores the return marker in the low byte.')
    up, down = s.split('namespace down {')
    down = once(down, 'info.GetValue(', 'tag_at(', 6)
    down = once(down, '    GlobalTensor<uint32_t> info;', '''    GlobalTensor<uint32_t> info;
    __aicore__ inline uint32_t tag_at(uint32_t row) {
        uint32_t v=info.GetValue(row);
        return (v&128u)?0xffffffffu:v;
    }''')
    s = up+'namespace down {'+down
    s = once(s, 'void launch_wave(', 'void run_migrated(')
    s = once(s, 'uint32_t first, int mode) {', 'GM_ADDR rep1, GM_ADDR rep2) {')
    s = once(s, 'raw,0,0);', 'raw,0,0,rep1);')
    return once(s, 'dy,36,51,0);', 'dy,36,51,0,rep2);')


def planner():
    s = (ROOT/'online.asc').read_text()
    s = once(s, '    DataCopy(a,src,64);', '''    DataCopy(a,src,48);
    GlobalTensor<U> config;
    config.SetGlobalBuffer((__gm__ U*)log);
    DataCopy(a[56],config,8);''')
    s = once(s, '    if(pre) online<true><<<6,nullptr,stream>>>(in,out,log);\n    else online<false>', '    online<false>')
    return s


def scatter():
    s = (ROOT/'scatter.asc').read_text()
    s = once(s, 'const int lane=GetBlockIdx();', '''const int lane=GetBlockIdx();
    // The eight-rank table holds outgoing then incoming pointers.
    auto table=gm<uint64_t>(local);
    const int partner=static_cast<int>(gm<int>(peer).GetValue(3))^1;
    local=(GM_ADDR)(table.GetValue(8+partner)+2*1024*1024);
    peer=(GM_ADDR)(table.GetValue(partner)+2*1024*1024);''')
    s = once(s, '    clock.flush(log,0);', '''#ifdef EP_TRACE
    // After all per-layer epoch lines. A single writer per lane and generation.
    constexpr int ring=STATE+40*32*128;
    static_assert(ring+64*40*LANES*128<=12*1024*1024);
    clock.ticks[7]=gen;
    clock.ticks[8]=n+4;
    clock.ticks[9]=first;
    clock.flush(local+ring+(((gen-1)%64)*40+layer)*LANES*128,0);
#endif''')
    return once(s, '    clock.mark(5);\n    epoch.SetValue(0,gen);', '''    clock.mark(5);
    epoch.SetValue(0,gen);
    if(!lane && n>0) epoch.SetValue(2,epoch.GetValue(2)+n);''')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    d = p.parse_args().out
    d.mkdir(parents=True, exist_ok=True)
    for name, fn in [('run', route), ('plan', planner), ('exchange', scatter)]:
        (d/f'{name}.asc').write_text(fn())
