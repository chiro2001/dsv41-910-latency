"""Generate an EP8 diagnostic for the concurrent routed and shared branches."""
import argparse
from pathlib import Path

from generate import generate, once

HERE = Path(__file__).resolve().parent
MODES = ((1, True), (2, False), (3, True), (4, False), (2, True), (4, True))


def shared(name, namespace):
    text = (HERE.parent / 'shared_down' / name).read_text().split('__global__')[0]
    return once(text[:text.rindex('template<')], 'namespace {', 'namespace '+namespace+' {')


def source(trace):
    base, body = generate(20).split('// The 18 W1 producers')
    i = base.index('void wave(')
    wave = base[i:].replace('+=18u', '+=cols').replace('cursor+18u', 'cursor+cols')
    wave = wave.replace('if constexpr(W==256)', 'if constexpr(W==256 || W==192)', 1)
    base = base[:i]+wave
    scale = shared('down.asc', 'sd')
    scale = once(scale, '(i/Pack);', '(12+i/Pack);')
    scale = once(scale, 'int core,int sub)', 'int core,int sub,LaneClock& clock)')
    scale = once(scale, 'CrossCoreWaitFlag(i);',
                 'clock.mark(11+2*i); CrossCoreWaitFlag(12+i); clock.mark(12+2*i);')
    helpers = body[body.index('template<int Flag>'):body.index('template<int Count')]
    helpers = once(helpers, 'wait_up()','wait_up(LaneClock& clock,int k)')
    helpers = once(helpers, 'CrossCoreWaitFlag(Flag);','CrossCoreWaitFlag(Flag); clock.mark(k);')
    helpers = once(helpers, 'CrossCoreWaitFlag(Flag+4);','CrossCoreWaitFlag(Flag+4); clock.mark(k+1);')
    helpers = once(helpers, 'publish_rows()','publish_rows(LaneClock& clock,int k)')
    helpers = once(helpers, '    CrossCoreSetFlag<0,PIPE_MTE3>(Flag+2);',
                   '    clock.mark(k); CrossCoreSetFlag<0,PIPE_MTE3>(Flag+2);')
    helpers = once(helpers, 'CrossCoreSetFlag<2,PIPE_MTE3>(Flag);',
                   'CrossCoreSetFlag<2,PIPE_MTE3>(Flag); clock.mark(k+1);')
    helpers = once(helpers, 'const uint64_t* masks)', 'const uint64_t* masks, uint64_t future=0)')
    helpers = once(helpers, ' : 0xffffffffu;', ' : (future ? __builtin_ctzll(future) : 0xffffffffu);')
    args = 'x labels w scale raw info bias scales out ts idx dw ds dy sx sw sraw sws sxs smid sms sdw sdws sacc sy log'.split()
    sig = ','.join('GM_ADDR '+n for n in args)
    wrapper = ['extern "C" void branch(void* stream,'+sig+',uint32_t first,int mode){ switch(mode){']
    for i, (n, wide) in enumerate(MODES):
        wrapper.append(f'case {i}:expert_waves<{n},{int(wide)}><<<24,nullptr,stream>>>('+
                       ','.join(args)+',first);break;')
    return '\n'.join(['#define EP_TRACE 1' if trace else '', base, (HERE/'lane_clock.h').read_text(),
                      shared('up.asc', 'su'), scale,
                      (HERE.parent/'w2_pipeline/tp/shared_act.h').read_text().replace('#pragma once', ''),
                      helpers, (HERE/'mix.h').read_text(), *wrapper, '}}'])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--trace', action='store_true')
    args = p.parse_args()
    args.out.write_text(source(args.trace))
