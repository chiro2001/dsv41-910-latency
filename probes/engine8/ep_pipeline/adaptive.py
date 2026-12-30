"""20-Cube T6 probe. Reuse the first B tile across the W1 and W2 batch boundaries."""
from pathlib import Path
import argparse

from generate import generate, once


def source():
    base = generate(20).split('extern "C" void launch_wave')[0]
    i = base.index("void wave(")
    j = base.index("template<int Flag>", i)
    wave = base[i:j]
    wave = once(wave, "void wave(uint64_t active)", "void wave(uint64_t active,uint64_t ahead=0)")
    wave = once(wave, "bool first_chunk=true;", "bool first_chunk=(task==0);")
    # The next expert must match this same lane's rotation in the second wave.
    wave = once(wave, "GetBlockIdx()/3 && active", "GetBlockIdx()/1 && active")
    op = "                    product<K,N,W,SL,VK,Mode>(0,12,eid,cursor*W,schedule,following,first_chunk);"
    wave = once(wave, op, """                    if(!active && ahead) {
                        uint64_t tmp=ahead;
                        for(unsigned j=0;j<GetBlockIdx() && tmp;j++) tmp&=tmp-1;
                        uint32_t first=__builtin_ctzll(tmp ? tmp : ahead);
                        following=uint64_t(first*N+cursor*W)*(K/2);
                    }
""" + op)
    body = base[j:]
    body = once(body, "const uint64_t* masks)", "const uint64_t* masks, uint64_t future=0)")
    body = once(body, " : 0xffffffffu;", " : (future ? __builtin_ctzll(future) : 0xffffffffu);")
    body = once(body, "project_rows(proj,row,early,masks);", "project_rows(proj,row,early,masks,rest);")
    # For two or more experts always reserve work for wave two. With zero or
    # one, skip both sides of the second handshake. Mode zero never splits.
    body = once(body, "for(int i=0;i<Count;i++) rest&=rest-1;", """for(int i=0;i<Count;i++) {
        uint64_t after=rest&(rest-1);
        if(i==0 || after!=0) rest=after;
    }""")
    body = once(body, "    uint64_t early=mask^rest;", """    uint64_t early=mask^rest;
    const bool split=rest!=0 && (Count>1 || EarlyDown);
    if (!split) {early=mask;rest=0;}""")
    body = once(body, "209>(early);", "209>(early,rest);")
    body = once(body, "if(GetBlockIdx()<18) d.wave<5120,4608,256,1024,256,209>(rest);",
                "if(GetBlockIdx()<18 && rest) d.wave<5120,4608,256,1024,256,209>(rest);")
    body = once(body, "        CrossCoreSetFlag<2,PIPE_FIX>(3);", "        if(split)CrossCoreSetFlag<2,PIPE_FIX>(3);")
    body = once(body, "if constexpr(EarlyDown) {", "if(split) {")
    body = once(body, "        if constexpr(EarlyDown) publish_rows<8>();", "        if(split) { publish_rows<8>();")
    body = once(body, "        publish_rows<9>();", "        }\n        publish_rows<9>();")
    names = "x labels w scale raw info bias scales out ts idx dw ds dy".split()
    args = ",".join("GM_ADDR " + name for name in names)
    code = base[:i] + wave + body + '\nextern "C" void run61(void* stream,' + args + ',uint32_t first,int mode){ switch(mode){\n'
    for mode in range(5):
        code += f"case {mode}:expert_waves<{max(mode, 1)},{int(mode > 0)}><<<20,nullptr,stream>>>("
        code += ",".join(names) + ",first);break;\n"
    return code + "}}\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.parse_args().output.write_text(source())
