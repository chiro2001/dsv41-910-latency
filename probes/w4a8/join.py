"""A3 TP8 boundary fusion. Keep the exact BF16 rounding in combine and mHC."""
from pathlib import Path
import re
orig=Path('../../moe/a3_kernels.asc').read_text()
post=Path('../../mhc/exact/build/stages.h').read_text()
base=Path('mix.asc').read_text()
# The five 1024-wide output strips per token line up with mHC's 5*n vector blocks.
s=orig[orig.index('template<typename T>'):orig.index('template<int T, int K, bool Split')]
s+=orig[orig.index('template<int T, int K>\n__aicore__ inline void combine_impl'):orig.index('}  // namespace')]
s=s.replace('    TPipe pipe;', '    constexpr int SPLITS=5,D=1024;')
s=s.replace('GM_ADDR shared_addr, GM_ADDR out_addr','GM_ADDR shared_addr')
s=s.replace('    out.SetGlobalBuffer((__gm__ bfloat16_t*)out_addr, T*H);','')
s=s.replace('barrier<','fence<')
s=s[:s.index('    fence<HardEvent::V_MTE3>();')]+'    vbar();\n}\n'
# The last Cast writes into the same UB segment that post_collapse calls raw.
s=s.replace('128+22*D, D);','2048, D);')
s=s.replace('values(TPosition::VECCALC, 128, K*D)','values(TPosition::VECCALC, 102400, K*D)')
s=s.replace('128+12*D','102400+12*D').replace('128+14*D','102400+14*D').replace('128+18*D','102400+18*D')
assert '2048, D);' in s and 'lx_split' not in s
start=post.index('template<bool NORMALIZE')
end=post.index('\n}',start)+2
post=post[start:end].replace('post_collapse','joined_post').replace('    DataCopy(raw,gm<B>(X)[xo],D);','')
assert 'gm<B>(X)' not in post
base=base.replace('#define ARGS','namespace {\n'+s+'\n'+post+'\n}\n#define ARGS')
base=base.replace('void lx_roll(ARGS,int n','void lx_join(ARGS,GM_ADDR down,GM_ADDR idx,GM_ADDR prob,GM_ADDR sh,int n')
base=base.replace('    const bool bf16=(mode==7);','    const bool early=(mode==8);\n    const bool bf16=true;')
base=base.replace('if(i==0 || mode!=6) { load_cube_w(w); preload_b(); }','''load_cube_w(w); preload_b();
            if(early && id<G) {load_part(b,id,0);load_part(b,id,1);}''')
base=base.replace('if(id<5*n) post_collapse<false,true>(x,r,pre,post,comb,gamma,nr,y,tmp+n*OFF*sizeof(float),NE,id);','''if(id<5*n) {
                if(n==6) combine_impl<6,6>(down,idx,prob,sh);
                else combine_impl<5,3>(down,idx,prob,sh);
                fence<HardEvent::V_MTE2>();
                joined_post<false,true>(x,r,pre,post,comb,gamma,nr,y,tmp+n*OFF*sizeof(float),NE,id);
            }''')
base=base.replace('if(mode==5 && id<G)', 'if(!early && id<G)')
base=base.replace('extern "C" void roll(', 'extern "C" void join8(').replace('lx_roll<<<','lx_join<<<')
base=base.replace('a[19],a[20],n,rounds,mode','a[19],a[20],a[21],a[22],a[23],a[24],n,rounds,mode')
assert 'joined_post<false,true>' in base
Path('joined.asc').write_text(base)
