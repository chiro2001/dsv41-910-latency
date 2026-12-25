"""Generate the TP2-specific post stage without touching the two tested variants."""
from pathlib import Path

here=Path(__file__).resolve().parent
out=here/'build'
out.mkdir(exist_ok=True)
src=(here.parent/'csrc/mhc910.asc').read_text()
exact=here.parent/'exact'


def change(text,needle,replacement):
    if text.count(needle)!=1:
        raise ValueError(f"Expected a unique occurrence of {needle!r}")
    return text.replace(needle,replacement)


base=src[:src.index('template<bool NORMALIZE')]
base+='constexpr int K=4*H, MIX_K=1024, MIX_P=20, OFF=20*32;\n'
base+=src[src.index('__aicore__ inline void load_cube_w'):src.index('__aicore__ inline void cube_project')]
(out/'basic.h').write_text(base+'}\n')
s=src[src.index('template<bool NORMALIZE'):src.index('} // namespace')]
s+=src[src.index('__aicore__ inline void col_norm'):src.index('template<bool CUBE=false>')]
s=change(s,'GM_ADDR TMP,float eps)', 'GM_ADDR TMP,float eps,int block,int pair_rows,GM_ADDR reduced)')
s=change(s,'idx = GetBlockIdx(),','idx = block,')
s=change(s,'    if constexpr(NORMALIZE) DataCopy(raw[5*D],gm<B>(GAMMA)[lane*D],D);',
         '''    static_assert(!NORMALIZE, "TP2 normalizes after the complete row has been written");
    DataCopy(raw[5*D],gm<B>(X)[pair_rows*H+xo],D);''')
s=change(s,'    Cast(xf,raw,RoundMode::CAST_NONE,(NORMALIZE ? 6 : 5)*D);',
         '''    Cast(xf,raw,RoundMode::CAST_NONE,6*D);
    vbar();
    // Rank order is fixed by all_gather_into_tensor. Reproduce the BF16
    // rounding between collective reduction and the FP32 post coefficients.
    Add(xf,xf,xf[5*D],D); vbar();
    Cast(raw,xf,RoundMode::CAST_RINT,D); vbar();
    if(reduced!=nullptr) {
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<B>(reduced)[xo],raw,D);
    }
    Cast(xf,raw,RoundMode::CAST_NONE,D);''')
(out/'stages.h').write_text('namespace {\n'+s+'}\n')
binding=(exact/'binding.cpp').read_text().replace('mhc910_exact','mhc910_tp2')
binding=change(binding,'int n=x.size(0);','int n=r.size(0);')
binding=change(binding,'mode>=0 && mode<256','mode==204 || mode==236')
binding=change(binding,'check(x,x,at::kBFloat16,{n,5120});','check(x,x,at::kBFloat16,{2*n,5120});')
binding=change(binding,'y=at::empty_like(x);','y=at::empty({n,5120},x.options());')
binding=change(binding,'n*(2560+8)', 'n*(5120+8)')
(out/'binding.cpp').write_text(binding)
