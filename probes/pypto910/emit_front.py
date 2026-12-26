"""Keep dequantized Q and KV in each AIV's UB before the matching RMSNorm."""
from pathlib import Path

source = Path('../../qkv/packed.asc').read_text()
core = source[source.index('template<int K>'):source.index('extern "C" __global__')].strip()
assert core.endswith('}')
core=core[:-1]
# Move the matching scale slice into the same vector block. Original rotation
# lookup buffers use 34816..37000. Dequant scratch starts at 64 KiB.
core=core.replace('GM_ADDR ab, GM_ADDR gain','GM_ADDR ab, GM_ADDR ws, GM_ADDR sx, GM_ADDR gain')
core=core.replace('GM_ADDR ab,GM_ADDR kg','GM_ADDR ab,GM_ADDR ws,GM_ADDR sx,GM_ADDR kg')
core=core.replace('norm<512>(ab,kg,row,mode);','norm<512>(ab,ws,sx,kg,row,mode);')
anchor='    DataCopy(h,gm<B>(ab)[row*1792+(K==512?1280:0)],K);'
assert core.count(anchor)==1
core=core.replace(anchor,'''    constexpr int offset=K==512?1280:0;
    auto raw=ub<int32_t>(65536,K);
    auto w=ub<B>(73728,K);
    auto f=ub<float>(77824,K),sc=ub<float>(86016,K);
    DataCopy(raw,gm<int32_t>(ab)[row*1792+offset],K);
    DataCopy(w,gm<B>(ws)[offset],K);
    float mul=gm<float>(sx).GetValue(row);''')
anchor='\n    Cast(x,h,RoundMode::CAST_NONE,K);'
assert core.count(anchor)==1
core=core.replace(anchor,'''\n    fence<HardEvent::S_V>();
    Cast(f,raw,RoundMode::CAST_NONE,K);
    Cast(sc,w,RoundMode::CAST_NONE,K);vbar();
    Muls(sc,sc,mul,K);vbar();
    Mul(f,f,sc,K);vbar();
    Cast(h,f,RoundMode::CAST_RINT,K);vbar();
''' + anchor)
for family in ['asc','pto']:
    base=Path(family+'_mix.asc').read_text()
    a=base.index('namespace {\n__aicore__ inline void dequant(')
    b=base.index('#define ARGS',a)
    base=base[:a]+'namespace finish_qkv {\n'+core+'\n}\n'+base[b:]
    anchor='GM_ADDR ws,GM_ADDR ab\n'
    assert base.count(anchor)==1
    base=base.replace(anchor,anchor.rstrip()+',GM_ADDR qg,GM_ADDR kg,GM_ADDR cosv,GM_ADDR sinv,GM_ADDR lut,GM_ADDR cache,GM_ADDR xy,GM_ADDR qi,GM_ADDR qs\n')
    anchor='if(id<n) dequant(out,ws,sx,ab,id);'
    assert base.count(anchor)==1
    base=base.replace(anchor,'''if(id<n) {
                finish_qkv::norm<1280>(out,ws,sx,qg,id,36);
                finish_qkv::quantize(ab,qi,qs,id,36);
            } else if(id<2*n) {
                finish_qkv::rotate<int32_t>(out,ws,sx,kg,cosv,sinv,lut,cache,xy,id-n,36,64,64,2,4,128,65536,512);
            }''')
    assert base.count('a[20],n,rounds,mode')==1
    base=base.replace('a[20],n,rounds,mode',','.join(f'a[{j}]' for j in range(20,30))+',n,rounds,mode')
    base=base.replace(family+'_roll',family+'_front')
    Path(family+'_front.asc').write_text(base)
