"""从现有静态 204 的辅助函数生成双会话版本。保留原内核与 ABI。"""
from pathlib import Path
import sys


def replace(s, old, new):
    if s.count(old)!=1:
        raise ValueError(old)
    return s.replace(old,new)


def generate(exact,dest):
    exact=exact.resolve()
    src=(exact.parent/'csrc/mhc910.asc').read_text()
    basic=src[:src.index('template<bool NORMALIZE')]
    basic+='constexpr int K=4*H, MIX_K=1024, MIX_P=20, OFF=20*32;\n'
    basic+=src[src.index('__aicore__ inline void load_cube_w'):src.index('__aicore__ inline void cube_project')]
    stages=src[src.index('template<bool NORMALIZE'):src.index('} // namespace')]
    stages=replace(stages,'Five 1024-wide tiles per token, at most 30 resident blocks on A3.',
                   'Four 1280-wide tiles per row. 12 rows occupy all 48 AIVs.')
    stages=replace(stages,'constexpr int S = 5;','constexpr int S = 4;')
    stages=replace(stages,'    constexpr int D = H/S;', '    static_assert(!NORMALIZE);\n    constexpr int D = H/S;')
    # 固定 UB 分区按新分片重新分配，地址单位是字节。
    layout=[(2048,6*1280*2),(18432,6*1280*4),(51200,4*1280*4),(71680,4*1280*4),
            (92160,4*1280*2),(102400,1280*4),(107520,1280*2),(110080,1280*4),(115200,512)]
    for (pos,size),end in zip(layout,[x[0]for x in layout[1:]]+[192*1024],strict=True):
        assert pos%32==0 and pos+size<=end
    for old,(pos,_) in zip((16384,40960,57344,73728,81920,86016,90112,94208),layout[1:],strict=True):
        stages=replace(stages,'>('+str(old)+',','>('+str(pos)+',')
    stages+=src[src.index('__aicore__ inline void col_norm'):src.index('template<bool CUBE=false>')]
    vector=(exact/'fast/vector.h').read_text()
    # 16x16 的平方和输出按行保留，后四行从后半段取对角线，仍然线性累加 20 份。
    vector=replace(vector,'[sq_offset(n)+t*16]','[sq_offset(n)+t*16+(t/8)*8]')
    vector=replace(vector,'rm[t*8]','rm[(t%8)*8]')
    binding=(exact/'binding.cpp').read_text().replace('mhc910_exact','mhc910_pair')
    binding=replace(binding,'n==5 || n==6','n==10 || n==12')
    binding=replace(binding,'requires 5 or 6 tokens','requires 10 or 12 rows')
    binding=replace(binding,'mode>=0 && mode<256','mode==204')
    binding=replace(binding,'iters>0 && iters<=64','iters==20')
    for name,data in [('basic.h',basic+'}\n'),('stages.h','namespace {\n'+stages+'}\n'),
                      ('vector.h',vector),('binding.cpp',binding),('cube.h',(exact/'cube.h').read_text())]:
        (dest/name).write_text(data)


if __name__=='__main__':
    generate(Path(sys.argv[1]),Path(sys.argv[2]))
