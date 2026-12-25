"""Pull only the existing private helper functions into isolated experiment builds."""
from pathlib import Path

here = Path(__file__).resolve().parent
source = (here.parent / 'csrc/mhc910.asc').read_text()
build = here / 'build'
build.mkdir(exist_ok=True)
helpers = source[:source.index('template<bool NORMALIZE')]
helpers += 'constexpr int K=4*H, MIX_K=1024, MIX_P=20, OFF=20*32;\n'
helpers += source[source.index('__aicore__ inline void load_cube_w'):source.index('__aicore__ inline void cube_project')]
(build / 'basic.h').write_text(helpers + '}\n')
stages = source[source.index('template<bool NORMALIZE'):source.index('} // namespace')]
stages += source[source.index('__aicore__ inline void col_norm'):source.index('template<bool CUBE=false>')]
stages = stages.replace('GM_ADDR TMP,float eps)', 'GM_ADDR TMP,float eps,int block=GetBlockIdx())')
stages = stages.replace('idx = GetBlockIdx(),', 'idx = block,')
(build / 'stages.h').write_text('namespace {\n' + stages + '}\n')
