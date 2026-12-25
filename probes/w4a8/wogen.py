"""TP8 one group BF16 Wo_A and Wo_B, derived from existing TP2 Ascend C."""
from pathlib import Path
src=Path('../../attention/woa910.asc').read_text()
for mode,k,n,step,chunk,stages in [('a',4096,1024,128,512,4),('b',1024,5120,64,256,4),('c',4096,1024,256,1024,3)]:
    pieces={'a':(16,48,32),'b':(8,224,208),'c':(16,48,32)}
    first,w0,w1=pieces[mode]
    assert first*w0+(24-first)*w1==n
    s=src.replace('K = 4096, G = 4, N = 1024',f'K = {k}, G = 1, N = {n}').replace('STEP = 64',f'STEP = {step}')
    s=s.replace('CHUNK * 176','CHUNK * '+str(w0)).replace('STEP * 176','STEP * '+str(w0))
    s=s.replace('#define LX_CHUNK 256',f'#define LX_CHUNK {chunk}').replace('#define LX_STAGES 4',f'#define LX_STAGES {stages}')
    s=s[:s.index('    uint32_t g = pid / 6;')]+f"""
    if (pid < {first}) stripe<{w0}>(x, w, y, rows, 0, pid * {w0});
    else stripe<{w1}>(x, w, y, rows, 0, {first*w0} + (pid - {first}) * {w1});
""" +s[s.index('}\n\n#ifndef ASCENDC_CPU_DEBUG'):]
    s=s.replace("lx_woa910","lx_wo8"+mode)
    s=s.replace('// M and W are multiples of 16, at least 10 result tiles.', 'if constexpr (W<160) PipeBarrier<PIPE_M>();')
    s=s.replace('TP2','TP8')
    Path(f'wo8{mode}.asc').write_text(s)
