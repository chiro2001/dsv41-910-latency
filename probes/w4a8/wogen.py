"""TP8 one group BF16 Wo_A and Wo_B, derived from existing TP2 Ascend C."""
from pathlib import Path
import argparse

arg=argparse.ArgumentParser()
arg.add_argument('--dest',type=Path,default=Path('.'))
dest=arg.parse_args().dest
dest.mkdir(parents=True,exist_ok=True)
src=(Path(__file__).resolve().parents[2]/'attention/woa910.asc').read_text()
for mode,k,n,step,chunk,stages in [('a',4096,1024,128,512,4),('b',1024,5120,64,256,4),('c',4096,1024,256,1024,3),
                                  ('d',4096,1024,256,1024,3),('e',4096,1024,256,512,4),
                                  ('f',1024,5120,64,256,3),('g',4096,1024,256,512,4)]:
    pieces={'a':(16,48,32),'b':(8,224,208),'c':(16,48,32),'d':(20,48,32),
            'e':(16,64,64),'f':(20,256,256),'g':(16,64,64)}
    first,w0,w1=pieces[mode]
    blocks={'d':22,'e':16,'f':20,'g':16}.get(mode,24)
    assert first*w0+(blocks-first)*w1==n
    s=src.replace('K = 4096, G = 4, N = 1024',f'K = {k}, G = 1, N = {n}').replace('STEP = 64',f'STEP = {step}')
    s=s.replace('CHUNK * 176','CHUNK * '+str(w0)).replace('STEP * 176','STEP * '+str(w0))
    s=s.replace('#define LX_CHUNK 256',f'#define LX_CHUNK {chunk}').replace('#define LX_STAGES 4',f'#define LX_STAGES {stages}')
    s=s[:s.index('    uint32_t g = pid / 6;')]+f"""
    if (pid < {first}) stripe<{w0}>(x, w, y, rows, 0, pid * {w0});
    else stripe<{w1}>(x, w, y, rows, 0, {first*w0} + (pid - {first}) * {w1});
""" +s[s.index('}\n\n#ifndef ASCENDC_CPU_DEBUG'):]
    s=s.replace("lx_woa910","lx_wo8"+mode)
    s=s.replace('// M and W are multiples of 16, at least 10 result tiles.', 'if constexpr (W<160) PipeBarrier<PIPE_M>();')
    assert '<<<24,' in s
    s=s.replace('<<<24,',f'<<<{blocks},')
    # Each projection streams a fresh layer of weights. Keep the KV,
    # activations and router metadata in L2 on both 20 and 24 core devices.
    if mode in 'bcdefg':
        s=s.replace('#define LX_NO_L2 0','#define LX_NO_L2 1')
    if mode in ('d','e'):
        # D has twenty 48-column stripes and a sequential 64-column tail.
        # E has sixteen 64-column stripes and a different K rotation.
        assert 'LoadData(aa, a1[k * M], aCopy);' in s
        gid,base=(('column < 960 ? column / 48 : 0','gid / 2 - (gid & 1)') if mode=='d'
                  else ('column / 64','gid - 2 * (gid & 1)'))
        s=s.replace('LoadData(aa, a1[k * M], aCopy);',f"""
            int gid = {gid};
            int base = {base};
            int tile = (base + (1 - 2 * (gid & 1)) * int(k / STEP)) & 15;
            LoadData(aa, a1[tile * STEP * M], aCopy);""")
    s=s.replace('TP2','TP8')
    (dest/f'wo8{mode}.asc').write_text(s)
