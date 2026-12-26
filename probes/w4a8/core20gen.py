"""Specialize the T6 resident NZ kernels for 20 Cube devices, K320 only.

Keep the physical ModelSlim layouts and the 6 x 6 slot order. The T5 layer
uses its existing entry points. --screen also builds a two-pass timing proxy
for 24 jobs scheduled on 20 blocks. The worker never loads that proxy.
"""
import argparse
from pathlib import Path
from nz5gen import edit

HERE = Path(__file__).resolve().parent


def up():
    s = (HERE / 'nz_resident.asc').read_text()
    s = s[s.index('#include'):s.index('#define RUN')]
    s = s[:s.index('__aicore__ inline int split')] + '''
// All three stripes per token are the same width, including the last slot.
__aicore__ inline int split(int,int,int){return 3;}
__aicore__ inline int col(int,int lane,int){return lane*192;}
''' + s[s.index('template<int CH,int BUFS>'):]
    return edit(s, [('pid/4','pid/3'), ('pid%4','pid%3'), ('lx_nz_resident','lx_nz_tri')]) + '''
extern "C" void nz_tri(void* stream,uint8_t* x,uint8_t* ids,uint8_t* w,uint8_t* sc,uint8_t* y,int mode) {
    lx_nz_tri<1024,4,256><<<18,nullptr,stream>>>(x,ids,w,sc,y,mode%8);
}
'''


def down():
    s = (HERE / 'token_down.asc').read_text()
    s = s[s.index('#include'):s.index('#define RUN')]
    # Two groups of three tokens, each with 18 expert slots and 10 column
    # stripes. Leave the token*6 GM offset and row-major Fixpipe stride intact.
    s = edit(s, [('P=N/4','P=N/10'), ('i%6','i%18'), ('i/6','i/18'),
                 ('cnt=6*P/W','cnt=18*P/W'), ('pid%6:pid/4','pid%2:pid/10'),
                 ('pid/6:pid%4','pid/2:pid%10'),
                 ('int token=mode&2?pid%2:pid/10;', 'int token=(mode&2?pid%2:pid/10)*3;'),
                 ('6*16*K','18*16*K'), ('16384,6*P','49152,18*P'), ('81920','122880'),
                 ('cp{6,2','cp{18,2'), ('la{0,6*K','la{0,18*K'),
                 ('for(int i=0;i<6;i++)','for(int i=0;i<18;i++)'),
                 ('lx_tokdown','lx_tri_down')])
    return s + '''
static_assert(18*16*K/2<=49152 && 49152+18*P*8<=122880);
extern "C" void tri_down(void* stream,uint8_t* x,uint8_t* ids,uint8_t* w,uint8_t* sc,uint8_t* y,int mode) {
    lx_tri_down<512,2,false,false><<<20,nullptr,stream>>>(x,ids,w,sc,y,mode%4);
}
'''


def proxy(w1):
    file, name, launch = (('nz_resident.asc','nz_resident','1280,2,320') if w1
                          else ('token_down.asc','tokdown','640,4,0,0'))
    s = (HERE / file).read_text()
    pid = 'int pid=GetBlockIdx()' + (',token=' if w1 else ';')
    loop = 'for(int pid=GetBlockIdx();pid<24;pid+=20) {\n' + ('    int token=' if w1 else '')
    s = edit(s, [(pid,loop), ('}\n#define RUN',
              '        if(pid<4) PipeBarrier<PIPE_ALL>();\n    }\n}\n#define RUN'),
              ('<<<24,','<<<20,'), ('lx_'+name,'lx_'+name+'_wave'),
              ('void '+name+'(', 'void '+name+'_wave(')])
    return s[:s.index('    if(mode/')] + '    RUN('+launch+');\n}\n'


def generate(dest, screen=False):
    dest.mkdir(exist_ok=True,parents=True)
    for key, src in [('up',up()),('down',down())]:
        (dest / f'core20_{key}.asc').write_text(src)
        if screen:
            (dest / f'proxy_{key}.asc').write_text(proxy(key=='up'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE / 'tpbuild')
    p.add_argument('--screen',action='store_true')
    args = p.parse_args()
    generate(args.dest,args.screen)
