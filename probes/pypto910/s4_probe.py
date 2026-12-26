"""Compile a packed-byte PTODSL kernel with explicit signed INT4 matrix products."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from ptodsl import pto
from ptodsl._runtime import native_build

TARGET=os.environ.get('PTO_TARGET','a3')
if TARGET not in ('a2','a3') or not __debug__:
    raise RuntimeError('Requires A2 or A3 and checks enabled')


def fragment(src, dst, a1, b1, a, b, c, off, first):
    pto.tile.load(pto.partition_view(src,offsets=[0,off],sizes=[16,128]),a1)
    pto.tile.load(pto.partition_view(dst,offsets=[off,0],sizes=[128,192]),b1)
    pto.pipe_barrier('ALL')
    pto.tile.mov(a1,a)
    pto.tile.mov(b1,b)
    pto.pipe_barrier('ALL')
    if first:
        pto.tile.matmul(a,b,c)
    else:
        pto.tile.matmul_acc(c,a,b,c)
    pto.pipe_barrier('ALL')


@pto.jit(target=TARGET,backend='emitc',mode='explicit',ast_rewrite=False)
def s4_probe(x: pto.ptr(pto.i8,'gm'),w: pto.ptr(pto.i8,'gm'),y: pto.ptr(pto.i32,'gm')):
    with pto.section('cube'):
        src=pto.make_tensor_view(x,shape=[16,256],strides=[256,1])
        wt=pto.make_tensor_view(w,shape=[256,192],strides=[1,256],layout='DN')
        out=pto.make_tensor_view(y,shape=[16,192],strides=[192,1])
        a1=pto.alloc_tile(shape=[16,128],dtype=pto.i8,memory_space='MAT',
                          blayout='ColMajor',slayout='RowMajor',addr=0)
        b1=pto.alloc_tile(shape=[128,192],dtype=pto.i8,memory_space='MAT',
                          blayout='RowMajor',slayout='ColMajor',addr=4096)
        a=pto.alloc_tile(shape=[16,128],dtype=pto.i8,memory_space='LEFT',
                         blayout='RowMajor',slayout='RowMajor',addr=0)
        b=pto.alloc_tile(shape=[128,192],dtype=pto.i8,memory_space='RIGHT',
                         blayout='RowMajor',slayout='ColMajor',addr=0)
        c=pto.alloc_tile(shape=[16,192],dtype=pto.i32,memory_space='ACC',
                         blayout='ColMajor',slayout='RowMajor',fractal_size=1024,addr=0)
        fragment(src,wt,a1,b1,a,b,c,0,True)
        fragment(src,wt,a1,b1,a,b,c,128,False)
        pto.tile.store(c,pto.partition_view(out,offsets=[0,0],sizes=[16,192]))


def build():
    folder=Path(s4_probe.compile().native_library_path()).parent
    out=Path('s4build')/TARGET
    out.mkdir(parents=True,exist_ok=True)
    code=(folder/'kernel.cpp').read_text()
    assert 'void s4_probe(' in code and code.count('TMATMUL(')==code.count('TMATMUL_ACC(')==1
    # Only this kernel is marked for S4. Allow the in-place ACC form alone.
    code,count=re.subn(r'TMATMUL_ACC\((\w+), \1, ',r'TMATMUL_ACC_S4(\1, ',code)
    assert count==1
    code=code.replace('TMATMUL(', 'TMATMUL_S4(')
    cpp=out/'s4.cpp'
    shutil.copyfile(Path(__file__).with_name('s4.hpp'),out/'s4.hpp')
    cpp.write_text('#include "s4.hpp"\n'+code)
    obj=out/'s4.o'
    native_build._compile_emitc_kernel(cpp,obj,kernel_kind='cube',target_arch=TARGET)
    native_build.link_shared_library(folder/'launch.o',obj,out/'libs4.so',kernel_kind='cube')
    for kind,path in [('stock',folder/'kernel.o'),('extended',obj)]:
        asm=subprocess.check_output(['msobjdump','--sass',str(path)],text=True)
        ops=re.findall(r'\bMMAD\.\w+',asm)
        assert ops==(['MMAD.s8'] if kind=='stock' else ['MMAD.s4'])*2,ops
        print(json.dumps(dict(target=TARGET,kind=kind,ops=ops)),flush=True)
    shutil.copyfile(folder/'libs4_probe.so',out/'libstock.so')


if __name__=='__main__':
    build()
