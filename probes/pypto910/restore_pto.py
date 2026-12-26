"""PTODSL vector fragment for the TP8 T6 final MSD reconstruction."""
from pathlib import Path
from ptodsl import pto


@pto.jit(target='a3',backend='emitc',mode='explicit',ast_rewrite=False)
def restore_sum(ub_base: pto.i64):
    with pto.section("vector"):
        # Must agree with epilogue.asc. ub_base = 4096, D = 1024, K = 6.
        hi=pto.alloc_tile(shape=[1,6144],dtype=pto.f32,addr=ub_base+61440)
        lo=pto.alloc_tile(shape=[1,6144],dtype=pto.f32,addr=ub_base+86016)
        bias=pto.alloc_tile(shape=[1,6144],dtype=pto.f32,addr=ub_base+36864)
        pto.tile.muls(hi,pto.const(16.0,dtype=pto.f32),hi)
        pto.pipe_barrier("V")
        pto.tile.add(hi,lo,hi)
        pto.pipe_barrier("V")
        pto.tile.add(hi,bias,hi)
        pto.pipe_barrier("V")


if __name__=='__main__':
    compiled=restore_sum.compile()
    path=Path(compiled.native_library_path()).parent / 'kernel.cpp'
    text=path.read_text()
    assert 'TMULS(' in text and text.count('TADD(')==2
    print(path)
